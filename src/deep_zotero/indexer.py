"""Indexing pipeline orchestration."""
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
import pymupdf
from tqdm import tqdm
from .config import Config
from .index_stats import refresh_index_stats
from .zotero_client import ZoteroClient
from .pdf_processor import detect_document_figures, extract_document
from .feature_extraction.methods.figure_detection import render_figure
from .chunker import Chunker
from .embedder import create_embedder
from .vector_store import VectorStore
from .journal_ranker import JournalRanker
from .models import ZoteroItem
from .figure_images import (
    discard_image_dir,
    figures_root,
    keep_only_image_dir,
    match_figures,
    new_image_dir,
    own_image_path,
)

logger = logging.getLogger(__name__)


def _unmatched_message(
    items: list[ZoteroItem],
    item_keys: list[str] | None,
    title_pattern: str | None,
) -> str | None:
    """Return a message naming the filters that matched no paper, or None."""
    found = {i.item_key for i in items}
    missing = [key for key in item_keys or [] if key not in found]
    if missing:
        message = f"No Zotero item with a PDF on disk was found for: {', '.join(missing)}."
        if title_pattern:
            message += f" Items also had to have a title matching {title_pattern!r}."
        return message
    if not items and title_pattern:
        return f"No Zotero item with a PDF on disk has a title matching {title_pattern!r}."
    if not items:
        return "No Zotero item with a PDF on disk was found."
    return None


def _config_hash(config: Config) -> str:
    """Hash of config values that affect indexed content.

    Changes to these values require re-indexing.
    """
    data = (
        f"{config.chunk_size}:"
        f"{config.chunk_overlap}:"
        f"{config.embedding_provider}:"
        f"{config.embedding_dimensions}:"
        f"{config.embedding_model}:"
        f"{config.ocr_language}"
    )
    return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass
class IndexResult:
    """Outcome of indexing a single document."""
    item_key: str
    title: str
    status: str          # "indexed", "failed", "empty", "skipped"
    reason: str = ""
    n_chunks: int = 0
    n_tables: int = 0
    quality_grade: str = ""  # A/B/C/D/F quality grade per document


@dataclass
class FigureRepairResult:
    """Outcome of repairing the figure images of one paper."""
    item_key: str
    title: str
    status: str          # "repaired", "failed", "no_pdf"
    reason: str = ""
    n_repaired: int = 0
    unmatched: list[str] = field(default_factory=list)  # Captions of figures left without an image


class Indexer:
    """
    Orchestrates the full indexing pipeline.

    Pipeline: Zotero -> PDF -> Chunks -> Embeddings -> VectorStore
    """

    def __init__(self, config: Config):
        self.config = config
        self.zotero = ZoteroClient(config.zotero_data_dir)

        self.chunker = Chunker(
            chunk_size=config.chunk_size,
            overlap=config.chunk_overlap,
        )
        # Use factory to create appropriate embedder based on config
        self.embedder = create_embedder(config)
        self.store = VectorStore(config.chroma_db_path, self.embedder)
        self.journal_ranker = JournalRanker()
        self._empty_docs_path = config.chroma_db_path / "empty_docs.json"
        self._config_hash_path = config.chroma_db_path / "config_hash.txt"
        if config.vision_enabled and config.anthropic_api_key:
            from .feature_extraction.vision_api import VisionAPI
            cost_log_path = config.chroma_db_path.parent / "vision_costs.json"
            self._vision_api = VisionAPI(
                api_key=config.anthropic_api_key,
                model=config.vision_model,
                cost_log_path=cost_log_path,
            )
        else:
            self._vision_api = None

    # ------------------------------------------------------------------
    # Empty-doc tracking (keyed by item_key -> pdf file hash)
    # ------------------------------------------------------------------

    def _load_empty_docs(self) -> dict[str, str]:
        """Load {item_key: pdf_hash} for docs that yielded no chunks."""
        if self._empty_docs_path.exists():
            return json.loads(self._empty_docs_path.read_text())
        return {}

    def _save_empty_docs(self, mapping: dict[str, str]) -> None:
        self._empty_docs_path.write_text(json.dumps(mapping, indent=2))

    @staticmethod
    def _pdf_hash(path: Path) -> str:
        """Fast hash of first 64 KiB of a PDF (enough to detect replacement)."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            h.update(f.read(65536))
        return h.hexdigest()

    def _keep_indexed_pdf(self, item: ZoteroItem) -> None:
        """Set ``item.pdf_path`` to the PDF already indexed, if it is still in Zotero."""
        if not item.other_pdf_paths:
            return
        stored_hash = (self.store.get_document_meta(item.item_key) or {}).get("pdf_hash")
        for path in [item.pdf_path, *item.other_pdf_paths]:
            if self._pdf_hash(path) == stored_hash:
                item.pdf_path = path
                return

    def _bibliographic_meta(self, item: ZoteroItem) -> dict:
        """Return the item's Zotero details, in the format VectorStore stores."""
        return {
            "title": item.title,
            "authors": item.authors,
            "year": item.year,
            "citation_key": item.citation_key,
            "publication": item.publication,
            "journal_quartile": self.journal_ranker.lookup(item.publication) or "",
            "doi": item.doi,
            "tags": item.tags,
            "collections": item.collections,
        }

    def _needs_reindex(self, item: ZoteroItem) -> tuple[bool, str]:
        """Check if a document needs (re)indexing based on PDF hash.

        Returns:
            (needs_reindex, reason) where reason is:
            - "new": Document not in index
            - "changed": PDF hash differs from stored hash
            - "no_hash": Document indexed without hash, needs reindex
            - "current": Document is up-to-date, no reindex needed
        """
        existing_meta = self.store.get_document_meta(item.item_key)
        if not existing_meta:
            return True, "new"

        stored_hash = existing_meta.get("pdf_hash")
        if not stored_hash:
            return True, "no_hash"

        current_hash = self._pdf_hash(item.pdf_path)
        if stored_hash != current_hash:
            return True, "changed"

        return False, "current"

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def index_all(
        self,
        force_reindex: bool = False,
        limit: int | None = None,
        item_key: str | list[str] | None = None,
        title_pattern: str | None = None,
    ) -> dict:
        """
        Index all PDFs in Zotero library.

        Args:
            force_reindex: Delete and re-index matching items
            limit: Maximum number of items to index
            item_key: If provided, only index the item or items with these Zotero keys
            title_pattern: If provided, only index items matching this regex pattern

        Returns:
            Dict with 'results' (list[IndexResult]), summary counts, and a 'message'
            about any filter that matched no paper.
        """
        item_keys = [item_key] if isinstance(item_key, str) else item_key
        items = self.zotero.get_all_items_with_pdfs(
            item_keys=item_keys, title_pattern=title_pattern
        )
        items = [i for i in items if i.pdf_path and i.pdf_path.exists()]
        logger.info(f"Found {len(items)} matching papers with PDFs in Zotero library")
        message = _unmatched_message(items, item_keys, title_pattern)
        if message:
            logger.warning(message)
        if not items:
            return {
                "results": [], "message": message, "indexed": 0, "failed": 0,
                "empty": 0, "skipped": 0, "already_indexed": 0,
                "metadata_updated": 0,
            }

        if limit:
            items = items[:limit]
            logger.info(f"Limit applied: processing at most {limit} papers")

        # Docs to replace; deleted only once their new extraction is ready to store.
        pending_delete: set[str] = set()
        empty_docs = self._load_empty_docs()
        if force_reindex:
            existing = self.store.get_indexed_doc_ids()
            item_keys = {i.item_key for i in items}
            pending_delete = existing & item_keys
            indexed_ids = set()
            # Forget only the selected items, because we save this record over the whole file.
            empty_docs = {k: h for k, h in empty_docs.items() if k not in item_keys}
        else:
            indexed_ids = self.store.get_indexed_doc_ids()

        # Check for config mismatch
        current_hash = _config_hash(self.config)
        stored_hash = None
        if self._config_hash_path.exists():
            stored_hash = self._config_hash_path.read_text().strip()

        if stored_hash and stored_hash != current_hash and not force_reindex:
            logger.warning(
                "Config has changed since last index (chunk_size, overlap, embedding, or section settings). "
                "Run with --force to re-index, otherwise results may be inconsistent."
            )

        results: list[IndexResult] = []
        to_index: list[ZoteroItem] = []
        reindex_reasons: dict[str, str] = {}
        metadata_updated = 0

        for item in items:
            self._keep_indexed_pdf(item)
            if item.item_key in indexed_ids:
                needs_reindex, reason = self._needs_reindex(item)
                if needs_reindex:
                    pending_delete.add(item.item_key)
                    indexed_ids.discard(item.item_key)
                    reindex_reasons[item.item_key] = reason
                    logger.info(f"Reindexing {item.item_key}: {reason}")
                else:
                    if self.store.update_document_meta(
                        item.item_key, self._bibliographic_meta(item)
                    ):
                        metadata_updated += 1
                        logger.info(f"Updated metadata from Zotero for {item.item_key}")
                    continue

            if item.item_key in empty_docs:
                current_hash = self._pdf_hash(item.pdf_path)
                if current_hash == empty_docs[item.item_key]:
                    results.append(IndexResult(
                        item.item_key, item.title, "skipped",
                        reason="no extractable text (unchanged PDF)"))
                    continue
                else:
                    del empty_docs[item.item_key]
                    reindex_reasons[item.item_key] = "changed"

            to_index.append(item)

        reindex_count = len(reindex_reasons)
        n_skipped = sum(1 for r in results if r.status == "skipped")
        logger.info(
            f"Index plan: {len(to_index)} to index, "
            f"{reindex_count} to reindex (PDF changed), "
            f"{len(indexed_ids)} already indexed, "
            f"{n_skipped} skipped (empty/unchanged)"
        )
        if not to_index:
            logger.info("Nothing to index — all papers are up to date")

        quality_distribution: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0, "F": 0}
        aggregated_extraction_stats = {
            "total_pages": 0,
            "text_pages": 0,
            "ocr_pages": 0,
            "empty_pages": 0,
        }

        # ---- Phase 1: Extract all documents (vision specs collected but deferred) ----
        doc_extractions: dict[str, tuple[ZoteroItem, object]] = {}  # item_key -> (item, extraction)
        image_dirs: dict[str, Path] = {}

        total_to_extract = len(to_index)
        extraction_times: list[float] = []
        phase1_start = time.perf_counter()
        log_interval = 5  # log every N papers

        for i, item in enumerate(tqdm(to_index, desc="Extracting"), 1):
            t0 = time.perf_counter()
            image_dir = new_image_dir(self._figures_root, item.item_key)
            try:
                logger.debug(
                    f"Starting extraction {item.item_key}: "
                    f"title={item.title!r}, pdf={item.pdf_path}"
                )
                extraction = extract_document(
                    item.pdf_path,
                    write_images=True,
                    images_dir=image_dir,
                    ocr_language=self.config.ocr_language,
                    vision_api=self._vision_api,
                )
                doc_extractions[item.item_key] = (item, extraction)
                image_dirs[item.item_key] = image_dir
            except Exception as e:
                discard_image_dir(image_dir)
                logger.error(f"Failed to extract {item.item_key}: {type(e).__name__}: {e}")
                results.append(IndexResult(
                    item.item_key, item.title, "failed",
                    reason=f"{type(e).__name__}: {e}"))

            elapsed = time.perf_counter() - t0
            extraction_times.append(elapsed)

            if i % log_interval == 0 or i == total_to_extract:
                avg_time = sum(extraction_times) / len(extraction_times)
                remaining = total_to_extract - i
                eta_secs = avg_time * remaining
                if eta_secs >= 60:
                    eta_str = f"{eta_secs / 60:.1f}m"
                else:
                    eta_str = f"{eta_secs:.0f}s"
                logger.info(
                    f"Extraction: {i}/{total_to_extract} papers "
                    f"({avg_time:.1f}s avg, ETA {eta_str})"
                )

        phase1_elapsed = time.perf_counter() - phase1_start
        if total_to_extract > 0:
            logger.info(
                f"Extraction complete: {total_to_extract} papers in "
                f"{phase1_elapsed:.1f}s ({phase1_elapsed / total_to_extract:.1f}s avg)"
            )

        # ---- Phase 2: Resolve vision batch (one API call for all papers) ----
        if self._vision_api and doc_extractions:
            from .pdf_processor import resolve_pending_vision, PendingVisionWork
            pending_count = sum(
                len(v[1].pending_vision.specs)
                for v in doc_extractions.values()
                if v[1].pending_vision is not None and v[1].pending_vision.specs
            )
            pending_docs = sum(
                1 for v in doc_extractions.values()
                if v[1].pending_vision is not None and v[1].pending_vision.specs
            )
            if pending_count > 0:
                logger.info(
                    f"Vision: {pending_count} tables across {pending_docs} papers "
                    f"queued for Batch API (up to 3 waves, est. 10-30min per wave)"
                )
            phase2_start = time.perf_counter()
            resolve_pending_vision(
                {k: v[1] for k, v in doc_extractions.items()},
                self._vision_api,
            )
            phase2_elapsed = time.perf_counter() - phase2_start
            if pending_count > 0:
                logger.info(
                    f"Vision complete: {pending_count} tables in "
                    f"{phase2_elapsed / 60:.1f}min ({phase2_elapsed / max(pending_count, 1):.1f}s avg/table)"
                )

        # ---- Phase 3: Index each document (chunk, store, etc.) ----
        total_to_index = len(doc_extractions)
        index_times: list[float] = []
        phase3_start = time.perf_counter()
        if total_to_index > 0:
            logger.info(f"Indexing: chunking and storing {total_to_index} papers")

        for idx, (item_key, (item, extraction)) in enumerate(doc_extractions.items(), 1):
            t0 = time.perf_counter()
            try:
                n_chunks, n_tables, reason, extraction_stats, quality_grade = self._store_extraction(
                    item, extraction, image_dirs[item_key], replace=item_key in pending_delete
                )

                # Aggregate extraction stats
                for key in ["total_pages", "text_pages", "ocr_pages", "empty_pages"]:
                    aggregated_extraction_stats[key] += extraction_stats.get(key, 0)

                # Track quality distribution
                if quality_grade in quality_distribution:
                    quality_distribution[quality_grade] += 1

                if n_chunks > 0:
                    results.append(IndexResult(
                        item.item_key, item.title, "indexed",
                        n_chunks=n_chunks, n_tables=n_tables,
                        quality_grade=quality_grade))
                else:
                    empty_docs[item.item_key] = self._pdf_hash(item.pdf_path)
                    results.append(IndexResult(
                        item.item_key, item.title, "empty", reason=reason,
                        quality_grade=quality_grade))
                logger.debug(f"Completed {item.item_key}: {n_chunks} chunks, {n_tables} tables, quality {quality_grade}")
            except Exception as e:
                logger.error(f"Failed to index {item.item_key}: {type(e).__name__}: {e}")
                results.append(IndexResult(
                    item.item_key, item.title, "failed",
                    reason=f"{type(e).__name__}: {e}"))

            index_times.append(time.perf_counter() - t0)
            if idx % log_interval == 0 or idx == total_to_index:
                avg_t = sum(index_times) / len(index_times)
                remaining = total_to_index - idx
                eta_secs = avg_t * remaining
                eta_str = f"{eta_secs / 60:.1f}m" if eta_secs >= 60 else f"{eta_secs:.0f}s"
                logger.info(
                    f"Indexing: {idx}/{total_to_index} papers "
                    f"({avg_t:.1f}s avg, ETA {eta_str})"
                )

        phase3_elapsed = time.perf_counter() - phase3_start
        if total_to_index > 0:
            logger.info(
                f"Indexing complete: {total_to_index} papers in "
                f"{phase3_elapsed:.1f}s ({phase3_elapsed / total_to_index:.1f}s avg)"
            )

        self._save_empty_docs(empty_docs)

        counts = {
            "indexed": sum(1 for r in results if r.status == "indexed"),
            "failed": sum(1 for r in results if r.status == "failed"),
            "empty": sum(1 for r in results if r.status == "empty"),
            "skipped": sum(1 for r in results if r.status == "skipped"),
            "already_indexed": len(indexed_ids),
            "metadata_updated": metadata_updated,
            "quality_distribution": quality_distribution,
            "extraction_stats": aggregated_extraction_stats,
        }

        # Save config hash after successful indexing
        if counts["indexed"] > 0 or counts["already_indexed"] > 0:
            self._config_hash_path.write_text(current_hash)

        stats = refresh_index_stats(self.store)
        logger.info(
            f"Index stats refreshed: {stats['total_documents']} documents, "
            f"{stats['total_chunks']} chunks"
        )

        return {"results": results, "message": message, **counts}

    @property
    def _figures_root(self) -> Path:
        """Folder that holds the figure images of every paper."""
        return figures_root(self.config.chroma_db_path)

    def _store_extraction(
        self, item: ZoteroItem, extraction, image_dir: Path, *, replace: bool
    ) -> tuple[int, int, str, dict, str]:
        """Store an extraction, then delete the images that the index no longer uses.

        Parameters
        ----------
        item : ZoteroItem
            Paper to store.
        extraction : DocumentExtraction
            Extraction with its vision work resolved.
        image_dir : Path
            Folder of the images saved by this extraction.
        replace : bool
            True if the paper is already in the index.

        Returns
        -------
        tuple
            Result of ``_index_extraction``.
        """
        store = self._replace_document if replace else self._index_extraction
        try:
            result = store(item, extraction)
        except Exception:
            discard_image_dir(image_dir)
            raise
        keep_only_image_dir(image_dir)
        if result[0] == 0:
            # Delete these images too because a paper without chunks has no figure records.
            discard_image_dir(image_dir)
        return result

    def _extract_single(self, item: ZoteroItem, image_dir: Path):
        """Extract one document with its vision work resolved (index_all batches vision instead)."""
        if item.pdf_path is None or not item.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found for {item.item_key}")

        try:
            extraction = extract_document(
                item.pdf_path,
                write_images=True,
                images_dir=image_dir,
                ocr_language=self.config.ocr_language,
                vision_api=self._vision_api,
            )

            if extraction.pending_vision is not None and self._vision_api:
                from .pdf_processor import resolve_pending_vision
                resolve_pending_vision({item.item_key: extraction}, self._vision_api)
        except Exception:
            discard_image_dir(image_dir)
            raise

        return extraction

    def _index_document_detailed(self, item: ZoteroItem) -> tuple[int, int, str, dict, str]:
        """Extract and index a single document."""
        image_dir = new_image_dir(self._figures_root, item.item_key)
        extraction = self._extract_single(item, image_dir)
        return self._store_extraction(item, extraction, image_dir, replace=False)

    def _index_extraction(self, item: ZoteroItem, extraction) -> tuple[int, int, str, dict, str]:
        """
        Index a pre-extracted document (vision already resolved).

        Returns:
            (n_chunks, n_tables, reason, extraction_stats, quality_grade)
        """
        if not extraction.pages:
            return 0, 0, "PDF has 0 pages (corrupt or unreadable)", extraction.stats, "F"

        total_chars = sum(len(p.markdown) for p in extraction.pages)
        quality_grade = extraction.quality_grade

        logger.debug(
            f"  Extracted {len(extraction.pages)} pages, {total_chars} chars "
            f"(text: {extraction.stats['text_pages']}, "
            f"ocr: {extraction.stats['ocr_pages']}, "
            f"empty: {extraction.stats['empty_pages']}, "
            f"quality: {quality_grade})"
        )

        if total_chars == 0:
            return 0, 0, f"{len(extraction.pages)} pages but no text", extraction.stats, quality_grade

        # Chunk using the new interface
        chunks = self.chunker.chunk(
            extraction.full_markdown,
            extraction.pages,
            extraction.sections,
        )
        if not chunks:
            return 0, 0, f"{len(extraction.pages)} pages, {total_chars} chars but no chunks created", extraction.stats, quality_grade
        logger.debug(f"  Created {len(chunks)} chunks")

        # Store text chunks
        doc_meta = {
            **self._bibliographic_meta(item),
            "pdf_hash": self._pdf_hash(item.pdf_path),
            "quality_grade": quality_grade,
        }
        self.store.add_chunks(item.item_key, doc_meta, chunks)

        # Build reference map for table/figure placement
        from ._reference_matcher import match_references
        ref_map = match_references(extraction.full_markdown, chunks, extraction.tables, extraction.figures)

        # Enrich tables/figures with reference context.
        # Only for real captions (Table N / Figure N), not synthetic ones.
        import re
        from .pdf_processor import SYNTHETIC_CAPTION_PREFIX
        from ._reference_matcher import get_reference_context
        _TAB_NUM_RE = re.compile(r"(?:Table|Tab\.?)\s+(\d+)", re.IGNORECASE)
        _FIG_NUM_RE = re.compile(r"(?:Figure|Fig\.?)\s+(\d+)", re.IGNORECASE)
        for table in extraction.tables:
            if table.artifact_type:
                continue  # skip layout artifacts
            if table.caption and not table.caption.startswith(SYNTHETIC_CAPTION_PREFIX):
                m = _TAB_NUM_RE.search(table.caption)
                if m:
                    ctx = get_reference_context(extraction.full_markdown, chunks, ref_map, "table", int(m.group(1)))
                    table.reference_context = ctx
        for fig in extraction.figures:
            if fig.caption and not fig.caption.startswith(SYNTHETIC_CAPTION_PREFIX):
                m = _FIG_NUM_RE.search(fig.caption)
                if m:
                    ctx = get_reference_context(extraction.full_markdown, chunks, ref_map, "figure", int(m.group(1)))
                    fig.reference_context = ctx

        # Store tables if enabled (skip layout artifacts)
        n_tables = 0
        real_tables = [t for t in extraction.tables if not t.artifact_type]
        n_artifacts = len(extraction.tables) - len(real_tables)
        if real_tables:
            self.store.add_tables(item.item_key, doc_meta, real_tables, ref_map=ref_map)
            n_tables = len(real_tables)
        if n_artifacts:
            logger.debug(f"  Skipped {n_artifacts} artifact table(s)")
        logger.debug(f"  Extracted {n_tables} tables")

        # Store figures if enabled
        n_figures = 0
        if extraction.figures:
            try:
                self.store.add_figures(item.item_key, doc_meta, extraction.figures, ref_map=ref_map)
                n_figures = len(extraction.figures)
                logger.debug(f"  Extracted {n_figures} figures")
            except Exception as e:
                logger.warning(f"Figure storage failed for {item.item_key}: {e}")

        logger.debug(f"Indexed {item.item_key}: {len(chunks)} chunks, {n_tables} tables, {n_figures} figures, quality {quality_grade}")
        return len(chunks), n_tables, "", extraction.stats, quality_grade

    def index_document(self, item: ZoteroItem) -> int:
        """Index a single document. Returns number of chunks created."""
        n_chunks, _n_tables, _reason, _stats, _quality = self._index_document_detailed(item)
        return n_chunks

    def _replace_document(self, item: ZoteroItem, extraction) -> tuple[int, int, str, dict, str]:
        """Swap a stored document for its new extraction; the old chunks come back if storing fails."""
        snapshot = self.store.snapshot_document(item.item_key)
        self.store.delete_document(item.item_key)
        try:
            return self._index_extraction(item, extraction)
        except Exception:
            # Drop any partially stored replacement before restoring.
            self.store.delete_document(item.item_key)
            self.store.restore_document(snapshot)
            raise

    def reindex_document(self, item_key: str) -> int:
        """Re-index a specific document; the old copy is kept until the new one is stored."""
        item = self.zotero.get_item(item_key)
        if not item:
            return 0
        self._keep_indexed_pdf(item)
        image_dir = new_image_dir(self._figures_root, item.item_key)
        extraction = self._extract_single(item, image_dir)
        n_chunks, _n_tables, _reason, _stats, _quality = self._store_extraction(
            item, extraction, image_dir, replace=True
        )
        return n_chunks

    # ------------------------------------------------------------------
    # Figure image repair
    # ------------------------------------------------------------------

    def repair_figures(
        self,
        limit: int | None = None,
        item_key: str | list[str] | None = None,
        title_pattern: str | None = None,
    ) -> list[FigureRepairResult]:
        """
        Render figure images again for papers whose images are not in their own folder.

        Update only the image paths in the index, without calling a paid API. Leave the
        path empty if no detected figure matches the stored one. You can stop the repair
        and run it again to continue. Do not index papers at the same time.

        Parameters
        ----------
        limit : int, optional
            Maximum number of papers to repair.
        item_key : str or list of str, optional
            Repair only the papers with these Zotero keys.
        title_pattern : str, optional
            Repair only the papers whose title matches this regex.

        Returns
        -------
        list of FigureRepairResult
            One result for each paper that needed a repair.
        """
        item_keys = [item_key] if isinstance(item_key, str) else item_key
        items = {
            i.item_key: i for i in self.zotero.get_all_items_with_pdfs(
                item_keys=item_keys, title_pattern=title_pattern
            )
        }
        damaged = {}
        for doc_id, figures in self.store.get_figures().items():
            if title_pattern and doc_id not in items:
                continue
            if item_keys and doc_id not in item_keys:
                continue
            if any(
                meta.get("image_path")
                and not own_image_path(self._figures_root, doc_id, meta["image_path"])
                for meta in figures.values()
            ):
                damaged[doc_id] = figures

        results = []
        # Skip papers without a PDF before applying the limit, or they would use it up on every run.
        repairable = {}
        for doc_id, figures in damaged.items():
            meta = next(iter(figures.values()))
            path = self._find_indexed_pdf(items.get(doc_id), meta.get("pdf_hash"))
            if path is None:
                results.append(FigureRepairResult(
                    doc_id, meta.get("doc_title", ""), "no_pdf",
                    reason="the indexed PDF is not in Zotero"))
            else:
                repairable[doc_id] = path
        selected = list(repairable.items())[:limit]

        for doc_id, path in tqdm(selected, desc="Repairing figures"):
            figures = damaged[doc_id]
            title = next(iter(figures.values())).get("doc_title", "")
            try:
                n_repaired, unmatched = self._repair_document_figures(doc_id, path, figures)
                results.append(FigureRepairResult(
                    doc_id, title, "repaired", n_repaired=n_repaired, unmatched=unmatched))
            except Exception as e:
                logger.error(f"Failed to repair figures of {doc_id}: {type(e).__name__}: {e}")
                results.append(FigureRepairResult(
                    doc_id, title, "failed", reason=f"{type(e).__name__}: {e}"))
        return results

    def _find_indexed_pdf(self, item: ZoteroItem | None, pdf_hash: str | None) -> Path | None:
        """Return the item's PDF with the given hash, or None."""
        if item is None or not pdf_hash:
            return None
        for path in [item.pdf_path, *item.other_pdf_paths]:
            if path and path.exists() and self._pdf_hash(path) == pdf_hash:
                return path
        return None

    def _repair_document_figures(
        self, doc_id: str, pdf_path: Path, figures: dict[str, dict]
    ) -> tuple[int, list[str]]:
        """Render one paper's stored figures into its own folder and update their paths.

        Parameters
        ----------
        doc_id : str
            Zotero item key of the paper.
        pdf_path : Path
            PDF that was indexed.
        figures : dict of str to dict
            Metadata of the stored figures, by chunk ID.

        Returns
        -------
        n_repaired : int
            Number of figures with a new image.
        unmatched : list of str
            Captions of the figures left without an image.
        """
        by_page: dict[int, list[str]] = {}
        for chunk_id, meta in figures.items():
            by_page.setdefault(meta["page_num"], []).append(chunk_id)
        detected = detect_document_figures(
            pdf_path, list(by_page), ocr_language=self.config.ocr_language
        )

        image_dir = new_image_dir(self._figures_root, doc_id)
        image_paths = dict.fromkeys(figures, "")
        try:
            with pymupdf.open(str(pdf_path)) as doc:
                for page_num, chunk_ids in by_page.items():
                    matches = match_figures(
                        [figures[c] for c in chunk_ids],
                        [f for f in detected if f.page_num == page_num],
                    )
                    for i, fig in matches.items():
                        image = render_figure(
                            doc, page_num, fig.bbox, image_dir, fig.figure_index
                        )
                        if image:
                            image_paths[chunk_ids[i]] = str(image)
            self.store.update_image_paths(image_paths)
        except Exception:
            discard_image_dir(image_dir)
            raise
        keep_only_image_dir(image_dir)
        unmatched = [figures[c].get("caption", "") for c, path in image_paths.items() if not path]
        return len(figures) - len(unmatched), unmatched

    def get_stats(self) -> dict:
        """Get index statistics."""
        doc_ids = self.store.get_indexed_doc_ids()
        total_chunks = self.store.count()
        return {
            "total_documents": len(doc_ids),
            "total_chunks": total_chunks,
            "avg_chunks_per_doc": round(total_chunks / len(doc_ids), 1) if doc_ids else 0,
        }

