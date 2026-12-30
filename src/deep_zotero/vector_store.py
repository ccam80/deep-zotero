"""ChromaDB vector storage with chunk management."""
import logging
import re
import chromadb
from chromadb.config import Settings
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from .models import Chunk, StoredChunk
from .interfaces import EmbedderProtocol

if TYPE_CHECKING:
    from .models import ExtractedTable

logger = logging.getLogger(__name__)

METADATA_SCAN_BATCH = 5000


def _ref_chunk_index(ref_map: dict, element_type: str, item) -> int:
    """Look up chunk_index from ref_map using caption number."""
    caption = getattr(item, 'caption', None)
    if caption:
        m = re.search(r"(\d+)", caption)
        if m:
            return ref_map.get((element_type, int(m.group(1))), -1)
    return -1


def _bibliographic_fields(doc_meta: dict) -> dict:
    """Return the chunk metadata for the details a user enters in Zotero."""
    authors = doc_meta.get("authors", "")
    tags = doc_meta.get("tags", "")
    return {
        "doc_title": doc_meta.get("title", ""),
        "authors": authors,
        "authors_lower": authors.lower(),  # For case-insensitive search
        "year": doc_meta.get("year") or 0,
        "citation_key": doc_meta.get("citation_key", ""),
        "publication": doc_meta.get("publication", ""),
        "journal_quartile": doc_meta.get("journal_quartile", ""),
        "doi": doc_meta.get("doi", ""),
        "tags": tags,
        "tags_lower": tags.lower(),  # For case-insensitive search
        "collections": doc_meta.get("collections", ""),
    }


def _ignoring_order(fields: dict) -> dict:
    """Return the fields with tags and collections as sets, for comparison."""
    return {
        name: set(value.split("; ")) if name in ("tags", "tags_lower", "collections") else value
        for name, value in fields.items()
    }


class EmbeddingDimensionMismatchError(Exception):
    """Raised when embedder dimensions don't match existing index."""


class VectorStore:
    """
    ChromaDB-backed vector store for document chunks.

    Handles:
    - Adding chunks with metadata
    - Semantic search with filters
    - Adjacent chunk retrieval for context expansion
    - Document-level operations (delete, list)
    """

    def __init__(self, db_path: Path, embedder: EmbedderProtocol):
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(anonymized_telemetry=False)
        )

        # Get embedder dimensions
        embedder_dims = getattr(embedder, 'dimensions', None)

        # Check if collection exists and has data
        try:
            existing = self.client.get_collection("chunks")
            existing_count = existing.count()
            if existing_count > 0 and embedder_dims is not None:
                # Check stored dimension in metadata
                stored_dims = existing.metadata.get("embedding_dimensions")
                if stored_dims is not None and stored_dims != embedder_dims:
                    raise EmbeddingDimensionMismatchError(
                        f"Embedding dimension mismatch: index has {stored_dims} dimensions "
                        f"but current embedder uses {embedder_dims} dimensions. "
                        f"Delete the index and reindex with --force, or switch back to "
                        f"the original embedding provider.\n"
                        f"Index path: {db_path}"
                    )
        except (ValueError, chromadb.errors.NotFoundError):
            # Collection doesn't exist yet, that's fine
            pass

        # Create or get collection with dimension metadata
        metadata = {"hnsw:space": "cosine"}
        if embedder_dims is not None:
            metadata["embedding_dimensions"] = embedder_dims

        self.collection = self.client.get_or_create_collection(
            name="chunks",
            metadata=metadata
        )
        self.embedder = embedder

    def add_chunks(self, doc_id: str, doc_meta: dict, chunks: list[Chunk]) -> None:
        """
        Add all chunks for a document.

        Args:
            doc_id: Unique document identifier (Zotero item key)
            doc_meta: Document metadata (title, authors, year)
            chunks: List of Chunk objects to store
        """
        if not chunks:
            return

        ids = [f"{doc_id}_chunk_{c.chunk_index:04d}" for c in chunks]
        texts = [c.text for c in chunks]

        # Use RETRIEVAL_DOCUMENT task type
        embeddings = self.embedder.embed(texts, task_type="RETRIEVAL_DOCUMENT")

        metadatas = [
            {
                "doc_id": doc_id,
                **_bibliographic_fields(doc_meta),
                "pdf_hash": doc_meta.get("pdf_hash", ""),  # Feature 6: for update detection
                "quality_grade": doc_meta.get("quality_grade", ""),  # Feature 11: extraction quality
                "page_num": c.page_num,
                "chunk_index": c.chunk_index,
                "total_chunks": len(chunks),
                "char_start": c.char_start,
                "char_end": c.char_end,
                "section": c.section,
                "section_confidence": c.section_confidence,
                "chunk_type": "text",
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def add_tables(
        self,
        doc_id: str,
        doc_meta: dict,
        tables: list["ExtractedTable"],
        ref_map: dict[tuple[str, int], int] | None = None,
    ) -> None:
        """
        Add table chunks for a document.

        Tables are stored as separate chunks with markdown representation.
        Chunk IDs use format: {doc_id}_table_{page:04d}_{table_idx:02d}

        Args:
            doc_id: Unique document identifier (Zotero item key)
            doc_meta: Document metadata (title, authors, year, etc.)
            tables: List of ExtractedTable objects to store
        """
        if not tables:
            return

        ids = [
            f"{doc_id}_table_{t.page_num:04d}_{t.table_index:02d}"
            for t in tables
        ]
        texts = [t.to_markdown() for t in tables]

        # Use RETRIEVAL_DOCUMENT task type
        embeddings = self.embedder.embed(texts, task_type="RETRIEVAL_DOCUMENT")

        metadatas = [
            {
                "doc_id": doc_id,
                **_bibliographic_fields(doc_meta),
                "pdf_hash": doc_meta.get("pdf_hash", ""),  # Feature 6: for update detection
                "quality_grade": doc_meta.get("quality_grade", ""),  # Feature 11: extraction quality
                "page_num": t.page_num,
                "chunk_index": _ref_chunk_index(ref_map, "table", t) if ref_map else -1,
                "chunk_type": "table",
                "table_index": t.table_index,
                "table_caption": t.caption or "",  # None -> empty string for ChromaDB
                "table_num_rows": t.num_rows,
                "table_num_cols": t.num_cols,
                "reference_context": getattr(t, 'reference_context', '') or "",
                # Section detection doesn't apply to tables
                "section": "table",
                "section_confidence": 1.0,
            }
            for t in tables
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def add_figures(
        self,
        doc_id: str,
        doc_meta: dict,
        figures: list,
        ref_map: dict[tuple[str, int], int] | None = None,
    ) -> None:
        """Add figure chunks to the store.

        Figures are stored as separate chunks with caption as text.
        Chunk IDs use format: {doc_id}_fig_{page:03d}_{fig_idx:02d}

        Args:
            doc_id: Document ID (Zotero item key)
            doc_meta: Document-level metadata
            figures: List of ExtractedFigure objects
        """
        if not figures:
            return

        ids = []
        documents = []
        metadatas = []

        for fig in figures:
            chunk_id = f"{doc_id}_fig_{fig.page_num:03d}_{fig.figure_index:02d}"

            # Use caption for embedding, or fallback text for orphans
            text = fig.to_searchable_text()

            metadata = {
                "doc_id": doc_id,
                **_bibliographic_fields(doc_meta),
                "pdf_hash": doc_meta.get("pdf_hash", ""),
                "quality_grade": doc_meta.get("quality_grade", ""),
                "chunk_type": "figure",
                "page_num": fig.page_num,
                "chunk_index": _ref_chunk_index(ref_map, "figure", fig) if ref_map else -1,
                "figure_index": fig.figure_index,
                "caption": fig.caption or "",  # Empty string for orphans
                "image_path": str(fig.image_path) if fig.image_path else "",
                "reference_context": getattr(fig, 'reference_context', '') or "",
                # Section detection doesn't apply to figures
                "section": "figure",
                "section_confidence": 1.0,
            }

            ids.append(chunk_id)
            documents.append(text)
            metadatas.append(metadata)

        if ids:
            embeddings = self.embedder.embed(documents, task_type="RETRIEVAL_DOCUMENT")
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict | None = None,
        where_document: dict | None = None,
    ) -> list[StoredChunk]:
        """
        Search for similar chunks.

        Args:
            query: Search query text
            top_k: Number of results to return
            filters: Optional ChromaDB where clause
            where_document: Optional ChromaDB where_document clause. Applied
                inside the similarity query, so it constrains what is searched
                rather than filtering what was already returned.

        Returns:
            List of StoredChunk objects sorted by similarity
        """
        # Use RETRIEVAL_QUERY task type for asymmetric search
        query_embedding = self.embedder.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filters,
            where_document=where_document or None,
            include=["documents", "metadatas", "distances"]
        )

        chunks = []
        if results['ids'] and results['ids'][0]:
            for i, chunk_id in enumerate(results['ids'][0]):
                chunks.append(StoredChunk(
                    id=chunk_id,
                    text=results['documents'][0][i],
                    metadata=results['metadatas'][0][i],
                    score=1 - results['distances'][0][i]  # Convert distance to similarity
                ))
        return chunks

    def get_adjacent_chunks(
        self,
        doc_id: str,
        chunk_index: int,
        window: int = 2
    ) -> list[StoredChunk]:
        """
        Get chunks adjacent to a given chunk for context expansion.

        Args:
            doc_id: Document ID
            chunk_index: Center chunk index
            window: Number of chunks before/after to include

        Returns:
            List of chunks sorted by chunk_index
        """
        results = self.collection.get(
            where={
                "$and": [
                    {"doc_id": {"$eq": doc_id}},
                    {"chunk_index": {"$gte": chunk_index - window}},
                    {"chunk_index": {"$lte": chunk_index + window}}
                ]
            },
            include=["documents", "metadatas"]
        )

        chunks = []
        if results['ids']:
            for i, chunk_id in enumerate(results['ids']):
                chunks.append(StoredChunk(
                    id=chunk_id,
                    text=results['documents'][i],
                    metadata=results['metadatas'][i]
                ))

        return sorted(chunks, key=lambda c: c.metadata['chunk_index'])

    @staticmethod
    def _select(doc_id: str, chunk_types: list[str] | None) -> dict:
        """Return a filter for a document's chunks, or for only its chunks of some types."""
        if chunk_types is None:
            return {"doc_id": {"$eq": doc_id}}
        return {"$and": [{"doc_id": {"$eq": doc_id}}, {"chunk_type": {"$in": chunk_types}}]}

    def delete_document(self, doc_id: str, chunk_types: list[str] | None = None) -> None:
        """Remove a document's chunks, or only those of the given types."""
        self.collection.delete(where=self._select(doc_id, chunk_types))

    def get_text_chunks(self, doc_id: str) -> list[Chunk]:
        """Return the text chunks of a document in reading order."""
        found = self.collection.get(
            where=self._select(doc_id, ["text"]), include=["documents", "metadatas"]
        )
        chunks = [
            Chunk(
                text=text,
                chunk_index=meta["chunk_index"],
                page_num=meta["page_num"],
                char_start=meta["char_start"],
                char_end=meta["char_end"],
                section=meta["section"],
                section_confidence=meta["section_confidence"],
            )
            for text, meta in zip(found["documents"], found["metadatas"], strict=True)
        ]
        return sorted(chunks, key=lambda c: c.chunk_index)

    def set_visuals_version(self, doc_id: str, version: str) -> None:
        """Record on a document's chunks which method extracted its figures and tables."""
        ids = self.collection.get(where=self._select(doc_id, None), include=[])["ids"]
        if ids:
            self.collection.update(ids=ids, metadatas=[{"visuals_version": version}] * len(ids))

    def update_document_meta(self, doc_id: str, doc_meta: dict) -> bool:
        """
        Update a document's bibliographic metadata, keeping its embeddings.

        Parameters
        ----------
        doc_id : str
            Zotero item key of an indexed document.
        doc_meta : dict
            Current metadata, with the same keys as for ``add_chunks``.

        Returns
        -------
        bool
            True if the stored metadata was out of date.
        """
        stored = self.get_document_meta(doc_id)
        if stored is None:
            return False
        fields = _bibliographic_fields(doc_meta)
        current = {name: stored.get(name, "") for name in fields}
        if _ignoring_order(current) == _ignoring_order(fields):
            return False

        ids = self.collection.get(where={"doc_id": {"$eq": doc_id}}, include=[])["ids"]
        self.collection.update(ids=ids, metadatas=[fields] * len(ids))
        return True

    def snapshot_document(self, doc_id: str, chunk_types: list[str] | None = None) -> dict:
        """Copy a document's chunks, or only those of the given types, for restore_document."""
        snap: dict = {"ids": [], "documents": [], "embeddings": [], "metadatas": []}
        offset = 0
        while True:
            page = self.collection.get(
                where=self._select(doc_id, chunk_types),
                include=["documents", "embeddings", "metadatas"],
                limit=METADATA_SCAN_BATCH,
                offset=offset,
            )
            if not page["ids"]:
                break
            snap["ids"].extend(page["ids"])
            snap["documents"].extend(page["documents"])
            snap["embeddings"].extend(e.tolist() if hasattr(e, "tolist") else list(e) for e in page["embeddings"])
            snap["metadatas"].extend(page["metadatas"])
            offset += len(page["ids"])
        return snap

    def restore_document(self, snapshot: dict) -> None:
        """Re-add chunks captured by snapshot_document."""
        if not snapshot["ids"]:
            return
        self.collection.add(
            ids=snapshot["ids"],
            documents=snapshot["documents"],
            embeddings=snapshot["embeddings"],
            metadatas=snapshot["metadatas"],
        )

    def get_indexed_doc_ids(self) -> set[str]:
        """Get set of all indexed document IDs.

        Memory-efficient: extracts doc_id from chunk IDs without loading metadata.
        Handles text chunks ({doc_id}_chunk_{index:04d}),
        table chunks ({doc_id}_table_{page:04d}_{table_idx:02d}),
        and figure chunks ({doc_id}_fig_{page:03d}_{fig_idx:02d}).
        """
        results = self.collection.get(include=[])  # IDs only, no documents/metadata
        if not results['ids']:
            return set()

        doc_ids = set()
        for chunk_id in results['ids']:
            # Handle text chunks, table chunks, and figure chunks
            if '_chunk_' in chunk_id:
                parts = chunk_id.rsplit('_chunk_', 1)
            elif '_table_' in chunk_id:
                parts = chunk_id.rsplit('_table_', 1)
            elif '_fig_' in chunk_id:
                parts = chunk_id.rsplit('_fig_', 1)
            else:
                continue
            if len(parts) == 2:
                doc_ids.add(parts[0])
        return doc_ids

    def count(self) -> int:
        """Return total number of chunks."""
        return self.collection.count()

    def get_document_meta(self, doc_id: str) -> dict | None:
        """Get metadata for a document's first chunk.

        Useful for checking stored metadata (e.g., pdf_hash) without
        loading full document content.

        Args:
            doc_id: Document ID to look up

        Returns:
            Metadata dict from first chunk, or None if not found
        """
        results = self.collection.get(
            where={"doc_id": {"$eq": doc_id}},
            limit=1,
            include=["metadatas"]
        )
        if results["metadatas"]:
            return results["metadatas"][0]
        return None

    @staticmethod
    def build_word_filter(words: list[str], operator: str = "AND") -> dict:
        """Build a Chroma ``where_document`` clause matching whole words.

        Each term becomes a case-insensitive word-boundary regex, so "heart"
        matches "Heart" but not "hearth". Chroma rejects ``$and``/``$or`` with
        fewer than two operands, so a single term is returned bare.
        """
        clauses = [{"$regex": rf"(?i)\b{re.escape(w)}\b"} for w in words]
        if len(clauses) == 1:
            return clauses[0]
        return {"$or" if operator.upper() == "OR" else "$and": clauses}

    def match_chunks(
        self,
        words: list[str],
        operator: str = "AND",
        where: dict | None = None,
        batch_size: int = METADATA_SCAN_BATCH,
    ) -> list[StoredChunk]:
        """Return every chunk whose text contains the given words, unscored, read in pages."""
        if not words:
            return []

        word_filter = self.build_word_filter(words, operator)
        chunks: list[StoredChunk] = []
        offset = 0
        while True:
            batch = self.collection.get(
                where=where or None,
                where_document=word_filter,
                include=["documents", "metadatas"],
                limit=batch_size,
                offset=offset,
            )
            ids = batch.get("ids") or []
            if not ids:
                return chunks
            chunks.extend(
                StoredChunk(id=cid, text=doc, metadata=meta)
                for cid, doc, meta in zip(
                    ids,
                    batch.get("documents") or [],
                    batch.get("metadatas") or [],
                )
            )
            if len(ids) < batch_size:
                return chunks
            offset += len(ids)

    def iter_metadatas(self, batch_size: int = METADATA_SCAN_BATCH) -> Iterator[dict]:
        """Yield the metadata of every chunk in the collection, one page at a time."""
        offset = 0
        while True:
            batch = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=["metadatas"],
            )
            metadatas = batch.get("metadatas") or []
            if not metadatas:
                return
            yield from metadatas
            if len(metadatas) < batch_size:
                return
            offset += len(metadatas)
