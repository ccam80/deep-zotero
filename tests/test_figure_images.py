"""Test that you get each paper's own figure images."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from deep_zotero.figure_images import own_image_path, render_figure
from deep_zotero.indexer import Indexer
from deep_zotero.models import (
    Chunk,
    DocumentExtraction,
    ExtractedFigure,
    PageExtraction,
    ZoteroItem,
)
from deep_zotero.vector_store import VectorStore

BBOX = (50, 50, 150, 150)
COLORS = {"RED": (255, 0, 0), "BLUE": (0, 0, 255)}


def _figure(caption: str | None, position: int = 0, page: int = 1) -> ExtractedFigure:
    return ExtractedFigure(page_num=page, figure_index=position, bbox=BBOX, caption=caption)


def _fake_extract(pdf_path, *, images_dir, **_kwargs) -> DocumentExtraction:
    """Return an extraction with one figure, and save the figure's image."""
    fig = _figure("Figure 1. A square.")
    with pymupdf.open(str(pdf_path)) as doc:
        fig.image_path = render_figure(doc, 1, fig.bbox, Path(images_dir), 0)
    return DocumentExtraction(
        pages=[PageExtraction(page_num=1, markdown="Some text", char_start=0)],
        full_markdown="Some text", sections=[], tables=[], figures=[fig],
        stats={"text_pages": 1, "ocr_pages": 0, "empty_pages": 0}, quality_grade="A",
    )


@pytest.fixture
def indexer(mock_config, tmp_path: Path):
    """Return an indexer for two papers with a figure in the same position."""
    items = []
    for key, color in COLORS.items():
        path = tmp_path / f"{key}.pdf"
        with pymupdf.open() as doc:
            doc.new_page().draw_rect(BBOX, fill=[c / 255 for c in color], width=0)
            doc.save(str(path))
        items.append(ZoteroItem(item_key=key, title=key, authors="A", year=2024, pdf_path=path))

    embedder = MagicMock()
    embedder.dimensions = 8
    embedder.embed.side_effect = lambda texts, **_: [[0.1] * 8 for _ in texts]

    ix = Indexer.__new__(Indexer)
    ix.items = items
    ix.config = mock_config
    ix.zotero = MagicMock()
    ix.zotero.get_all_items_with_pdfs.side_effect = lambda item_keys=None, title_pattern=None: [
        i for i in ix.items if not item_keys or i.item_key in item_keys
    ]
    ix.zotero.get_item.side_effect = lambda key: next(i for i in items if i.item_key == key)
    ix.embedder = embedder
    ix.store = VectorStore(mock_config.chroma_db_path, embedder)
    ix.chunker = MagicMock()
    ix.chunker.chunk.return_value = [Chunk(
        text="Some text", page_num=1, chunk_index=0, char_start=0, char_end=9,
        section="methods", section_confidence=1.0,
    )]
    ix.journal_ranker = MagicMock()
    ix.journal_ranker.lookup.return_value = None
    ix._vision_api = None
    ix._empty_docs_path = mock_config.chroma_db_path / "empty_docs.json"
    ix._config_hash_path = mock_config.chroma_db_path / "config_hash.txt"
    with patch("deep_zotero.indexer.extract_document", side_effect=_fake_extract):
        yield ix


def _stored_path(ix: Indexer, key: str) -> str:
    (meta,) = ix.store.collection.get(
        where={"$and": [{"doc_id": key}, {"chunk_type": "figure"}]}, include=["metadatas"]
    )["metadatas"]
    return meta["image_path"]


def _shows_own_figure(ix: Indexer, key: str) -> bool:
    pix = pymupdf.Pixmap(_stored_path(ix, key))
    return pix.pixel(pix.width // 2, pix.height // 2) == COLORS[key]


def _saved_images(ix: Indexer, key: str) -> list[Path]:
    return list((ix._figures_root / key).rglob("*.png"))


class TestIndexing:
    def test_figures_in_the_same_position_keep_their_own_images(self, indexer: Indexer):
        indexer.index_all()

        assert all(_shows_own_figure(indexer, key) for key in COLORS)

    @pytest.mark.parametrize("reindex", [
        lambda ix: ix.index_all(force_reindex=True, item_key="RED"),
        lambda ix: ix.reindex_document("RED"),
    ])
    def test_reindexing_replaces_the_old_images(self, indexer: Indexer, reindex):
        indexer.index_all()
        old = _stored_path(indexer, "RED")

        reindex(indexer)

        assert not Path(old).exists()
        assert _saved_images(indexer, "RED") == [Path(_stored_path(indexer, "RED"))]
        assert _shows_own_figure(indexer, "BLUE")

    def test_failed_store_keeps_the_old_images(self, indexer: Indexer):
        indexer.index_all()
        old = _stored_path(indexer, "RED")
        indexer.embedder.embed.side_effect = RuntimeError("embedding down")

        indexer.index_all(force_reindex=True)

        assert _stored_path(indexer, "RED") == old
        assert _saved_images(indexer, "RED") == [Path(old)]

    def test_failed_extraction_keeps_the_old_images(self, indexer: Indexer):
        indexer.index_all()
        old = _stored_path(indexer, "RED")

        def fail_after_saving(*args, **kwargs):
            _fake_extract(*args, **kwargs)
            raise RuntimeError("bad pdf")

        with patch("deep_zotero.indexer.extract_document", side_effect=fail_after_saving):
            indexer.index_all(force_reindex=True)

        assert _saved_images(indexer, "RED") == [Path(old)]

    def test_paper_without_chunks_keeps_no_images(self, indexer: Indexer):
        indexer.index_all()
        indexer.chunker.chunk.return_value = []

        indexer.index_all(force_reindex=True, item_key="RED")

        assert not (indexer._figures_root / "RED").exists()


class TestRemoval:
    def test_full_run_removes_a_paper_that_is_not_in_zotero(self, indexer: Indexer):
        indexer.index_all()
        indexer.items[:] = [i for i in indexer.items if i.item_key != "RED"]

        result = indexer.index_all(limit=1)

        assert result["removed"] == 1
        assert indexer.store.get_indexed_doc_ids() == {"BLUE"}
        assert not (indexer._figures_root / "RED").exists()
        assert _shows_own_figure(indexer, "BLUE")

    def test_run_on_selected_papers_removes_nothing(self, indexer: Indexer):
        indexer.index_all()

        assert indexer.index_all(item_key="RED")["removed"] == 0
        assert indexer.store.get_indexed_doc_ids() == set(COLORS)

    def test_removed_empty_paper_is_forgotten(self, indexer: Indexer):
        indexer._save_empty_docs({"GONE": "hash"})

        indexer.index_all()

        assert "GONE" not in indexer._load_empty_docs()


class TestOwnImagePath:
    def test_only_an_existing_image_in_the_papers_folder_is_returned(self, tmp_path: Path):
        own, shared = tmp_path / "RED" / "run" / "a.png", tmp_path / "a.png"
        own.parent.mkdir(parents=True)
        own.touch()
        shared.touch()

        assert own_image_path(tmp_path, "RED", str(own)) == str(own)
        assert own_image_path(tmp_path, "BLUE", str(own)) == ""
        assert own_image_path(tmp_path, "RED", str(shared)) == ""
        assert own_image_path(tmp_path, "RED", str(own.with_name("missing.png"))) == ""
        assert own_image_path(tmp_path, "RED", "") == ""


class TestRenderFigure:
    def test_image_shows_the_box(self, tmp_path: Path):
        with pymupdf.open() as doc:
            doc.new_page().draw_rect(BBOX, fill=(1, 0, 0), width=0)
            path = render_figure(doc, 1, BBOX, tmp_path / "images", 0)

        pix = pymupdf.Pixmap(str(path))
        corners = [(1, 1), (pix.width - 2, pix.height - 2)]
        assert [pix.pixel(x, y) for x, y in corners] == [(255, 0, 0)] * 2

    def test_figure_on_a_missing_page_gives_no_path(self, tmp_path: Path):
        with pymupdf.open() as doc:
            doc.new_page()
            assert render_figure(doc, 5, BBOX, tmp_path, 0) is None
