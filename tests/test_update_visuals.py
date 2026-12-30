"""Tests for updating the figures and tables of indexed papers."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from deep_zotero import cli
from deep_zotero.figure_images import render_figure
from deep_zotero.indexer import Indexer
from deep_zotero.models import Chunk, ExtractedFigure, ExtractedTable, ZoteroItem
from deep_zotero.vector_store import VectorStore
from deep_zotero.visuals import Visuals

TEXT = ["We measured both groups.", "Table 1 lists the results."]
BBOX = (50, 50, 150, 150)


def _visuals(work) -> Visuals:
    """Return a new figure and table, and save the figure's image."""
    with pymupdf.open(str(work.pdf_path)) as doc:
        image = render_figure(doc, 1, BBOX, work.images_dir, 0)
    return Visuals(
        figures=[ExtractedFigure(1, 0, BBOX, "Figure 1. New plot", image)],
        tables=[ExtractedTable(1, 0, BBOX, ["A"], [["1"]], "Table 1. New results", number="1")],
    )


@pytest.fixture
def indexer(mock_config, tmp_path: Path):
    """Return an indexer for two papers that have an old figure each."""
    embedder = MagicMock()
    embedder.dimensions = 8
    embedder.embed.side_effect = lambda texts, **_: [[0.1] * 8 for _ in texts]

    ix = Indexer.__new__(Indexer)
    ix.config = mock_config
    ix.store = VectorStore(mock_config.chroma_db_path, embedder)
    ix.journal_ranker = MagicMock()
    ix.journal_ranker.lookup.return_value = None
    ix._vision_api = MagicMock()
    items = []
    for key in ("ONE", "TWO"):
        path = tmp_path / f"{key}.pdf"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((60, 60), key)
            doc.save(str(path))
        items.append(ZoteroItem(item_key=key, title=key, authors="A", year=2024, pdf_path=path))
        meta = {"title": key, "pdf_hash": ix._pdf_hash(path), "quality_grade": "B"}
        ix.store.add_chunks(key, meta, [
            Chunk(text, i, 1, i * 40, i * 40 + len(text), "results") for i, text in enumerate(TEXT)
        ])
        ix.store.add_figures(key, meta, [ExtractedFigure(1, 0, BBOX, "Figure 9. Old plot")])
    ix.zotero = MagicMock()
    ix.zotero.get_all_items_with_pdfs.side_effect = lambda item_keys=None, title_pattern=None: [
        i for i in items if not item_keys or i.item_key in item_keys
    ]
    return ix


@pytest.fixture
def extract():
    with patch(
        "deep_zotero.visuals.extract_visuals",
        side_effect=lambda pending, _api: {key: _visuals(work) for key, work in pending.items()},
    ) as mock:
        yield mock


def _stored(ix: Indexer, key: str, kind: str) -> list[tuple[str, dict]]:
    found = ix.store.collection.get(
        where={"$and": [{"doc_id": key}, {"chunk_type": kind}]}, include=["documents", "metadatas"]
    )
    return list(zip(found["documents"], found["metadatas"]))


def test_new_figures_and_tables_replace_the_old_and_the_text_stays(indexer: Indexer, extract):
    before = indexer.store.get_text_chunks("ONE")

    results = indexer.update_visuals()

    assert {r.status for r in results} == {"indexed"}
    assert indexer.store.get_text_chunks("ONE") == before
    [(_, figure)] = _stored(indexer, "ONE", "figure")
    assert figure["caption"] == "Figure 1. New plot"
    assert Path(figure["image_path"]).is_file()
    assert figure["quality_grade"] == "B"


def test_table_is_stored_with_the_text_that_refers_to_it(indexer: Indexer, extract):
    indexer.update_visuals()

    [(_, table)] = _stored(indexer, "ONE", "table")
    assert table["chunk_index"] == 1
    assert table["reference_context"] == TEXT[1]


def test_updated_papers_are_not_updated_again(indexer: Indexer, extract):
    first = indexer.update_visuals(limit=1)
    second = indexer.update_visuals()

    assert len(first) == len(second) == 1
    assert {r.item_key for r in first + second} == {"ONE", "TWO"}
    assert indexer.update_visuals() == []


def test_paper_with_a_failed_page_keeps_its_old_figures(indexer: Indexer, extract):
    extract.side_effect = lambda pending, _api: {
        key: Visuals(failed_pages=[1]) if key == "ONE" else _visuals(work)
        for key, work in pending.items()
    }

    status = {r.item_key: r.status for r in indexer.update_visuals()}

    assert status == {"ONE": "failed", "TWO": "indexed"}
    assert _stored(indexer, "ONE", "figure")[0][1]["caption"] == "Figure 9. Old plot"
    assert [r.item_key for r in indexer.update_visuals()] == ["ONE"]


def test_failed_store_restores_the_old_figures_and_deletes_the_new_images(indexer, extract):
    with patch.object(indexer.store, "add_figures", side_effect=RuntimeError("embedding down")):
        [result] = indexer.update_visuals(item_key="ONE")

    assert result.status == "failed"
    assert _stored(indexer, "ONE", "figure")[0][1]["caption"] == "Figure 9. Old plot"
    assert _stored(indexer, "ONE", "table") == []
    assert not (indexer._figures_root / "ONE").exists()


def test_paper_with_a_changed_pdf_is_skipped(indexer: Indexer, extract):
    [item] = indexer.zotero.get_all_items_with_pdfs(item_keys=["ONE"])
    item.pdf_path.write_bytes(b"another file")

    assert [r.status for r in indexer.update_visuals(item_key="ONE")] == ["skipped"]
    extract.assert_not_called()


def test_update_needs_a_vision_api(indexer: Indexer):
    indexer._vision_api = None

    with pytest.raises(ValueError, match="Anthropic"):
        indexer.update_visuals()


def test_command_updates_instead_of_indexing(indexer: Indexer, extract, mock_config, capsys):
    with (
        patch.object(cli.Config, "load", return_value=mock_config),
        patch.object(type(mock_config), "validate", return_value=[]),
        patch.object(cli, "Indexer", return_value=indexer),
        patch.object(indexer, "index_all") as index_all,
    ):
        assert cli.main(["--update-visuals"]) == 0

    index_all.assert_not_called()
    assert "Papers updated: 2" in capsys.readouterr().out


def test_table_context_is_the_text_that_refers_to_the_table(indexer: Indexer, extract):
    from deep_zotero.server import _get_table_reference_context

    indexer.update_visuals()
    found = _get_table_reference_context(indexer.store, "ONE", table_page=1, table_index=0, window=0)

    assert found["reference_found_in_chunk"] == 1
    assert TEXT[1] in found["merged_text"]
