"""Test that you get each paper's own figure images, and that you can repair shared ones."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from deep_zotero import cli
from deep_zotero.feature_extraction.methods.figure_detection import render_figure
from deep_zotero.figure_images import match_figures, own_image_path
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
    ix.config = mock_config
    ix.zotero = MagicMock()
    ix.zotero.get_all_items_with_pdfs.side_effect = lambda item_keys=None, title_pattern=None: [
        i for i in items if not item_keys or i.item_key in item_keys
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
    (meta,) = ix.store.get_figures()[key].values()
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


class TestMatchFigures:
    @staticmethod
    def _stored(*captions: str) -> list[dict]:
        return [
            {"caption": c, "image_path": rf"C:\figures\fig_p001_{i:02d}.png"}
            for i, c in enumerate(captions)
        ]

    def test_identical_captions_match_by_position(self):
        detected = [_figure("Fig. 1. Same", 0), _figure("Fig. 1. Same", 1)]

        matches = match_figures(self._stored("Fig. 1. Same", "Fig. 1. Same"), detected)

        assert matches == {0: detected[0], 1: detected[1]}

    def test_changed_caption_text_matches_by_number_and_position(self):
        fig = _figure("Fig. 2. Text and more")

        assert match_figures(self._stored("Fig. 2. Text"), [fig]) == {0: fig}

    def test_unique_caption_matches_in_a_new_position(self):
        detected = [_figure(None, 0), _figure("Fig. 2.  Text", 1)]

        assert match_figures(self._stored("Fig. 2. Text"), detected) == {0: detected[1]}

    def test_uncertain_figures_are_left_out(self):
        # Reject a figure if we find its number only in a new position.
        detected = [_figure("Fig. 4. Other", 0), _figure("Fig. 5. Longer text", 1)]
        assert match_figures(self._stored("Fig. 5. Text"), detected) == {}

        # Reject a caption that we stored twice because we cannot tell which figure we found.
        assert match_figures(self._stored("Same", "Same"), [_figure("Same", 7)]) == {}


class TestRepair:
    @pytest.fixture
    def damaged(self, indexer: Indexer) -> Indexer:
        """Return an indexer with the same stored image path for both papers."""
        indexer.index_all()
        shared = indexer._figures_root / "fig_p001_00.png"
        shared.write_bytes(Path(_stored_path(indexer, "BLUE")).read_bytes())
        for figures in indexer.store.get_figures().values():
            indexer.store.update_image_paths({chunk_id: str(shared) for chunk_id in figures})
        indexer.embedder.embed.reset_mock()
        return indexer

    @pytest.fixture
    def detect(self):
        with patch(
            "deep_zotero.indexer.detect_document_figures",
            side_effect=lambda *_a, **_k: [_figure("Figure 1. A square.")],
        ) as mock:
            yield mock

    def test_each_paper_gets_its_own_image_without_new_embeddings(self, damaged, detect):
        before = damaged.store.get_figures()

        results = damaged.repair_figures()

        assert {r.status for r in results} == {"repaired"}
        assert all(_shows_own_figure(damaged, key) for key in COLORS)
        damaged.embedder.embed.assert_not_called()
        for key, figures in damaged.store.get_figures().items():
            for chunk_id, meta in figures.items():
                old = before[key][chunk_id]
                assert {**meta, "image_path": ""} == {**old, "image_path": ""}

    def test_repair_continues_with_the_remaining_papers(self, damaged, detect):
        first = damaged.repair_figures(limit=1)
        second = damaged.repair_figures()

        assert {r.item_key for r in first + second} == set(COLORS)
        assert len(first) == len(second) == 1
        assert damaged.repair_figures() == []

    def test_only_selected_papers_are_repaired(self, damaged, detect):
        assert [r.item_key for r in damaged.repair_figures(item_key="RED")] == ["RED"]

    def test_unmatched_figure_loses_its_image(self, damaged, detect):
        detect.side_effect = lambda *_a, **_k: []

        results = damaged.repair_figures(item_key="RED")

        assert results[0].unmatched == ["Figure 1. A square."]
        assert _stored_path(damaged, "RED") == ""

    def test_changed_pdf_is_not_used(self, damaged, detect):
        damaged.zotero.get_item("RED").pdf_path.write_bytes(b"another file")

        status = {r.item_key: r.status for r in damaged.repair_figures()}

        assert status == {"RED": "no_pdf", "BLUE": "repaired"}

    def test_failure_leaves_the_record_for_the_next_run(self, damaged, detect):
        before = _stored_path(damaged, "RED")
        with patch.object(damaged.store, "update_image_paths", side_effect=RuntimeError("locked")):
            (result,) = damaged.repair_figures(item_key="RED")

        assert result.status == "failed"
        assert _stored_path(damaged, "RED") == before

    def test_command_repairs_instead_of_indexing(self, damaged, detect, mock_config, capsys):
        with (
            patch.object(cli.Config, "load", return_value=mock_config),
            patch.object(type(mock_config), "validate", return_value=[]),
            patch.object(cli, "Indexer", return_value=damaged),
            patch.object(damaged, "index_all") as index_all,
        ):
            assert cli.main(["--repair-figures"]) == 0

        index_all.assert_not_called()
        assert all(_shows_own_figure(damaged, key) for key in COLORS)
        assert "Papers repaired" in capsys.readouterr().out


def test_detection_alone_finds_the_figures_of_a_full_extraction(extracted_papers, real_papers_dir):
    from deep_zotero.pdf_processor import detect_document_figures

    figures = extracted_papers["noname1.pdf"].figures
    assert figures

    detected = detect_document_figures(
        real_papers_dir / "noname1.pdf", [f.page_num for f in figures]
    )

    found = {(f.page_num, f.caption, f.bbox) for f in detected}
    assert {(f.page_num, f.caption, f.bbox) for f in figures} <= found
