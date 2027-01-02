"""Tests for turning vision answers into the figures and tables of a document."""
from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from deep_zotero.feature_extraction.page_vision import PageItem
from deep_zotero.models import PendingVisionWork
from deep_zotero.visuals import extract_visuals

BOX = (100.0, 200.0, 300.0, 400.0)
CAPTION_BOX = (100.0, 170.0, 300.0, 190.0)
ROWS = [["Group", "Mean"], ["A", "12.5"]]


class FakeAPI:
    """Stand-in for VisionAPI that answers from a list."""

    def __init__(self, pages: list):
        self.pages = pages

    def read_pages_batch(self, specs):
        assert len(specs) == len(self.pages)
        return self.pages


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=600, height=800)
            page.insert_text((110, 250), "Mean 12.5")
            page.draw_rect(BOX)
        doc.save(str(path))
    return path


def _table(caption: str = "Table 1. Results", number: str = "1", rows=ROWS, **fields) -> PageItem:
    return PageItem(
        "table", BOX, caption, CAPTION_BOX if caption else None, number, rows=rows, **fields,
    )


def _extract(pdf: Path, api: FakeAPI, images_dir: Path | None = None):
    return extract_visuals({"doc": PendingVisionWork(pdf, images_dir)}, api)["doc"]


class TestFigures:
    def test_figures_are_saved_with_or_without_a_caption(self, pdf: Path, tmp_path: Path):
        figure = PageItem("figure", BOX, "Fig. 1. Plot", None)
        photo = PageItem("figure", BOX, "", None)

        found = _extract(pdf, FakeAPI([[photo, figure], [figure, figure]]), tmp_path / "images")

        assert [(f.page_num, f.figure_index) for f in found.figures] == [(1, 0), (1, 1), (2, 2), (2, 3)]
        assert all(f.caption for f in found.figures)
        assert len({f.image_path for f in found.figures}) == 4
        assert all(f.image_path.stat().st_size for f in found.figures)

    def test_figure_box_has_a_margin_within_the_page(self, pdf: Path):
        edge = PageItem("figure", (0, 0, 600, 300), "Fig. 1. Plot", None)

        [figure] = _extract(pdf, FakeAPI([[edge], []])).figures

        x0, y0, x1, y1 = figure.bbox
        assert (x0, y0, x1) == (0, 0, 600)
        assert y1 > 300

    def test_figures_of_a_rotated_page_match_what_you_see(self, tmp_path: Path):
        path = tmp_path / "rotated.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.draw_rect((0, 700, 100, 800), fill=(1, 0, 0), width=0)
            page.set_rotation(90)
            doc.save(str(path))
        # Look for the corner at the top left because we turned the page clockwise.
        corner = PageItem("figure", (10, 10, 90, 90), "Fig. 1. Corner", None)

        [figure] = _extract(path, FakeAPI([[corner]]), tmp_path / "images").figures

        image = pymupdf.Pixmap(str(figure.image_path))
        assert image.pixel(image.width // 2, image.height // 2) == (255, 0, 0)

    def test_page_without_an_answer_is_reported(self, pdf: Path):
        found = _extract(pdf, FakeAPI([None, []]))

        assert found.failed_pages == [1]


class TestTables:
    def test_table_has_its_cells_as_given_and_a_box_with_its_caption(self, pdf: Path):
        rows = [["Group", "Mean", "SD"], ["Totals", "", ""], ["A", "12.5", "0.3"]]

        [table] = _extract(pdf, FakeAPI([[_table(rows=rows, notes="SD: deviation")], []])).tables

        assert (table.headers, table.rows) == ([], rows)
        assert table.footnotes == "SD: deviation"
        assert (table.caption, table.number) == ("Table 1. Results", "1")
        assert pymupdf.Rect(table.bbox).contains(pymupdf.Rect(BOX) | pymupdf.Rect(CAPTION_BOX))

    def test_short_rows_are_filled_to_the_width_of_the_table(self, pdf: Path):
        [table] = _extract(pdf, FakeAPI([[_table(rows=[["A", "B", "C"], ["1"]])], []])).tables

        assert table.rows == [["A", "B", "C"], ["1", "", ""]]

    def test_table_without_a_caption_is_kept(self, pdf: Path):
        [table] = _extract(pdf, FakeAPI([[_table("", "")], []])).tables

        assert table.caption
        assert table.rows == ROWS

    @pytest.mark.parametrize("rows", [[], [["", ""], [""]]])
    def test_table_without_cells_is_left_out_and_counted(self, pdf: Path, rows):
        found = _extract(pdf, FakeAPI([[_table(rows=rows), _table("Table 2. More", "2")], []]))

        assert [t.number for t in found.tables] == ["2"]
        assert found.tables_unread == 1

    def test_tables_are_numbered_within_their_page(self, pdf: Path):
        pages = [[_table(), _table("Table 2. More", "2")], [_table("Table 3. New", "3")]]

        tables = _extract(pdf, FakeAPI(pages)).tables

        assert [(t.page_num, t.table_index) for t in tables] == [(1, 0), (1, 1), (2, 0)]

    def test_continued_table_takes_the_caption_of_the_earlier_table_with_its_number(self, pdf: Path):
        other = _table("Table 2. More", "2")
        part = _table("Table 1 (continued)", "1", continued=True)

        tables = _extract(pdf, FakeAPI([[_table(), other], [part]])).tables

        assert [t.caption for t in tables] == ["Table 1. Results", "Table 2. More", "Table 1. Results"]
        assert [t.continues_previous for t in tables] == [False, False, True]

    def test_continued_table_without_a_caption_takes_the_caption_of_the_last_table_before_it(
        self, tmp_path: Path,
    ):
        path = tmp_path / "long.pdf"
        with pymupdf.open() as doc:
            for _ in range(3):
                doc.new_page()
            doc.save(str(path))
        part = _table("", "", continued=True)
        pages = [[_table("Table 1. A", "1"), _table("Table 2. B", "2")], [part], [part]]

        tables = _extract(path, FakeAPI(pages)).tables

        assert [t.caption for t in tables] == ["Table 1. A", "Table 2. B", "Table 2. B", "Table 2. B"]

    def test_parts_of_a_table_without_any_caption_share_one_caption(self, pdf: Path):
        first, second = _extract(pdf, FakeAPI([[_table("", "")], [_table("", "", continued=True)]])).tables

        assert first.caption == second.caption

    def test_continued_table_without_a_table_on_the_previous_page_keeps_its_caption(self, tmp_path: Path):
        path = tmp_path / "gap.pdf"
        with pymupdf.open() as doc:
            for _ in range(3):
                doc.new_page()
            doc.save(str(path))
        pages = [[_table()], [], [_table("", "", continued=True)]]

        first, second = _extract(path, FakeAPI(pages)).tables

        assert second.caption != first.caption

    @pytest.mark.parametrize("part", [
        _table("Table 3 (continued)", "3", continued=True),
    ])
    def test_continued_table_without_an_earlier_table_keeps_its_caption(self, pdf: Path, part):
        first, second = _extract(pdf, FakeAPI([[_table()], [part]])).tables

        assert second.caption != first.caption
        assert second.continues_previous

    def test_answers_go_to_the_right_document(self, pdf: Path):
        api = FakeAPI([[_table("Table 1. A")], [], [], [_table("Table 1. B")]])
        found = extract_visuals({k: PendingVisionWork(pdf) for k in ("a", "b")}, api)

        assert [(t.page_num, t.caption) for t in found["a"].tables] == [(1, "Table 1. A")]
        assert [(t.page_num, t.caption) for t in found["b"].tables] == [(2, "Table 1. B")]
