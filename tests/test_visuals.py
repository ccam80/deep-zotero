"""Tests for turning vision answers into the figures and tables of a document."""
from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from deep_zotero.feature_extraction.page_vision import PageItem
from deep_zotero.feature_extraction.vision_extract import AgentResponse
from deep_zotero.models import PendingVisionWork
from deep_zotero.visuals import extract_visuals

BOX = (100.0, 200.0, 300.0, 400.0)
CAPTION_BOX = (100.0, 170.0, 300.0, 190.0)


def _response(caption: str = "", **changes) -> AgentResponse:
    fields = dict(
        headers=["A", "B"], rows=[["1", "2"]], footnotes="", table_label=None, caption=caption,
        is_incomplete=False, incomplete_reason="", raw_shape=(1, 2), parse_success=True,
        raw_response="{}", recrop_needed=False, recrop_bbox_pct=None,
    )
    return AgentResponse(**{**fields, **changes})


UNREADABLE = _response(headers=[], rows=[], parse_success=False)
INCOMPLETE = _response(is_incomplete=True, rows=[["1", ""]])
RECROP = _response(is_incomplete=True, recrop_needed=True, recrop_bbox_pct=[10, 10, 90, 90])
NOT_A_TABLE = _response(headers=[], rows=[], is_table=False)


class FakeAPI:
    """Stand-in for VisionAPI that answers from lists and keeps the table requests."""

    def __init__(self, pages: list, tables: list[list[AgentResponse]] = ()):
        self.pages = pages
        self.tables = list(tables)
        self.sent = []

    def locate_items_batch(self, specs):
        assert len(specs) == len(self.pages)
        return self.pages

    def extract_tables_batch(self, specs):
        self.sent.append(specs)
        return self.tables.pop(0)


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


def _table(caption: str = "Table 1. Results", number: str = "1", **fields) -> PageItem:
    return PageItem("table", BOX, caption, CAPTION_BOX if caption else None, number, **fields)


def _extract(pdf: Path, api: FakeAPI, images_dir: Path | None = None):
    return extract_visuals({"doc": PendingVisionWork(pdf, images_dir)}, api)["doc"]


class TestFigures:
    def test_captioned_figures_are_saved_and_the_others_left_out(self, pdf: Path, tmp_path: Path):
        figure = PageItem("figure", BOX, "Fig. 1. Plot", None)
        photo = PageItem("figure", BOX, "", None)

        found = _extract(pdf, FakeAPI([[photo, figure], [figure, figure]]), tmp_path / "images")

        assert [(f.page_num, f.figure_index) for f in found.figures] == [(1, 0), (2, 1), (2, 2)]
        assert len({f.image_path for f in found.figures}) == 3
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
    def test_crop_has_the_table_its_caption_and_its_text(self, pdf: Path):
        api = FakeAPI([[_table()], []], [[_response("Table 1. Results")]])

        [table] = _extract(pdf, api).tables

        [[spec]] = api.sent
        assert pymupdf.Rect(spec.bbox).contains(pymupdf.Rect(BOX) | pymupdf.Rect(CAPTION_BOX))
        assert "Mean 12.5" in spec.raw_text
        assert table.bbox == spec.bbox
        assert (table.headers, table.rows) == (["A", "B"], [["1", "2"]])

    @pytest.mark.parametrize("located, transcribed, expected", [
        ("Table 1. Results", "Results", "Table 1. Results"),
        ("", "Specifications", "Specifications"),
    ])
    def test_caption_from_the_page_comes_first(self, pdf: Path, located, transcribed, expected):
        api = FakeAPI([[_table(located)], []], [[_response(transcribed)]])

        assert _extract(pdf, api).tables[0].caption == expected

    def test_crop_without_a_table_is_dropped_without_a_retry(self, pdf: Path):
        api = FakeAPI([[_table()], []], [[NOT_A_TABLE]])

        assert _extract(pdf, api).tables == []
        assert len(api.sent) == 1

    def test_recrop_replaces_the_first_answer(self, pdf: Path):
        whole = _response(rows=[["1", "2"], ["3", "4"]])
        api = FakeAPI([[_table()], []], [[RECROP], [whole]])

        assert len(_extract(pdf, api).tables[0].rows) == 2
        first, second = (pymupdf.Rect(specs[0].bbox) for specs in api.sent)
        assert first.contains(second) and first != second

    @pytest.mark.parametrize("answers", [[UNREADABLE], [INCOMPLETE], [RECROP, UNREADABLE]])
    def test_failed_table_is_read_from_the_full_page(self, pdf: Path, answers):
        whole = _response(rows=[["1", "2"], ["3", "4"]])
        api = FakeAPI([[_table()], []], [[a] for a in [*answers, whole]])

        assert len(_extract(pdf, api).tables[0].rows) == 2
        assert api.sent[-1][0].bbox == (0, 0, 600, 800)

    def test_first_answer_is_kept_if_the_retries_fail(self, pdf: Path):
        api = FakeAPI([[_table()], []], [[INCOMPLETE], [UNREADABLE]])

        assert _extract(pdf, api).tables[0].rows == [["1", ""]]

    def test_unreadable_table_is_left_out(self, pdf: Path):
        api = FakeAPI([[_table()], []], [[UNREADABLE], [UNREADABLE]])
        found = _extract(pdf, api)

        assert found.tables == []
        assert found.tables_unread == 1
        assert len(found.vision_details) == 1

    def test_table_without_a_caption_is_never_read_from_the_full_page(self, pdf: Path):
        api = FakeAPI([[_table("")], []], [[UNREADABLE], [_response()]])

        assert len(_extract(pdf, api).tables) == 1
        first, second = api.sent
        assert first[0].bbox == second[0].bbox

    def test_full_page_answer_that_repeats_a_table_is_dropped(self, pdf: Path):
        other = PageItem("table", (100, 500, 300, 600), "Table 2. More", None)
        same = _response("Table 1. Results")
        api = FakeAPI([[_table(), other], []], [[same, UNREADABLE], [same]])

        [table] = _extract(pdf, api).tables
        assert table.caption == "Table 1. Results"

    def test_continued_table_takes_the_caption_and_number_of_its_first_part(self, tmp_path: Path):
        path = tmp_path / "long.pdf"
        with pymupdf.open() as doc:
            for _ in range(3):
                doc.new_page()
            doc.save(str(path))
        parts = [_table(), _table("", "", continues_previous=True), _table("", "", continues_previous=True)]
        api = FakeAPI([[part] for part in parts], [[_response()] * 3])

        tables = _extract(path, api).tables

        assert [t.number for t in tables] == ["1"] * 3
        assert [t.caption for t in tables] == ["Table 1. Results"] + ["Table 1. Results (continued)"] * 2

    def test_continued_table_follows_the_last_table_of_the_previous_page(self, pdf: Path):
        continued = _table("Table 2 (cont.)", "2", continues_previous=True)
        api = FakeAPI([[_table(), _table("Table 2. More", "2")], [continued, _table("Table 3. New", "3")]],
                      [[_response(rows=[[str(i)]]) for i in range(4)]])

        assert [t.caption for t in _extract(pdf, api).tables][2:] == ["Table 2. More (continued)", "Table 3. New"]

    def test_continued_table_without_a_first_part_keeps_its_caption(self, pdf: Path):
        api = FakeAPI([[], [_table("Table 2 (cont.)", "2", continues_previous=True)]], [[_response()]])

        assert _extract(pdf, api).tables[0].caption == "Table 2 (cont.)"

    def test_answers_go_to_the_right_document(self, pdf: Path):
        api = FakeAPI(
            [[_table("Table 1. A")], [], [], [_table("Table 1. B")]], [[_response(), _response()]],
        )
        found = extract_visuals({k: PendingVisionWork(pdf) for k in ("a", "b")}, api)

        assert [(t.page_num, t.caption) for t in found["a"].tables] == [(1, "Table 1. A")]
        assert [(t.page_num, t.caption) for t in found["b"].tables] == [(2, "Table 1. B")]
