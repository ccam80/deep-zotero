"""Tests for the crops sent to the vision model and for the crops it rejects."""
import pymupdf
import pytest

from deep_zotero.feature_extraction.vision_extract import AgentResponse
from deep_zotero.models import DocumentExtraction, PageExtraction
from deep_zotero.pdf_processor import (
    PendingVisionWork,
    _CropInfo,
    _vision_spec,
    extract_document,
    resolve_pending_vision,
)

_ROWS = [["Method", "Calls", "Steps", "Error"]] + [
    [name, str(1100 + 37 * i), str(210 + 13 * i), f"{i}.25"]
    for i, name in enumerate(["Kutta", "Butcher", "Shanks", "Krogh", "Gear", "Stoer"])
]


def _draw_table(page, top, caption):
    """Draw a ruled table, with its caption above it."""
    page.insert_text((72, top - 10), caption, fontsize=11)
    for i, row in enumerate(_ROWS):
        for j, cell in enumerate(row):
            box = pymupdf.Rect(72 + j * 110, top + i * 22, 182 + j * 110, top + 22 + i * 22)
            page.draw_rect(box)
            page.insert_text((box.x0 + 6, box.y1 - 7), cell, fontsize=11)


def _save(doc, path):
    doc.save(str(path))
    doc.close()
    return path


def test_caption_on_a_scan_is_read_from_the_ocr_text(tmp_path):
    """Check that you get a crop with OCR text for a captioned table on an image page."""
    scan, doc = pymupdf.open(), pymupdf.open()
    page = scan.new_page()
    page.insert_textbox((72, 60, 520, 180), "We compare the numerical methods here. " * 9)
    # Draw no rules because Tesseract cannot read text in small ruled cells.
    page.insert_text((72, 230), "Table 1. Cost of the methods", fontsize=11)
    for i, row in enumerate(_ROWS):
        for j, cell in enumerate(row):
            page.insert_text((72 + j * 110, 260 + i * 22), cell, fontsize=11)
    doc.new_page().insert_image(page.rect, pixmap=page.get_pixmap(dpi=200))

    pending = extract_document(_save(doc, tmp_path / "scan.pdf"), vision_api=object()).pending_vision
    [spec] = [s for s in pending.specs if "Table 1" in s.caption]
    assert spec.from_ocr
    assert "Butcher" in spec.raw_text


@pytest.mark.parametrize("heading", ["Appendix", "References"])
def test_captioned_table_after_the_main_text_is_sent(tmp_path, heading):
    """Check that you get a crop for a captioned table in an appendix or a reference list."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), heading, fontsize=18, fontname="hebo")
    page.insert_textbox((72, 100, 520, 200), "The authors describe more results here. " * 9)
    _draw_table(doc.new_page(), 140, "Table 2. Cost of the methods")

    pending = extract_document(_save(doc, tmp_path / "back.pdf"), vision_api=object()).pending_vision
    assert any(s.page_num == 2 and "Table 2" in s.caption for s in pending.specs)


class _FakeVision:
    """Return the given batches of responses in turn, in place of the vision API."""

    def __init__(self, *batches):
        self.batches = list(batches)
        self.sent = []

    def extract_tables_batch(self, specs):
        self.sent.append(specs)
        return self.batches.pop(0)


def _response(**fields):
    defaults = dict(
        headers=[], rows=[], footnotes="", table_label=None, caption="", is_incomplete=False,
        incomplete_reason="", raw_shape=(0, 0), parse_success=True, raw_response="",
        recrop_needed=False, recrop_bbox_pct=None,
    )
    return AgentResponse(**{**defaults, **fields})


def _resolve(tmp_path, api, **crop):
    """Resolve one crop of a one-page document and return the extraction."""
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "Prose in two columns.")
    path = _save(doc, tmp_path / "one.pdf")
    info = _CropInfo(page_num=1, crop_bbox=(50, 80, 500, 300), **crop)
    with pymupdf.open(str(path)) as opened:
        spec = _vision_spec(opened, path, info, "p1_t0", info.crop_bbox)
    text = "Prose in two columns."
    ext = DocumentExtraction(
        pages=[PageExtraction(page_num=1, markdown=text, char_start=0)], full_markdown=text,
        sections=[], tables=[], figures=[], stats={}, quality_grade="",
        pending_vision=PendingVisionWork(specs=[spec], crop_infos=[info], pdf_path=path),
    )
    resolve_pending_vision({"doc": ext}, api)
    return ext


@pytest.mark.parametrize("crop", [
    {"caption_text": "Table 1 Only", "from_layout": False},
    {"caption_text": "", "from_layout": True},
])
def test_denied_crop_gives_no_table_and_no_retry(tmp_path, crop):
    """Check that you get no table, no retry and the same page text for a rejected crop."""
    api = _FakeVision([_response(is_table=False)])
    ext = _resolve(tmp_path, api, **crop)

    assert len(api.sent) == 1
    assert ext.tables == []
    assert ext.full_markdown == "Prose in two columns."


@pytest.mark.parametrize("from_vision, expected", [
    ("Cost by method", "Table 4: Cost by rnethod"),
    ("Table 4: Cost by method", "Table 4: Cost by method"),
])
def test_table_keeps_its_number(tmp_path, from_vision, expected):
    """Check that you get the caption from the page's text only if the model omits the number."""
    api = _FakeVision([_response(headers=["A"], rows=[["1"]], caption=from_vision)])
    ext = _resolve(tmp_path, api, caption_text="Table 4: Cost by rnethod")
    assert [t.caption for t in ext.tables] == [expected]


def test_failed_layout_crop_is_repeated_without_the_rest_of_the_page(tmp_path):
    """Check that you repeat the same crop when you cannot parse the first response."""
    api = _FakeVision(
        [_response(parse_success=False)], [_response(headers=["A", "B"], rows=[["1", "2"]])],
    )
    ext = _resolve(tmp_path, api, caption_text="Specifications", from_layout=True)

    [[first], [second]] = api.sent
    assert second.bbox == first.bbox
    assert [t.caption for t in ext.tables] == ["Specifications"]
