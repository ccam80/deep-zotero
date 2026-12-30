"""Tests for removing page text that repeats a table extracted by vision."""
import pytest

from deep_zotero.models import (
    DocumentExtraction,
    ExtractedTable,
    PageExtraction,
    SectionSpan,
)
from deep_zotero.pdf_processor import _CropInfo, _drop_table_text, _text_boxes_in_crop

_CROP = (0.0, 100.0, 400.0, 700.0)
_CAPTION = "Table 3. Shanks formula"
_ROWS = [["1/6", "33/972", "125/972"], ["1/2", "21/36", "76/36"], ["2/3", "30/243", "32/243"]]


def _extraction(blocks):
    """Return an extraction whose first page holds (class, top, text) blocks, and its crop."""
    text, boxes = "", []
    for box_class, top, block in blocks:
        start = len(text)
        text += block + "\n\n"
        boxes.append({"class": box_class, "bbox": (10, top, 390, top + 20), "pos": (start, len(text))})
    crop = _CropInfo(
        page_num=1, caption_text="Table 3", crop_bbox=_CROP,
        text_boxes=_text_boxes_in_crop({"text": text, "page_boxes": boxes}, _CROP),
    )
    pages = [
        PageExtraction(page_num=1, markdown=text, char_start=0),
        PageExtraction(page_num=2, markdown="Results follow.", char_start=len(text) + 1),
    ]
    full = "\n".join(p.markdown for p in pages)
    sections = [
        SectionSpan("methods", 0, len(text) + 1, "", 1.0),
        SectionSpan("results", len(text) + 1, len(full), "", 1.0),
    ]
    ext = DocumentExtraction(
        pages=pages, full_markdown=full, sections=sections, tables=[], figures=[],
        stats={}, quality_grade="",
    )
    return ext, crop


def _table(rows):
    return ExtractedTable(
        page_num=1, table_index=0, bbox=_CROP, headers=["", "", ""], rows=rows, caption=_CAPTION,
    )


@pytest.mark.parametrize("box_class", ["table", "picture", "text"])
def test_garbled_table_becomes_its_caption(box_class):
    """Check that extraction swaps the table for its caption and updates the offsets."""
    garbled = "|1/6|972<br>33|125 972|\n|1/2|21 ._|76<br>36|\n|2/3|30<br>243|32|"
    ext, crop = _extraction([
        ("text", 50, "Prose above the table."),
        ("text", 110, "TABLE 3"),
        (box_class, 150, garbled),
        ("text", 300, "Prose below the table about 2 methods."),
    ])
    _drop_table_text(ext, [crop], [_table(_ROWS)])

    page = ext.pages[0].markdown
    assert "<br>" not in page and "TABLE 3" not in page
    assert page.split("\n\n")[:3] == [
        "Prose above the table.", _CAPTION, "Prose below the table about 2 methods.",
    ]
    assert ext.full_markdown[ext.pages[1].char_start:] == "Results follow."
    results = ext.sections[1]
    assert ext.full_markdown[results.char_start:results.char_end] == "Results follow."


def test_text_missing_from_the_vision_table_is_kept():
    """Check that extraction keeps the page text of a table read only in part by vision."""
    rows = "\n".join("|" + "|".join(r) + "|" for r in _ROWS)
    ext, crop = _extraction([("text", 110, "TABLE 3"), ("table", 150, rows)])
    before = ext.full_markdown
    _drop_table_text(ext, [crop], [_table(_ROWS[:1])])

    assert ext.full_markdown == before
