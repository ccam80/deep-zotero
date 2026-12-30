"""Tests for choosing the parts of a page to send for table extraction."""
import pymupdf
import pytest

from deep_zotero.feature_extraction.captions import DetectedCaption, find_all_captions
from deep_zotero.feature_extraction.table_crops import plan_table_crops

_PAGE = pymupdf.Rect(0, 0, 600, 800)
_LEFT, _RIGHT, _WIDE = (50, 290), (310, 550), (50, 550)
_GRID = "|a|b|\n|---|---|\n|1|2|\n"


def _caption(text, top, columns=_WIDE):
    """Return a caption 10 points high."""
    kind = "table" if text.lower().startswith("table") else "figure"
    bbox = (columns[0], top, columns[1], top + 10)
    return DetectedCaption(text, bbox, top + 5, kind, text.split()[-1])


def _chunk(*boxes):
    """Return a page chunk from (class, top, bottom, columns, text) boxes."""
    text, page_boxes = "", []
    for box_class, top, bottom, columns, body in boxes:
        start = len(text)
        text += body + "\n"
        page_boxes.append({
            "class": box_class, "bbox": (columns[0], top, columns[1], bottom),
            "pos": (start, len(text)),
        })
    return {"text": text, "page_boxes": page_boxes}


def _table(top, bottom, columns=_WIDE):
    return "table", top, bottom, columns, _GRID


def _plan(captions, *boxes):
    """Return the planned crops by their captions."""
    crops = plan_table_crops(_PAGE, sorted(captions, key=lambda c: c.y_center), _chunk(*boxes))
    assert len({c.caption for c in crops}) == len(crops)
    return {c.caption: c for c in crops}


@pytest.mark.parametrize("following", ["Table 2", "Figure 1"])
def test_crop_ends_at_the_next_caption(following):
    """Check that you get the full page width, down to the next caption of any type."""
    crops = _plan([_caption("Table 1", 200), _caption(following, 500)])
    assert crops["Table 1"].bbox == (0, 200, 600, 500)


def test_figure_captions_get_no_crop():
    """Check that a figure caption alone gives no crop."""
    assert not _plan([_caption("Figure 1", 200)])


@pytest.mark.parametrize("with_boxes", [True, False])
def test_level_captions_get_one_column_each(with_boxes):
    """Check that captions side by side each get a crop of their own column."""
    captions = [_caption("Table 1", 100, _LEFT), _caption("Table 2", 100, _RIGHT)]
    boxes = [_table(120, 300, _LEFT), _table(120, 300, _RIGHT)] if with_boxes else []
    crops = _plan(captions, *boxes)

    assert set(crops) == {"Table 1", "Table 2"}
    assert crops["Table 1"].bbox[2] == crops["Table 2"].bbox[0] == 300
    assert all(c.bbox[3] == _PAGE.y1 for c in crops.values())


def test_caption_in_the_other_column_does_not_end_a_crop():
    """Check that you keep the rows below the top of the other column's caption."""
    captions = [_caption("Table 1", 100, _LEFT), _caption("Table 2", 150, _RIGHT)]
    crops = _plan(captions, _table(120, 400, _LEFT), _table(170, 400, _RIGHT))
    assert crops["Table 1"].bbox == (0, 100, 300, 800)


def test_wide_table_with_a_short_caption_ends_at_the_next_caption():
    """Check that a wide table keeps its width above a caption in the other column."""
    captions = [_caption("Table 1", 100, (50, 90)), _caption("Figure 1", 500, _RIGHT)]
    crops = _plan(captions, _table(120, 400, _WIDE))
    assert crops["Table 1"].bbox == (0, 100, 600, 500)


def test_captions_below_their_tables():
    """Check that you match each table to its own caption when the captions are below."""
    captions = [_caption("Table 1", 210), _caption("Table 2", 410)]
    crops = _plan(captions, _table(100, 200), _table(230, 400))

    assert crops["Table 1"].bbox == (50, 100, 550, 220)
    assert crops["Table 2"].bbox == (50, 230, 550, 420)


def test_caption_below_a_table_is_cropped_in_full():
    """Check that you include the lines of a caption that are only in its layout box."""
    [crop] = _plan(
        [_caption("Table 1", 210)], _table(100, 200), ("caption", 208, 230, _WIDE, "Table 1"),
    ).values()
    assert crop.bbox == (50, 100, 550, 230)


def test_table_continued_from_the_last_page_leaves_the_next_caption_alone():
    """Check that a table at the top of a page does not take the caption of the table below."""
    crops = _plan([_caption("Table 2", 210)], _table(100, 200), _table(230, 400))

    assert crops["Table 2"].bbox[1] == 210
    assert crops[""].from_layout


def test_ocr_caption_without_a_table_box_keeps_the_area_above_it():
    """Check that you can read a table on either side of its caption on a scan."""
    captions = [_caption("Figure 1", 100), _caption("Table 1", 400), _caption("Figure 2", 600)]
    [crop] = plan_table_crops(_PAGE, captions, _chunk(), from_ocr=True)
    assert crop.bbox == (0, 110, 600, 600)


def test_uncaptioned_table_is_cropped_with_its_title_and_notes():
    """Check that you include short text next to a table, but not a long paragraph."""
    [crop] = _plan(
        [],
        ("text", 20, 80, _WIDE, "Prose."),
        ("section-header", 90, 100, _WIDE, "## **System specifications**"),
        _table(110, 300),
        ("text", 310, 700, _WIDE, "More prose."),
    ).values()

    assert crop.from_layout
    assert crop.caption == "System specifications"
    assert crop.bbox == (50, 90, 550, 300)


def test_table_beside_a_captioned_table_gets_its_own_crop():
    """Check that you keep an uncaptioned table in the other column."""
    crops = _plan(
        [_caption("Table 1", 100, _LEFT)], _table(120, 300, _LEFT), _table(120, 300, _RIGHT),
    )
    assert set(crops) == {"Table 1", ""}


def test_grid_with_one_cell_is_not_a_table():
    """Check that you skip a table box with a single cell."""
    assert not _plan([], ("table", 100, 110, _WIDE, "|word|\n|---|\n"))


@pytest.mark.parametrize("text, number", [
    ("TABLE 1 | Categorization accuracy", "1"),
    ("Table A1. Resting blood flow", "A1"),
    ("TABLE S15B | Respiration parameters", "S15B"),
    ("Table 13.1. Routh tableau", "13.1"),
    ("Table 3 Number of voxels", "3"),
    ("Table 3 continued", "3"),
    ("Table3. Results", "3"),
    ("Supplemental Table 2 Values", "2"),
])
def test_caption_styles_are_accepted(text, number):
    """Check that you recognise each style of caption in plain text."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 100), text)
        [caption] = find_all_captions(page)
    assert (caption.caption_type, caption.number) == ("table", number)


def test_sentence_about_a_table_is_a_caption_only_in_a_caption_box():
    """Check that you reject a sentence unless the layout step calls it a caption."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 100), "Table 3 shows the voxels")
        assert not find_all_captions(page)
        assert find_all_captions(page, caption_boxes=[(60, 80, 400, 110)])


def test_caption_deep_in_a_block_gets_its_own_box():
    """Check that you locate a caption in a caption box after several lines of prose."""
    lines = [f"Line {i} of the paragraph." for i in range(8)] + ["Table 4. Results"]
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 100), lines)
        [block] = page.get_text("blocks")
        assert not find_all_captions(page)
        assert find_all_captions(page, from_ocr=True)
        [caption] = find_all_captions(page, caption_boxes=[(0, block[3] - 12, 600, block[3])])
    assert caption.text == "Table 4. Results"
    assert caption.bbox[1] > block[1]
