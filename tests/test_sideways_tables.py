"""Tests for scanned pages whose tables are printed sideways."""
from pathlib import Path

import pymupdf
import pytest

from deep_zotero.feature_extraction.vision_extract import (
    compute_recrop_bbox,
    render_table_region,
    to_page_rect,
)
from deep_zotero.pdf_processor import extract_document

_HEADER = "COMPARING NUMERICAL METHODS"
_ROWS = [["METHOD", "CALLS", "STEPS", "ERROR"]] + [
    [name, str(1100 + 37 * i), str(210 + 13 * i), f"{i}.25"]
    for i, name in enumerate(["KUTTA", "BUTCHER", "SHANKS", "KROGH", "GEAR", "STOER"] * 2)
]


def _create_scan(output_path: Path, rotation: int) -> Path:
    """Create a one-page scan of a table that you turn clockwise by `rotation` to read."""
    with pymupdf.open() as table_doc, pymupdf.open() as scan, pymupdf.open() as doc:
        size = (520, 330) if rotation else (360, 520)
        table = table_doc.new_page(width=size[0], height=size[1])
        for i, row in enumerate(_ROWS):
            for j, cell in enumerate(row):
                table.insert_text((10 + j * size[0] / 4, 20 + i * 24), cell, fontsize=12)

        page = scan.new_page(width=486, height=720)
        page.insert_text((140, 60), _HEADER, fontsize=10)
        # Pass the reading rotation because show_pdf_page turns a page anticlockwise.
        page.show_pdf_page(pymupdf.Rect(70, 90, 420, 640), table_doc, 0, rotate=rotation)

        copy = doc.new_page(width=486, height=720)
        copy.insert_image(copy.rect, pixmap=page.get_pixmap(dpi=200))
        copy.insert_text((8, 630), "Downloaded by a reader", fontsize=10, rotate=90)
        doc.save(str(output_path))
    return output_path


@pytest.mark.parametrize("rotation", [90, 270])
def test_sideways_table_is_read_and_queued_for_vision(tmp_path, rotation):
    """Check the text and the vision crop of a table printed in either direction."""
    path = _create_scan(tmp_path / "sideways.pdf", rotation)
    ex = extract_document(path, vision_api=object())

    text = ex.pages[0].markdown
    assert text.index(_HEADER) < text.index("BUTCHER") < text.index("SHANKS")
    assert "1137" in text

    [spec] = ex.pending_vision.specs
    assert spec.rotation == rotation
    assert "BUTCHER" in spec.raw_text
    assert spec.from_ocr
    with pymupdf.open(str(path)) as doc:
        header = pymupdf.Point(200, 57)
        assert header not in pymupdf.Rect(spec.bbox)
        [(png, _)] = render_table_region(doc[0], spec.bbox, rotation=spec.rotation)
    image = pymupdf.Pixmap(png)
    assert image.width > image.height


def test_upright_scan_is_not_turned(tmp_path):
    """Check that an upright table on a scan gets no sideways crop."""
    ex = extract_document(_create_scan(tmp_path / "upright.pdf", 0), vision_api=object())

    assert "BUTCHER" in ex.pages[0].markdown
    crops = ex.pending_vision.crop_infos if ex.pending_vision else []
    assert not any(crop.rotation for crop in crops)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_turned_crop_shows_the_page_area_it_maps_to(rotation):
    """Check that you can convert a box in a turned crop to its place on the page."""
    region = (100.0, 200.0, 300.0, 500.0)
    mark = pymupdf.Rect(120, 230, 150, 290)
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.draw_rect(mark, color=None, fill=(0, 0, 0))
        [(png, _)] = render_table_region(
            page, region, dpi_floor=72, dpi_cap=72, strip_dpi_threshold=0, rotation=rotation,
        )
    image = pymupdf.Pixmap(png)
    dark = [
        (x, y) for x in range(image.width) for y in range(image.height)
        if image.pixel(x, y)[0] < 128
    ]
    xs, ys = zip(*dark)
    box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)

    assert to_page_rect(box, region, rotation) == pytest.approx(tuple(mark), abs=1.5)
    percent = [100 * v / size for v, size in zip(box, (image.width, image.height) * 2)]
    assert compute_recrop_bbox(region, percent, rotation) == pytest.approx(tuple(mark), abs=1.5)
