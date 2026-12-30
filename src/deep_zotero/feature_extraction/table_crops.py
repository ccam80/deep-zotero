"""Choose the parts of a page to send for table extraction."""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import pymupdf

from .captions import DetectedCaption

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]

# Layout classes that can hold the title or the notes of a table next to them.
_TEXT_CLASSES = {"caption", "title", "section-header", "text", "list-item", "footnote"}
_TITLE_CLASSES = {"caption", "title", "section-header"}


@dataclass(frozen=True)
class TableCrop:
    """Part of a page that may hold a table.

    Parameters
    ----------
    bbox : tuple of float
        Crop in page coordinates.
    caption : str
        Caption or title of the table, or an empty string if it has none.
    from_layout : bool
        True if only the layout step found the table.
    """

    bbox: Box
    caption: str
    from_layout: bool = False


def plan_table_crops(
    page_rect: pymupdf.Rect,
    captions: list[DetectedCaption],
    chunk: dict,
    from_ocr: bool = False,
) -> list[TableCrop]:
    """Return a crop for each table caption, and for each table box without a caption.

    Parameters
    ----------
    page_rect : pymupdf.Rect
        Area of the page.
    captions : list of DetectedCaption
        Captions on the page.
    chunk : dict
        pymupdf4llm chunk of the page, with its layout boxes.
    from_ocr : bool
        True if the page's text is from OCR. The layout step often finds no table box
        on such a page, so also include the area above a caption without one.

    Returns
    -------
    list of TableCrop
        Crops from the top of the page to the bottom.
    """
    tables = _table_boxes(chunk)
    other = {
        tuple(box["bbox"]): box
        for box in chunk.get("page_boxes", [])
        if box.get("class") not in ("page-header", "page-footer")
    }
    other = {
        bbox: box for bbox, box in other.items()
        if not any(_contains(t, bbox) for t in tables)
        and not any(_contains(c.bbox, bbox) or _contains(bbox, c.bbox) for c in captions)
    }
    above, below = _pair_tables(tables, captions, other)

    crops = []
    for caption in captions:
        if caption.caption_type != "table" or caption in below.values():
            continue
        bbox = _caption_crop(page_rect, caption, captions, above, from_ocr)
        if bbox is None:
            logger.warning("No room for a table below the caption %r", caption.text[:80])
        else:
            crops.append(TableCrop(bbox, caption.text))
    for table in tables:
        if table in below:
            caption = below[table]
            bbox = _union(table, caption.bbox)
            for box in chunk["page_boxes"]:
                # Add the layout box of the caption because PyMuPDF can split off its last lines.
                full = tuple(box["bbox"])
                if (
                    box.get("class") in _TEXT_CLASSES
                    and _contains(full, caption.bbox)
                    and _height(full) <= _height(table)
                ):
                    bbox = _union(bbox, full)
            crops.append(TableCrop(bbox, caption.text))
        elif table not in above:
            crops.append(_uncaptioned_crop(table, tables, other, chunk["text"]))
    return sorted(crops, key=lambda crop: crop.bbox[1])


def _table_boxes(chunk: dict) -> list[Box]:
    """Return the table boxes with more than one cell, from the top of the page down."""
    text = chunk.get("text", "")
    tables = set()
    for box in chunk.get("page_boxes", []):
        if box.get("class") != "table":
            continue
        start, end = box.get("pos") or (0, 0)
        rows = [line for line in text[start:end].splitlines() if line.startswith("|")]
        # Expect two lines, the header and its rule, from a grid of one cell.
        if len(rows) == 2 and rows[0].rstrip().count("|") == 2:
            continue
        tables.add(tuple(box["bbox"]))
    outer = [t for t in tables if not any(t != u and _contains(u, t) for u in tables)]
    return sorted(outer, key=_middle)


def _pair_tables(
    tables: list[Box], captions: list[DetectedCaption], other: Iterable[Box]
) -> tuple[dict[Box, DetectedCaption], dict[Box, DetectedCaption]]:
    """Match table boxes to the table captions above and below them.

    Prefer the caption above a table. Use the caption directly below it only if that
    leaves no later table without a caption.

    Parameters
    ----------
    tables : list of tuple of float
        Table boxes, from the top of the page down.
    captions : list of DetectedCaption
        Captions on the page.
    other : iterable of tuple of float
        Remaining layout boxes, without headers and footers.

    Returns
    -------
    above, below : dict
        Caption of each table that has one above it, and of each that has one below it.
    """
    by_box = {c.bbox: c for c in captions}

    def caption_below(table: Box) -> DetectedCaption | None:
        caption = by_box.get(_nearest(table, [*by_box, *tables, *other], down=True))
        if caption is None or caption.caption_type != "table":
            return None
        following = _nearest(caption.bbox, [*by_box, *tables], down=True)
        if following in tables and caption_below(following) is None:
            return None
        return caption

    above: dict[Box, DetectedCaption] = {}
    below: dict[Box, DetectedCaption] = {}
    for table in tables:
        caption = by_box.get(_nearest(table, by_box, down=False))
        if caption and caption.caption_type == "table" and caption not in below.values():
            above[table] = caption
            continue
        caption = caption_below(table)
        if caption is not None:
            below[table] = caption
    return above, below


def _caption_crop(
    page_rect: pymupdf.Rect,
    caption: DetectedCaption,
    captions: list[DetectedCaption],
    above: dict[Box, DetectedCaption],
    from_ocr: bool,
) -> Box | None:
    """Return the area from a caption down to the next caption in its column.

    Parameters
    ----------
    page_rect : pymupdf.Rect
        Area of the page.
    caption : DetectedCaption
        Caption at the top of the crop.
    captions : list of DetectedCaption
        Captions on the page.
    above : dict
        Caption above each table box, from `_pair_tables`.
    from_ocr : bool
        True to start at the previous caption if no table box matches this caption.

    Returns
    -------
    tuple of float or None
        Crop in page coordinates, or None if there is no space below the caption.
    """
    def extent(cap: DetectedCaption) -> Box:
        # Add the first table because a short caption can belong to a wide table.
        table = next((t for t, c in above.items() if c is cap), None)
        return _union(cap.bbox, table) if table else cap.bbox

    own = extent(caption)
    has_table = own != caption.bbox
    middle = (page_rect.x0 + page_rect.x1) / 2
    others = [c for c in captions if c is not caption]

    def in_other_column(cap: DetectedCaption) -> bool:
        left, right = sorted((own, extent(cap)))
        if left[2] > right[0]:
            return False
        return _is_level(caption.bbox, cap.bbox) or left[2] <= middle <= right[0]

    x0, top, x1, bottom = page_rect.x0, caption.bbox[1], page_rect.x1, page_rect.y1
    for cap in others:
        starts_below = cap.bbox[1] > top and not _is_level(caption.bbox, cap.bbox)
        if starts_below and not in_other_column(cap):
            bottom = min(bottom, cap.bbox[1])
    if from_ocr and not has_table:
        previous = [
            extent(cap)[3] for cap in others
            if cap.bbox[3] <= caption.bbox[1] and not in_other_column(cap)
        ]
        top = max(previous, default=page_rect.y0)
    elif bottom <= caption.bbox[3]:
        return None

    for cap in others:
        box = extent(cap)
        if not in_other_column(cap) or box[1] >= bottom or box[3] <= top:
            continue
        # Keep the full width if you cannot tell how wide the table is.
        if not has_table and not _is_level(caption.bbox, cap.bbox):
            continue
        if box[0] >= own[2]:
            x1 = min(x1, (own[2] + box[0]) / 2)
        else:
            x0 = max(x0, (box[2] + own[0]) / 2)
    return x0, top, x1, bottom


def _uncaptioned_crop(
    table: Box, tables: list[Box], other: dict[Box, dict], text: str
) -> TableCrop:
    """Return a crop of a table box with the text directly above and below it.

    Parameters
    ----------
    table : tuple of float
        Table box.
    tables : list of tuple of float
        Table boxes on the page.
    other : dict
        Remaining layout boxes, without headers and footers, by their coordinates.
    text : str
        Markdown text of the page.

    Returns
    -------
    TableCrop
        Crop with the title above the table, if there is one.
    """
    bbox, title = table, ""
    for down in (False, True):
        neighbour = _nearest(table, [*other, *tables], down=down)
        box = other.get(neighbour, {})
        # Leave out text taller than the table so that the table fills most of the crop.
        if box.get("class") not in _TEXT_CLASSES or _height(neighbour) > _height(table):
            continue
        bbox = _union(bbox, neighbour)
        if not down and box["class"] in _TITLE_CLASSES and box.get("pos"):
            start, end = box["pos"]
            title = " ".join(text[start:end].replace("*", "").lstrip("# ").split())
    return TableCrop(bbox, title, from_layout=True)


def _nearest(box: Box, others: Iterable[Box], *, down: bool) -> Box | None:
    """Return the closest box above or below a box that overlaps it horizontally."""
    side = [
        o for o in others
        if o != box
        and min(o[2], box[2]) > max(o[0], box[0])
        and (_middle(o) > _middle(box)) == down
    ]
    return min(side, key=lambda o: abs(_middle(o) - _middle(box)), default=None)


def _is_level(a: Box, b: Box) -> bool:
    """Return True if two boxes overlap vertically."""
    return min(a[3], b[3]) > max(a[1], b[1])


def _contains(outer: Box, inner: Box) -> bool:
    """Return True if the center of `inner` is in `outer`."""
    x, y = (inner[0] + inner[2]) / 2, _middle(inner)
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def _union(a: Box, b: Box) -> Box:
    """Return the smallest box around two boxes."""
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _height(box: Box) -> float:
    """Return the height of a box."""
    return box[3] - box[1]


def _middle(box: Box) -> float:
    """Return the vertical center of a box."""
    return (box[1] + box[3]) / 2
