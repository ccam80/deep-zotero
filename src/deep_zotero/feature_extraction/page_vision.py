"""Prompt, request and response for locating figures and tables on a whole page."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .vision_extract import _largest_dpi

logger = logging.getLogger(__name__)

_MAX_PAGE_DPI = 216

PAGE_SYSTEM = """You locate the figures and tables on a page of a document.

Return every figure and every table on the page. For each one give:
- kind: "figure" or "table".
- box: the box around the full figure or table, including all of its panels, labels and notes.
- caption: its full caption as printed, starting with its number, or "" if it has none.
- caption_box: the box around its caption, or [] if it has none.

Give each box as [x1, y1, x2, y2] in pixel coordinates of the image."""

_BOX_SCHEMA = {"type": "array", "items": {"type": "integer"}}
_ITEM_PROPERTIES = {
    "kind": {"type": "string", "enum": ["figure", "table"]},
    "box": _BOX_SCHEMA,
    "caption": {"type": "string"},
    "caption_box": _BOX_SCHEMA,
}
PAGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": list(_ITEM_PROPERTIES),
                "properties": _ITEM_PROPERTIES,
            },
        },
    },
}


@dataclass
class PageSpec:
    """Page to search for figures and tables."""

    page_id: str
    pdf_path: Path
    page_num: int  # 1-indexed


@dataclass
class PageItem:
    """Figure or table located on a page, with boxes in page coordinates."""

    kind: str  # "figure" or "table"
    bbox: tuple[float, float, float, float]
    caption: str
    caption_bbox: tuple[float, float, float, float] | None


def render_page(page: pymupdf.Page) -> tuple[pymupdf.Pixmap, float]:
    """Render a page at the highest resolution that the vision model accepts.

    Parameters
    ----------
    page : pymupdf.Page
        Page to render.

    Returns
    -------
    image : pymupdf.Pixmap
        Image of the page.
    points_per_pixel : float
        Factor that converts pixel coordinates to page coordinates.
    """
    dpi = min(_MAX_PAGE_DPI, _largest_dpi(page.rect.width, page.rect.height))
    return page.get_pixmap(dpi=dpi), 72 / dpi


def parse_page_response(raw_text: str, points_per_pixel: float) -> list[PageItem] | None:
    """Convert the model's answer for a page to figures and tables.

    Parameters
    ----------
    raw_text : str
        Answer that follows ``PAGE_SCHEMA``.
    points_per_pixel : float
        Factor returned by ``render_page``.

    Returns
    -------
    list of PageItem or None
        Figures and tables in the order of the answer, or None if you cannot use the answer.
    """
    def to_points(box: list[int]) -> tuple[float, float, float, float] | None:
        if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
            return None
        return tuple(v * points_per_pixel for v in box)

    try:
        items = [
            PageItem(
                kind=item["kind"],
                bbox=to_points(item["box"]),
                caption=" ".join(item["caption"].split()),
                caption_bbox=to_points(item["caption_box"]),
            )
            for item in json.loads(raw_text)["items"]
        ]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("Could not parse a page response: %s", exc)
        return None
    return [item for item in items if item.bbox is not None]
