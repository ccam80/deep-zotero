"""Render pages for the vision model and read the figures and tables from its answers."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from .vision_extract import _largest_dpi

logger = logging.getLogger(__name__)

_MAX_PAGE_DPI = 216
_MAX_ZOOM_DPI = 400

PAGE_SYSTEM = """You locate the figures and tables on a page of a document.

Return every figure and every table on the page. For each one give:
- kind: "figure" or "table".
- box: the box around the full figure or table, including all of its panels, labels and notes.
- caption: its full caption as printed, starting with its number, or "" if it has none.
- caption_box: the box around its caption, or [] if it has none.
- number: its number as printed in the caption, such as "4", "II" or "A1", or "" if it has none.
- continues_previous: true if it is a table that continues the last table on the previous page.

Give each box as [x1, y1, x2, y2] in pixel coordinates of the page image.

If you need to see more to be sure of your answer, ask for it and you will get another turn:
- see_neighbours: true to see the previous and next pages. Ask if a table says that it \
continues, or if a table without a caption could continue one from the previous page.
- zoom_boxes: boxes around areas to see at a higher resolution. Ask if you cannot read a \
character in a caption, or cannot tell where one captioned figure ends and the next begins. \
Return [] if the page is clear."""

_BOX_SCHEMA = {"type": "array", "items": {"type": "integer"}}
_ITEM_PROPERTIES = {
    "kind": {"type": "string", "enum": ["figure", "table"]},
    "box": _BOX_SCHEMA,
    "caption": {"type": "string"},
    "caption_box": _BOX_SCHEMA,
    "number": {"type": "string"},
    "continues_previous": {"type": "boolean"},
}
# Keep the items first, so that the model looks at the page before it decides to ask for more.
PAGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items", "see_neighbours", "zoom_boxes"],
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
        "see_neighbours": {"type": "boolean"},
        "zoom_boxes": {"type": "array", "items": _BOX_SCHEMA},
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
    """Figure or table on a page, with its boxes in page coordinates."""

    kind: str  # "figure" or "table"
    bbox: tuple[float, float, float, float]
    caption: str
    caption_bbox: tuple[float, float, float, float] | None
    number: str = ""  # As printed, such as "4", "II" or "A1"
    continues_previous: bool = False  # True if it continues the last table on the previous page


@dataclass
class PageAnswer:
    """Figures and tables on a page, with any request to see more."""

    items: list[PageItem]
    raw_text: str = ""  # Answer as the model gave it
    see_neighbours: bool = False
    zoom_bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)

    @property
    def needs_more(self) -> bool:
        """Return True if the model asked for more images."""
        return self.see_neighbours or bool(self.zoom_bboxes)


def render_page(page: pymupdf.Page) -> tuple[pymupdf.Pixmap, float]:
    """Render a page as large as you can send it, up to ``_MAX_PAGE_DPI``.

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


def render_zoom(page: pymupdf.Page, bbox: tuple[float, float, float, float]) -> pymupdf.Pixmap:
    """Render part of a page as large as you can send it, up to ``_MAX_ZOOM_DPI``."""
    clip = pymupdf.Rect(bbox) & page.rect
    return page.get_pixmap(clip=clip, dpi=min(_MAX_ZOOM_DPI, _largest_dpi(clip.width, clip.height)))


def parse_page_response(raw_text: str, points_per_pixel: float) -> PageAnswer | None:
    """Convert the model's answer for a page to figures, tables and requests.

    Parameters
    ----------
    raw_text : str
        Answer that follows ``PAGE_SCHEMA``.
    points_per_pixel : float
        Factor returned by ``render_page``.

    Returns
    -------
    PageAnswer or None
        Answer with boxes in page coordinates, or None if you cannot use the answer.
    """
    def to_points(box: list[int]) -> tuple[float, float, float, float] | None:
        if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
            return None
        return tuple(v * points_per_pixel for v in box)

    try:
        answer = json.loads(raw_text)
        items = [
            PageItem(
                kind=item["kind"],
                bbox=to_points(item["box"]),
                caption=" ".join(item["caption"].split()),
                caption_bbox=to_points(item["caption_box"]),
                number=item["number"].strip(),
                continues_previous=item["continues_previous"] and item["kind"] == "table",
            )
            for item in answer["items"]
        ]
        zoom_bboxes = [to_points(box) for box in answer["zoom_boxes"]]
        see_neighbours = bool(answer["see_neighbours"])
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("Could not parse a page response: %s", exc)
        return None
    return PageAnswer(
        items=[item for item in items if item.bbox is not None],
        raw_text=raw_text,
        see_neighbours=see_neighbours,
        zoom_bboxes=[bbox for bbox in zoom_bboxes if bbox is not None],
    )
