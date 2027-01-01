"""Render pages for the vision model and read the figures and tables from its answers."""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

# Anthropic shrinks an image above either limit for Claude 4.7 and later.
_MAX_IMAGE_EDGE = 2576
_MAX_IMAGE_TOKENS = 4784
_IMAGE_PATCH = 28

# We render no finer than this because a page has no more detail to show.
_MAX_DPI = 600

# We take two boxes to be the same when their areas differ by at most this share, and when
# at most this share of the smaller box lies outside the other.
_MAX_BOX_DIFFERENCE = 0.1

# We keep an item that only one answer has when the other items cover less than this
# share of its box.
_MIN_COVERED_SHARE = 0.5

PAGE_SYSTEM = """You read the figures and tables of a document, one page at a time. The work has \
two stages, and each request says which stage it is.

Every request starts with an image of the page and the text that the PDF file stores for the \
page. The stored text can be missing, out of order or wrong. Where it differs from an image, \
follow the image.

Stage 1: locate.

First give turn, the clockwise degrees by which to turn the image you see so that its figures \
and tables are upright. For most pages this is 0. If it is not 0, you get the page again, \
turned. If that image is still not upright, give the turn it needs.

Return every figure and every table on the page. A table of contents is not a table. \
For each one give:
- kind: "figure" or "table".
- box: the box around the whole figure or table, with all of its panels, headings, labels \
and notes.
- caption: its full caption or title as printed, starting with its label, or "" if it has none.
- caption_box: the box around its caption, or [] if it has none.
- number: its number as printed in the caption, such as "4", "II" or "A1", or "" if it has none.
- continued: true if it is a later part of a table that began on an earlier page.

Give each box as [x1, y1, x2, y2] in pixels of the page image.

Stage 2: read.

The request names one table of the page and shows it enlarged. If the table could be a later \
part of a table on the previous page, the request shows that page too. Give:
- rows: a copy of the table, cell for cell, read from the enlarged image.
- notes: the notes printed under the table, or "".
- continued: true if it is a later part of a table that began on an earlier page.

Copy the table as a grid. Give one list for each printed row, from the top, with the heading \
rows first. In each list give one string for each column, from the left, so that the cells of \
a printed column have the same position in every row. Copy the text of each cell as printed. \
Use "" for an empty cell. For a cell that spans several columns or rows, put its text in its \
first position and "" in the others. Write a cell that holds only mathematics in LaTeX, \
without $ signs. In a cell that mixes words and mathematics, keep the words as plain text and \
write each piece of mathematics in LaTeX between $ signs. A cell that holds only a number \
stays plain text, and a plus or minus sign does not make it mathematical. In the notes, write \
mathematical content in LaTeX between $ signs. Leave out no text of the table: all of it goes in a cell or in the notes. Do \
not add, move, merge, split or relabel anything.

Settling a difference.

Each stage is done twice. What the two answers agree on is kept as it is. Where they differ, \
a request shows you the points on which they differ. Look at the images again and give what \
is printed for each of those points. Either answer can be wrong, and both can be.

Asking for more.

In any answer you can ask to see more. You then get another turn with what you asked for:
- pages: the numbers of other pages of the document, for example to see where a table began \
or where it goes on.
- zooms: areas of this page to see enlarged, for example part of a large table whose small \
marks you cannot read with certainty. Give each area's box in pixels of the page image, and \
its turn, the clockwise degrees by which to turn the area so that its text is upright.
Return [] for both if you need nothing more."""

_BOX_SCHEMA = {"type": "array", "items": {"type": "integer"}}
_TURN_SCHEMA = {"type": "integer", "enum": [0, 90, 180, 270]}


def _object(properties: dict) -> dict:
    """Return the schema of an object that has exactly these properties."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


_REQUEST_PROPERTIES = {
    "pages": {"type": "array", "items": {"type": "integer"}},
    "zooms": {"type": "array", "items": _object({"box": _BOX_SCHEMA, "turn": _TURN_SCHEMA})},
}
_ITEM_SCHEMA = _object({
    "kind": {"type": "string", "enum": ["figure", "table"]},
    "box": _BOX_SCHEMA,
    "caption": {"type": "string"},
    "caption_box": _BOX_SCHEMA,
    "number": {"type": "string"},
    "continued": {"type": "boolean"},
})
# Keep the requests last, so that the model reads the images before it asks for more.
LOCATE_SCHEMA = _object({
    "turn": _TURN_SCHEMA,
    "items": {"type": "array", "items": _ITEM_SCHEMA},
    **_REQUEST_PROPERTIES,
})
READ_SCHEMA = _object({
    "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
    "notes": {"type": "string"},
    "continued": {"type": "boolean"},
    **_REQUEST_PROPERTIES,
})
# Answer that settles the cells on which two copies of a table with the same grid differ.
SETTLE_CELLS_SCHEMA = _object({
    "cells": {"type": "array", "items": {"type": "string"}},
    "notes": {"type": "string"},
    "continued": {"type": "boolean"},
    **_REQUEST_PROPERTIES,
})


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
    continued: bool = False  # True if it is a later part of a table from an earlier page
    rows: list[list[str]] = field(default_factory=list)  # Cells of a table, as printed
    notes: str = ""  # Notes printed under a table


@dataclass
class PageView:
    """Image of a page as the model sees it."""

    rect: tuple[float, float, float, float]  # Page in page coordinates
    turn: int  # Clockwise degrees by which the page is turned
    points_per_pixel: float

    def to_page(self, box: list[int]) -> tuple[float, float, float, float] | None:
        """Convert a box in pixels of the image to page coordinates, or return None for no box."""
        if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
            return None
        turn = pymupdf.Matrix(self.turn)
        corner = (pymupdf.Rect(self.rect) * turn).tl
        turned = pymupdf.Rect([v * self.points_per_pixel for v in box]) + (*corner, *corner)
        return tuple(turned * ~turn)

    def to_pixels(self, bbox: tuple[float, float, float, float]) -> list[int]:
        """Convert a box in page coordinates to pixels of the image."""
        turn = pymupdf.Matrix(self.turn)
        corner = (pymupdf.Rect(self.rect) * turn).tl
        turned = (pymupdf.Rect(bbox) * turn).normalize() - (*corner, *corner)
        return [round(v / self.points_per_pixel) for v in turned]


@dataclass
class Zoom:
    """Area of a page that the model asked to see enlarged."""

    bbox: tuple[float, float, float, float]
    turn: int  # Clockwise degrees by which to turn the area of the page
    pixel_box: list[int]  # Area in pixels of the image that the model saw


@dataclass
class Answer:
    """Answer of the model, with any request to see more."""

    raw_text: str = ""  # Answer as the model gave it
    pages: list[int] = field(default_factory=list)  # Other pages that the model asked to see
    zooms: list[Zoom] = field(default_factory=list)

    @property
    def needs_more(self) -> bool:
        """Return True if the model asked for more images."""
        return bool(self.pages or self.zooms)


@dataclass
class PageAnswer(Answer):
    """Figures and tables that the model located on a page."""

    items: list[PageItem] = field(default_factory=list)
    turn: int = 0  # Clockwise degrees by which the model wants the page image turned

    def agrees_with(self, other: PageAnswer) -> bool:
        """Return True if two answers locate the same figures and tables.

        Compare the turn, the number of items, and for each pair of items the kind, the
        caption without its spaces, the number, the continued mark and the box.
        """
        _agreed, mine, theirs = self.split(other)
        return self.turn == other.turn and not mine and not theirs

    def split(self, other: PageAnswer) -> tuple[list[PageItem], list[PageItem], list[PageItem]]:
        """Return the items that both answers have, and those that only each one has.

        Returns
        -------
        agreed : list of PageItem
            Items of this answer that the other answer describes in the same way.
        mine : list of PageItem
            Items that only this answer has.
        theirs : list of PageItem
            Items that only the other answer has.
        """
        agreed: list[PageItem] = []
        mine: list[PageItem] = []
        theirs = list(other.items)
        for item in self.items:
            match = next((o for o in theirs if _is_same_item(item, o)), None)
            if match is None:
                mine.append(item)
            else:
                agreed.append(item)
                theirs.remove(match)
        return agreed, mine, theirs

    def settle(self, other: PageAnswer, settled: PageAnswer) -> PageAnswer:
        """Return the answer that keeps what two answers agree on and settles the rest.

        Keep the items that both answers have. Add the items of the settled answer, each with
        the caption, number and continued mark on which the two answers agree for it. Keep an
        item that only one answer has if the other items leave most of its box empty and none
        of them has its caption, so that settling can redraw an item but cannot remove it.

        Parameters
        ----------
        other : PageAnswer
            Second answer, with the same turn as this one.
        settled : PageAnswer
            Answer of the model for the items that only one answer has.

        Returns
        -------
        PageAnswer
            Settled answer, with the requests of ``settled``.
        """
        agreed, mine, theirs = self.split(other)
        added = [
            _keep_agreed_fields(item, mine, theirs) for item in settled.items
            if not any(_is_same_box(item.bbox, kept.bbox) for kept in agreed)
        ]
        for item in [*theirs, *mine]:
            box = pymupdf.Rect(item.bbox)
            covered = sum(abs(box & pymupdf.Rect(kept.bbox)) for kept in agreed + added)
            # An item with the caption of a kept item is that item with another box.
            is_redrawn = item.caption and any(
                kept.kind == item.kind and _squeeze(kept.caption) == _squeeze(item.caption)
                for kept in agreed + added
            )
            if covered < _MIN_COVERED_SHARE * abs(box) and not is_redrawn:
                added.append(item)
        return PageAnswer(
            raw_text=settled.raw_text, pages=settled.pages, zooms=settled.zooms,
            items=agreed + added, turn=self.turn,
        )


@dataclass
class TableAnswer(Answer):
    """Cells that the model copied from one table."""

    rows: list[list[str]] = field(default_factory=list)
    notes: str = ""
    continued: bool = False

    def agrees_with(self, other: TableAnswer) -> bool:
        """Return True if two answers have the same cells, notes and continued mark, spaces aside."""
        return (
            self.disputed_cells(other) == []
            and self.has_same_notes(other)
            and self.continued == other.continued
        )

    def has_same_notes(self, other: TableAnswer) -> bool:
        """Return True if two answers have the same notes, spaces aside."""
        return _squeeze(self.notes) == _squeeze(other.notes)

    def disputed_cells(self, other: TableAnswer) -> list[tuple[int, int]] | None:
        """Return the row and column of each cell on which two answers differ, spaces aside.

        Returns
        -------
        list of (int, int) or None
            Positions counted from 0, or None if the two grids have different shapes.
        """
        if [len(row) for row in self.rows] != [len(row) for row in other.rows]:
            return None
        return [
            (r, c)
            for r, (mine, theirs) in enumerate(zip(self.rows, other.rows))
            for c, (a, b) in enumerate(zip(mine, theirs))
            if _squeeze(a) != _squeeze(b)
        ]


def _squeeze(text: str) -> str:
    """Return text without its spaces."""
    return "".join(text.split())


def _is_same_box(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Return True if two boxes differ by at most ``_MAX_BOX_DIFFERENCE`` in area and overlap."""
    first, second = pymupdf.Rect(a), pymupdf.Rect(b)
    small, large = sorted((abs(first), abs(second)))
    return (
        large - small <= _MAX_BOX_DIFFERENCE * large
        and abs(first & second) >= (1 - _MAX_BOX_DIFFERENCE) * small
    )


def _keep_agreed_fields(item: PageItem, mine: list[PageItem], theirs: list[PageItem]) -> PageItem:
    """Return a settled item with the fields on which two answers agree for it.

    Parameters
    ----------
    item : PageItem
        Item of the settled answer.
    mine, theirs : list of PageItem
        Items that only the first and only the second answer have.

    Returns
    -------
    PageItem
        The item, with the caption and its box, the number and the continued mark taken from
        the two answers where both have an item of its kind in its box and give the same value.
    """
    def twin(items: list[PageItem]) -> PageItem | None:
        return next(
            (i for i in items if i.kind == item.kind and _is_same_box(i.bbox, item.bbox)), None,
        )

    first, second = twin(mine), twin(theirs)
    if first is None or second is None:
        return item
    if _squeeze(first.caption) == _squeeze(second.caption):
        item.caption, item.caption_bbox = first.caption, first.caption_bbox
    if first.number == second.number:
        item.number = first.number
    if first.continued == second.continued:
        item.continued = first.continued
    return item


def _is_same_item(a: PageItem, b: PageItem) -> bool:
    """Return True if two answers describe one figure or table in the same way."""
    if (a.kind, a.number, a.continued) != (b.kind, b.number, b.continued):
        return False
    if _squeeze(a.caption) != _squeeze(b.caption):
        return False
    return _is_same_box(a.bbox, b.bbox)


def load_page(doc: pymupdf.Document, page_num: int) -> pymupdf.Page:
    """Return a page whose text coordinates match its image coordinates."""
    page = doc[page_num - 1]
    # Remove the rotation because PyMuPDF gives text coordinates for the unrotated page.
    page.remove_rotation()
    return page


def _largest_dpi(width: float, height: float) -> int:
    """Return the highest resolution at which Anthropic does not shrink an image.

    Parameters
    ----------
    width, height : float
        Size of the image in points.

    Returns
    -------
    int
        Resolution in dots per inch, at most ``_MAX_DPI``.
    """
    def patches(size: float, dpi: int) -> int:
        # Allow one extra pixel because PyMuPDF rounds a clip outwards.
        return math.ceil((math.ceil(size * dpi / 72) + 1) / _IMAGE_PATCH)

    dpi = min(_MAX_DPI, int(_MAX_IMAGE_EDGE / max(width, height) * 72))
    while dpi > 1 and (
        max(patches(width, dpi), patches(height, dpi)) * _IMAGE_PATCH > _MAX_IMAGE_EDGE
        or patches(width, dpi) * patches(height, dpi) > _MAX_IMAGE_TOKENS
    ):
        dpi -= 1
    return dpi


def _render(page: pymupdf.Page, clip: pymupdf.Rect, turn: int) -> tuple[pymupdf.Pixmap, float]:
    """Return the largest image you can send of part of a page, turned, and its points per pixel."""
    width, height = (clip.height, clip.width) if turn % 180 else (clip.width, clip.height)
    dpi = _largest_dpi(width, height)
    matrix = pymupdf.Matrix(dpi / 72, dpi / 72).prerotate(turn)
    return page.get_pixmap(matrix=matrix, clip=clip), 72 / dpi


def render_page(page: pymupdf.Page, turn: int = 0) -> tuple[pymupdf.Pixmap, PageView]:
    """Render a page as large as you can send it.

    Parameters
    ----------
    page : pymupdf.Page
        Page to render.
    turn : int
        Clockwise degrees by which to turn the page, a multiple of 90.

    Returns
    -------
    image : pymupdf.Pixmap
        Image of the page.
    view : PageView
        Use it to convert boxes in the image to page coordinates.
    """
    image, points_per_pixel = _render(page, page.rect, turn)
    return image, PageView(tuple(page.rect), turn, points_per_pixel)


def render_zoom(page: pymupdf.Page, zoom: Zoom) -> pymupdf.Pixmap:
    """Render the area of a page that the model asked to see enlarged."""
    return _render(page, pymupdf.Rect(zoom.bbox) & page.rect, zoom.turn)[0]


def render_table(page: pymupdf.Page, table: PageItem, turn: int, margin: float) -> pymupdf.Pixmap:
    """Render a table with its caption and a margin in points, turned, as large as you can send it."""
    rect = pymupdf.Rect(table.bbox)
    if table.caption_bbox is not None:
        rect |= pymupdf.Rect(table.caption_bbox)
    return _render(page, (rect + (-margin, -margin, margin, margin)) & page.rect, turn)[0]


def _parse_requests(answer: dict, view: PageView) -> dict:
    """Return the pages and zooms that an answer asks for, as fields of ``Answer``."""
    zooms = [
        Zoom(view.to_page(zoom["box"]), (view.turn + int(zoom["turn"])) % 360, zoom["box"])
        for zoom in answer["zooms"]
    ]
    return {
        "pages": [int(page_num) for page_num in answer["pages"]],
        "zooms": [zoom for zoom in zooms if zoom.bbox is not None],
    }


def parse_page_response(raw_text: str, view: PageView) -> PageAnswer | None:
    """Convert the model's answer for the first stage to figures, tables and requests.

    Parameters
    ----------
    raw_text : str
        Answer that follows ``LOCATE_SCHEMA``.
    view : PageView
        View returned by ``render_page`` for the image that the model saw.

    Returns
    -------
    PageAnswer or None
        Answer with boxes in page coordinates, or None if you cannot use the answer.
    """
    try:
        answer = json.loads(raw_text)
        boxes = [view.to_page(item["box"]) for item in answer["items"]]
        if None in boxes:
            logger.warning("Left out %d items without a usable box", boxes.count(None))
        items = [
            PageItem(
                kind=item["kind"],
                bbox=box,
                caption=" ".join(item["caption"].split()),
                caption_bbox=view.to_page(item["caption_box"]),
                number=item["number"].strip(),
                continued=item["continued"] and item["kind"] == "table",
            )
            for item, box in zip(answer["items"], boxes)
            if box is not None
        ]
        return PageAnswer(
            raw_text=raw_text,
            items=items,
            turn=int(answer["turn"]),
            **_parse_requests(answer, view),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("Could not parse a page response: %s", exc)
        return None


def parse_table_response(raw_text: str, view: PageView) -> TableAnswer | None:
    """Convert the model's answer for the second stage to the cells of a table.

    Parameters
    ----------
    raw_text : str
        Answer that follows ``READ_SCHEMA``.
    view : PageView
        View returned by ``render_page`` for the page image that the model saw.

    Returns
    -------
    TableAnswer or None
        Answer, or None if you cannot use it.
    """
    try:
        answer = json.loads(raw_text)
        return TableAnswer(
            raw_text=raw_text,
            rows=[[" ".join(cell.split()) for cell in row] for row in answer["rows"]],
            notes=" ".join(answer["notes"].split()),
            continued=bool(answer["continued"]),
            **_parse_requests(answer, view),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("Could not parse a table response: %s", exc)
        return None


def parse_cells_response(
    raw_text: str, view: PageView, first: TableAnswer, second: TableAnswer,
) -> TableAnswer | None:
    """Convert the model's answer for the disputed cells of a table to the settled table.

    Keep every cell, the notes and the continued mark on which the two copies agree, and
    take the rest from the model's answer.

    Parameters
    ----------
    raw_text : str
        Answer that follows ``SETTLE_CELLS_SCHEMA``.
    view : PageView
        View returned by ``render_page`` for the page image that the model saw.
    first, second : TableAnswer
        Two copies of the table with the same grid.

    Returns
    -------
    TableAnswer or None
        Settled table, or None if you cannot use the answer.
    """
    try:
        answer = json.loads(raw_text)
        disputed = first.disputed_cells(second)
        if len(answer["cells"]) != len(disputed):
            logger.warning(
                "The model settled %d cells of %d", len(answer["cells"]), len(disputed),
            )
            return None
        rows = [list(row) for row in first.rows]
        for (r, c), text in zip(disputed, answer["cells"]):
            rows[r][c] = " ".join(text.split())
        return TableAnswer(
            raw_text=raw_text,
            rows=rows,
            notes=first.notes if first.has_same_notes(second) else " ".join(answer["notes"].split()),
            continued=(
                first.continued if first.continued == second.continued else bool(answer["continued"])
            ),
            **_parse_requests(answer, view),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("Could not parse a settling response: %s", exc)
        return None
