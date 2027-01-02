"""Extract figures and tables with the vision model."""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pymupdf

from .feature_extraction.page_vision import PageItem, PageSpec, load_page
from .figure_images import render_figure
from .models import (
    DocumentExtraction,
    ExtractedFigure,
    ExtractedTable,
    PendingVisionWork,
    TextBox,
)
from .pdf_processor import (
    SYNTHETIC_CAPTION_PREFIX,
    _compute_completeness,
    _normalize_ligatures,
)

if TYPE_CHECKING:
    from .feature_extraction.vision_api import VisionAPI

logger = logging.getLogger(__name__)

# We add this many points around each box because the model can place an edge on the content.
_CROP_MARGIN = 4.0

# We drop page text when at least this share of its words and numbers is in a vision table.
_MIN_TABLE_BOX_OVERLAP = 0.5
_MIN_TEXT_BOX_OVERLAP = 0.8
# We need this many words and numbers to recognise table text outside a table or picture box.
_MIN_TEXT_BOX_TOKENS = 4


@dataclass
class Visuals:
    """Figures and tables of one document."""

    figures: list[ExtractedFigure] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    failed_pages: list[int] = field(default_factory=list)  # Pages without a vision answer
    tables_unread: int = 0  # Tables that were located but have no cells


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def resolve_pending_vision(
    extractions: dict[str, DocumentExtraction], vision_api: "VisionAPI"
) -> None:
    """Add the figures and tables to extractions from ``extract_document``, in place.

    Pass all your documents together so that you wait for as few batches as possible.

    Parameters
    ----------
    extractions : dict of str to DocumentExtraction
        Extractions by document key. Those without ``pending_vision`` are left alone.
    vision_api : VisionAPI
        API to use.
    """
    pending = {
        key: ext.pending_vision for key, ext in extractions.items() if ext.pending_vision
    }
    for key, visuals in extract_visuals(pending, vision_api).items():
        ext, work = extractions[key], pending[key]
        ext.figures = visuals.figures
        ext.tables = visuals.tables
        ext.failed_pages = visuals.failed_pages
        _drop_table_text(ext, work.text_boxes, ext.tables)
        ext.completeness = _compute_completeness(
            ext.sections, ext.tables, ext.figures, ext.stats,
            tables_unread=visuals.tables_unread, failed_pages=len(visuals.failed_pages),
        )
        ext.quality_grade = ext.completeness.grade
        ext.pending_vision = None


def extract_visuals(
    pending: dict[str, PendingVisionWork], vision_api: "VisionAPI"
) -> dict[str, Visuals]:
    """Extract the figures and tables of several documents.

    Send every page to the vision model, which returns the page's figures and tables
    with the cells of each table. Save the figures as images.

    Parameters
    ----------
    pending : dict of str to PendingVisionWork
        Work by document key.
    vision_api : VisionAPI
        API to use.

    Returns
    -------
    dict of str to Visuals
        Figures and tables by document key.
    """
    specs: list[PageSpec] = []
    for key, work in pending.items():
        with pymupdf.open(str(work.pdf_path)) as doc:
            specs.extend(PageSpec(f"{key}__page{n}", work.pdf_path, n) for n in range(1, len(doc) + 1))
    logger.info(f"Vision: reading figures and tables on {len(specs)} pages")
    answers = iter(vision_api.read_pages_batch(specs))

    visuals: dict[str, Visuals] = {}
    for key, work in pending.items():
        result = visuals[key] = Visuals()
        with pymupdf.open(str(work.pdf_path)) as doc:
            items: dict[int, list[PageItem]] = {}
            for page_num, page_items in zip(range(1, len(doc) + 1), answers):
                if page_items is None:
                    result.failed_pages.append(page_num)
                items[page_num] = page_items or []
            if result.failed_pages:
                logger.warning(f"{key}: no vision answer for pages {result.failed_pages}")
            result.figures = _build_figures(doc, work, items)
            result.tables, result.tables_unread = _build_tables(doc, items)
    return visuals


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------


def _add_margin(
    page: pymupdf.Page, *boxes: tuple[float, float, float, float] | None
) -> tuple[float, float, float, float]:
    """Return the box around some boxes and a margin, within the page."""
    edges = list(zip(*(box for box in boxes if box is not None)))
    rect = pymupdf.Rect(min(edges[0]), min(edges[1]), max(edges[2]), max(edges[3]))
    margin = (-_CROP_MARGIN, -_CROP_MARGIN, _CROP_MARGIN, _CROP_MARGIN)
    return tuple((rect + margin) & page.rect)


def _build_figures(
    doc: pymupdf.Document, work: PendingVisionWork, items: dict[int, list[PageItem]]
) -> list[ExtractedFigure]:
    """Return the figures of a document, and save their images.

    Parameters
    ----------
    doc : pymupdf.Document
        Open document.
    work : PendingVisionWork
        Work for the document.
    items : dict of int to list of PageItem
        Figures and tables by page number.

    Returns
    -------
    list of ExtractedFigure
        Figures in page order. A figure without a caption gets a caption that names its page.
    """
    figures: list[ExtractedFigure] = []
    for page_num, page_items in items.items():
        on_page = [i for i in page_items if i.kind == "figure"]
        for position, item in enumerate(on_page):
            bbox = _add_margin(load_page(doc, page_num), item.bbox)
            image_path = None
            if work.images_dir is not None:
                image_path = render_figure(doc, page_num, bbox, work.images_dir, position)
            figures.append(ExtractedFigure(
                page_num=page_num,
                figure_index=len(figures),
                bbox=bbox,
                caption=_normalize_ligatures(
                    item.caption or f"{SYNTHETIC_CAPTION_PREFIX}figure on page {page_num}"
                ),
                image_path=image_path,
                number=item.number,
                caption_page=item.caption_page,
                caption_bbox=item.caption_bbox,
            ))
    return figures


def _build_tables(
    doc: pymupdf.Document, items: dict[int, list[PageItem]]
) -> tuple[list[ExtractedTable], int]:
    """Return the tables of a document, with their cells as the model copied them.

    Give a continued table the caption of the earlier table with the same number. Give a
    continued table without a caption the caption of the last table on the previous page.

    Parameters
    ----------
    doc : pymupdf.Document
        Open document.
    items : dict of int to list of PageItem
        Figures and tables by page number.

    Returns
    -------
    tables : list of ExtractedTable
        Tables in page order. You get each table's box drawn around the table and its
        caption when both are on one page, and around the table alone otherwise.
    tables_unread : int
        Number of tables left out because the model returned no cells for them.
    """
    tables: list[ExtractedTable] = []
    tables_unread = 0
    first_captions: dict[str, str] = {}  # Caption of the first table with each number
    last_captions: dict[int, str] = {}  # Caption of the last table on each page
    for page_num, page_items in items.items():
        n_on_page = 0
        for item in page_items:
            if item.kind != "table":
                continue
            if not any(cell for row in item.rows for cell in row):
                logger.warning(f"Page {page_num}: no cells for the table {item.caption[:80]!r}")
                tables_unread += 1
                continue
            n_cols = max(len(row) for row in item.rows)
            caption = item.caption or f"{SYNTHETIC_CAPTION_PREFIX}table on page {page_num}"
            if item.number and item.caption:
                if item.continued:
                    caption = first_captions.get(item.number, caption)
                first_captions.setdefault(item.number, caption)
            elif item.continued and not item.caption:
                caption = last_captions.get(page_num - 1, caption)
            tables.append(ExtractedTable(
                page_num=page_num,
                table_index=n_on_page,
                bbox=_add_margin(
                    load_page(doc, page_num), item.bbox,
                    # We add the caption to the box only when it is printed on the table's page.
                    item.caption_bbox if item.caption_page in (None, page_num) else None,
                ),
                headers=[],
                rows=[
                    [_normalize_ligatures(cell) for cell in row] + [""] * (n_cols - len(row))
                    for row in item.rows
                ],
                caption=_normalize_ligatures(caption),
                footnotes=_normalize_ligatures(item.notes),
                extraction_strategy="vision",
                number=item.number,
                continues_previous=item.continued,
                caption_page=item.caption_page,
                caption_bbox=item.caption_bbox,
            ))
            n_on_page += 1
            last_captions[page_num] = tables[-1].caption
    return tables, tables_unread


# ---------------------------------------------------------------------------
# Page text that repeats a table
# ---------------------------------------------------------------------------


def _has_center_in(
    box: tuple[float, float, float, float], region: tuple[float, float, float, float]
) -> bool:
    """Return True if the center of a box is inside a region."""
    x0, y0, x1, y1 = box
    return pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2) in pymupdf.Rect(region)


def _text_tokens(text: str) -> Counter:
    """Count the numbers and the words of two or more letters in markdown text."""
    text = re.sub(r"<!--.*?-->|</?\w+>", " ", text, flags=re.DOTALL)
    return Counter(re.findall(r"\d+|[^\W\d_]{2,}", text.lower()))


def _overlap(tokens: Counter, reference: Counter) -> float:
    """Return the share of `tokens` that is also in `reference`, or 0 if there are none."""
    return (tokens & reference).total() / tokens.total() if tokens else 0.0


def _find_table_text(
    markdown: str, boxes: list[TextBox], table: ExtractedTable
) -> list[TextBox]:
    """Find the page text that repeats a table extracted by vision.

    Compare words and numbers, so that you keep any text missing from the vision table.

    Parameters
    ----------
    markdown : str
        Text of the page.
    boxes : list of TextBox
        Layout boxes in the table's crop, in the order of the page's text.
    table : ExtractedTable
        Table extracted from the crop.

    Returns
    -------
    list of TextBox
        Boxes with the table and its caption, or an empty list if the table is in none of them.
    """
    cells = [*table.headers, *(cell for row in table.rows for cell in row), table.footnotes]
    table_tokens = _text_tokens(" ".join(cells))
    caption_tokens = _text_tokens(table.caption or "")

    captions: list[TextBox] = []
    bodies: list[TextBox] = []
    for box in boxes:
        tokens = _text_tokens(markdown[box.start:box.end])
        body = tokens - caption_tokens
        if box.box_class in ("table", "picture"):
            is_body = _overlap(body, table_tokens) >= _MIN_TABLE_BOX_OVERLAP
        else:
            is_body = (
                body.total() >= _MIN_TEXT_BOX_TOKENS
                and _overlap(body, table_tokens) >= _MIN_TEXT_BOX_OVERLAP
            )
        if is_body:
            bodies.append(box)
        elif not bodies and _overlap(tokens, caption_tokens) >= _MIN_TEXT_BOX_OVERLAP:
            captions.append(box)
    return captions + bodies if bodies else []


def _drop_table_text(
    ext: DocumentExtraction, text_boxes: dict[int, list[TextBox]], tables: list[ExtractedTable]
) -> None:
    """Replace, in place, the page text of each vision table with the table's caption.

    Parameters
    ----------
    ext : DocumentExtraction
        Extraction whose pages, full text and sections to update.
    text_boxes : dict of int to list of TextBox
        Layout boxes of each page, by page number.
    tables : list of ExtractedTable
        Tables extracted by vision.
    """
    pages = {p.page_num: p for p in ext.pages}

    # Collect each edit as (start, end, replacement) with offsets into the full text.
    edits: dict[tuple[int, int], str] = {}
    for table in tables:
        page = pages[table.page_num]
        boxes = [
            box for box in text_boxes.get(table.page_num, []) if _has_center_in(box.bbox, table.bbox)
        ]
        found = _find_table_text(page.markdown, boxes, table)
        for i, box in enumerate(found):
            caption = f"{table.caption}\n\n" if i == 0 and table.caption else ""
            edits.setdefault((page.char_start + box.start, page.char_start + box.end), caption)
    if not edits:
        return

    def shift(offset: int) -> int:
        moved = offset
        for (start, end), text in edits.items():
            if end <= offset:
                moved += len(text) - (end - start)
            elif start < offset:
                moved -= offset - start
        return moved

    for page in ext.pages:
        page_end = page.char_start + len(page.markdown)
        # We edit from the end so that we can still use the earlier offsets.
        for (start, end), text in sorted(edits.items(), reverse=True):
            if page.char_start <= start and end <= page_end:
                a, b = start - page.char_start, end - page.char_start
                page.markdown = page.markdown[:a] + text + page.markdown[b:]
    for page in ext.pages:
        page.char_start = shift(page.char_start)
    ext.full_markdown = "\n".join(p.markdown for p in ext.pages)

    sections = [
        replace(s, char_start=shift(s.char_start), char_end=shift(s.char_end))
        for s in ext.sections
    ]
    ext.sections = [s for s in sections if s.char_start < s.char_end]
