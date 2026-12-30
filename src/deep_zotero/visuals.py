"""Extract figures and tables with the vision model."""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pymupdf

from .feature_extraction.captions import _parse_caption_number
from .feature_extraction.page_vision import PageItem, PageSpec
from .feature_extraction.postprocessors.cell_cleaning import clean_cells
from .feature_extraction.vision_extract import AgentResponse, compute_recrop_bbox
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
    from .feature_extraction.vision_api import TableVisionSpec, VisionAPI

logger = logging.getLogger(__name__)

# We add this many points around each box because the model can place an edge on the content.
_CROP_MARGIN = 4.0

# We drop page text when at least this share of its words and numbers is in a vision table.
_MIN_TABLE_BOX_OVERLAP = 0.5
_MIN_TEXT_BOX_OVERLAP = 0.8
# We need this many words and numbers to recognise table text outside a table or picture box.
_MIN_TEXT_BOX_TOKENS = 4

# Clockwise degrees by which to turn text upright, by its writing direction on the page.
_TURN_BY_DIRECTION = {(0, -1): 90, (-1, 0): 180, (0, 1): 270}


@dataclass
class Visuals:
    """Figures and tables of one document."""

    figures: list[ExtractedFigure] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    vision_details: list[dict] = field(default_factory=list)
    failed_pages: list[int] = field(default_factory=list)  # Pages without a vision answer


@dataclass
class _TableCrop:
    """Part of a page to send for table transcription."""

    doc_key: str
    index: int  # Position among the document's tables
    pending: PendingVisionWork
    page_num: int
    bbox: tuple[float, float, float, float]
    caption: str
    rotation: int  # Clockwise degrees by which to turn the crop
    from_ocr: bool  # True if the PDF file has no usable text for the crop


@dataclass
class _Transcript:
    """Final answer for a table crop, with a record of the retries."""

    response: AgentResponse
    recrop_bbox_pct: list[float] | None = None
    fullpage: AgentResponse | None = None

    @property
    def is_from_fullpage(self) -> bool:
        """Return True if the answer is from the full-page retry."""
        return self.response is self.fullpage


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
        ext.vision_details = visuals.vision_details or None
        ext.failed_pages = visuals.failed_pages
        _drop_table_text(ext, work.text_boxes, ext.tables)
        with pymupdf.open(str(work.pdf_path)) as doc:
            ext.completeness = _compute_completeness(
                doc, ext.pages, ext.sections, ext.tables, ext.figures, ext.stats,
            )
        ext.quality_grade = ext.completeness.grade
        ext.pending_vision = None


def extract_visuals(
    pending: dict[str, PendingVisionWork], vision_api: "VisionAPI"
) -> dict[str, Visuals]:
    """Extract the figures and tables of several documents.

    Send every page to the vision model to locate its figures and tables, save the
    figures as images, then send a crop of each table for transcription.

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
    logger.info(f"Vision: locating figures and tables on {len(specs)} pages")
    located = iter(vision_api.locate_items_batch(specs))

    visuals: dict[str, Visuals] = {}
    crops: list[_TableCrop] = []
    for key, work in pending.items():
        result = visuals[key] = Visuals()
        with pymupdf.open(str(work.pdf_path)) as doc:
            items: dict[int, list[PageItem]] = {}
            for page_num, page_items in zip(range(1, len(doc) + 1), located):
                if page_items is None:
                    result.failed_pages.append(page_num)
                items[page_num] = page_items or []
            if result.failed_pages:
                logger.warning(f"{key}: no vision answer for pages {result.failed_pages}")
            result.figures = _build_figures(doc, work, items)
            crops.extend(_find_table_crops(doc, key, work, items))

    transcripts = _transcribe(crops, vision_api)
    for key, result in visuals.items():
        result.tables, result.vision_details = _build_tables(
            [(c, t) for c, t in zip(crops, transcripts, strict=True) if c.doc_key == key]
        )
    return visuals


# ---------------------------------------------------------------------------
# Figures and table crops
# ---------------------------------------------------------------------------


def _load_page(doc: pymupdf.Document, page_num: int) -> pymupdf.Page:
    """Return a page whose text coordinates match its image coordinates."""
    page = doc[page_num - 1]
    # Remove the rotation because PyMuPDF gives text coordinates for the unrotated page.
    page.remove_rotation()
    return page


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
    """Return the captioned figures of a document, and save their images.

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
        Figures in page order. Figures without a caption are left out because you
        cannot search for them.
    """
    figures: list[ExtractedFigure] = []
    for page_num, page_items in items.items():
        captioned = [i for i in page_items if i.kind == "figure" and i.caption]
        for position, item in enumerate(captioned):
            bbox = _add_margin(_load_page(doc, page_num), item.bbox)
            image_path = None
            if work.images_dir is not None:
                image_path = render_figure(doc, page_num, bbox, work.images_dir, position)
            figures.append(ExtractedFigure(
                page_num=page_num,
                figure_index=len(figures),
                bbox=bbox,
                caption=_normalize_ligatures(item.caption),
                image_path=image_path,
            ))
    return figures


def _find_table_crops(
    doc: pymupdf.Document, key: str, work: PendingVisionWork, items: dict[int, list[PageItem]]
) -> list[_TableCrop]:
    """Return a crop for each table of a document, including its caption.

    Parameters
    ----------
    doc : pymupdf.Document
        Open document.
    key : str
        Key of the document.
    work : PendingVisionWork
        Work for the document.
    items : dict of int to list of PageItem
        Figures and tables by page number.

    Returns
    -------
    list of _TableCrop
        Crops in page order.
    """
    crops: list[_TableCrop] = []
    for page_num, page_items in items.items():
        for item in page_items:
            if item.kind != "table":
                continue
            page = _load_page(doc, page_num)
            bbox = _add_margin(page, item.bbox, item.caption_bbox)
            region = work.sideways.get(page_num)
            if region is not None and _has_center_in(bbox, region.bbox):
                rotation, from_ocr = region.rotation, True
            else:
                rotation = _find_text_rotation(page, bbox)
                from_ocr = not page.get_text("text", clip=pymupdf.Rect(bbox)).strip()
            crops.append(_TableCrop(
                key, len(crops), work, page_num, bbox, item.caption, rotation, from_ocr,
            ))
    return crops


def _find_text_rotation(page: pymupdf.Page, bbox: tuple[float, float, float, float]) -> int:
    """Return the clockwise degrees by which to turn most of the text in a box upright."""
    n_chars: Counter[int] = Counter()
    for block in page.get_text("dict", clip=pymupdf.Rect(bbox))["blocks"]:
        for line in block.get("lines", []):
            direction = tuple(round(v) for v in line["dir"])
            n_chars[_TURN_BY_DIRECTION.get(direction, 0)] += sum(len(s["text"]) for s in line["spans"])
    return n_chars.most_common(1)[0][0] if n_chars else 0


# ---------------------------------------------------------------------------
# Table transcription
# ---------------------------------------------------------------------------


def _build_table_spec(
    crop: _TableCrop, bbox: tuple[float, float, float, float], prefix: str = ""
) -> "TableVisionSpec":
    """Return the request for one crop of a table.

    Parameters
    ----------
    crop : _TableCrop
        Table to transcribe.
    bbox : tuple of float
        Part of the page to send.
    prefix : str
        Prefix that identifies a retry.

    Returns
    -------
    TableVisionSpec
        Request for the vision API.
    """
    from .feature_extraction.vision_api import TableVisionSpec

    if crop.from_ocr:
        markdown = next((p.markdown for p in crop.pending.pages if p.page_num == crop.page_num), "")
        raw_text = "\n".join(
            markdown[box.start:box.end]
            for box in crop.pending.text_boxes.get(crop.page_num, [])
            if _has_center_in(box.bbox, bbox)
        )
    else:
        with pymupdf.open(str(crop.pending.pdf_path)) as doc:
            raw_text = _load_page(doc, crop.page_num).get_text("text", clip=pymupdf.Rect(bbox))
    return TableVisionSpec(
        table_id=f"{crop.doc_key}__{prefix}p{crop.page_num}_t{crop.index}",
        pdf_path=crop.pending.pdf_path,
        page_num=crop.page_num,
        bbox=bbox,
        raw_text=raw_text,
        caption=crop.caption,
        rotation=crop.rotation,
        from_ocr=crop.from_ocr,
    )


def _is_complete(response: AgentResponse) -> bool:
    """Return True if a response has a whole table."""
    return (
        response.parse_success
        and response.is_table
        and not response.is_incomplete
        and bool(response.headers or response.rows)
    )


def _transcribe(crops: list[_TableCrop], vision_api: "VisionAPI") -> list[_Transcript]:
    """Transcribe the table in each crop, with retries for the incomplete ones.

    Retry with the crop that the model asks for. If you still have no whole table,
    retry with the full page.

    Parameters
    ----------
    crops : list of _TableCrop
        Crops to transcribe.
    vision_api : VisionAPI
        API to use.

    Returns
    -------
    list of _Transcript
        Best answer for each crop, in the same order.
    """
    def run(tries: list[tuple[int, tuple[float, float, float, float]]], prefix: str = "") -> dict:
        if not tries:
            return {}
        logger.info(f"Vision: transcribing {len(tries)} tables {prefix.rstrip('_')}".rstrip())
        specs = [_build_table_spec(crops[i], bbox, prefix) for i, bbox in tries]
        responses = vision_api.extract_tables_batch(specs)
        return {i: response for (i, _), response in zip(tries, responses, strict=True)}

    first = run([(i, crop.bbox) for i, crop in enumerate(crops)])
    transcripts = [_Transcript(first[i]) for i in range(len(crops))]

    recrops = {
        i: compute_recrop_bbox(crops[i].bbox, r.recrop_bbox_pct, crops[i].rotation)
        for i, r in first.items()
        if r.is_table and r.recrop_needed and r.recrop_bbox_pct is not None
    }
    for i, response in run(list(recrops.items()), "recrop_").items():
        if _is_complete(response):
            transcripts[i] = _Transcript(response, recrop_bbox_pct=first[i].recrop_bbox_pct)

    retries = []
    for i, crop in enumerate(crops):
        response = transcripts[i].response
        if not response.is_table or _is_complete(response):
            continue
        bbox = crop.bbox
        if crop.caption:
            with pymupdf.open(str(crop.pending.pdf_path)) as doc:
                bbox = tuple(_load_page(doc, crop.page_num).rect)
        elif response.parse_success:
            # Keep this answer because the model needs a caption to pick a table from a full page.
            continue
        retries.append((i, bbox))
    for i, response in run(retries, "fullpage_").items():
        transcripts[i].fullpage = response
        if response.parse_success and response.is_table and (response.headers or response.rows):
            transcripts[i].response = response
    return transcripts


def _build_tables(
    transcribed: list[tuple[_TableCrop, _Transcript]],
) -> tuple[list[ExtractedTable], list[dict]]:
    """Convert the transcripts of one document to tables.

    Parameters
    ----------
    transcribed : list of tuple
        Crops with their transcripts, in page order.

    Returns
    -------
    tables : list of ExtractedTable
        Tables that the model could read.
    vision_details : list of dict
        Record of every crop, for debugging.
    """
    tables: list[ExtractedTable] = []
    details: list[dict] = []
    from_fullpage: list[bool] = []
    for crop, transcript in transcribed:
        response, fullpage = transcript.response, transcript.fullpage
        details.append({
            "text_layer_caption": crop.caption,
            "vision_caption": response.caption,
            "page_num": crop.page_num,
            "crop_bbox": list(crop.bbox),
            "recropped": transcript.recrop_bbox_pct is not None,
            "recrop_bbox_pct": transcript.recrop_bbox_pct,
            "parse_success": response.parse_success,
            "is_table": response.is_table,
            "is_incomplete": response.is_incomplete,
            "incomplete_reason": response.incomplete_reason,
            "recrop_needed": response.recrop_needed,
            "raw_response": response.raw_response,
            "headers": response.headers,
            "rows": response.rows,
            "footnotes": response.footnotes,
            "table_label": response.table_label,
            "fullpage_attempted": fullpage is not None,
            "fullpage_parse_success": fullpage.parse_success if fullpage else None,
        })
        if not response.is_table:
            logger.info(f"Page {crop.page_num}: no table in the crop for {crop.caption[:80]!r}")
            continue
        if not response.parse_success or not (response.headers or response.rows):
            logger.warning(f"Page {crop.page_num}: could not read the table {crop.caption[:80]!r}")
            continue

        headers, rows = clean_cells(response.headers, response.rows)
        caption = response.caption or crop.caption
        # Use the caption from the page when the transcript leaves out the table number.
        if _parse_caption_number(crop.caption) and not _parse_caption_number(caption):
            caption = crop.caption
        from_fullpage.append(transcript.is_from_fullpage)
        tables.append(ExtractedTable(
            page_num=crop.page_num,
            table_index=0,
            bbox=tuple(crop.bbox),
            headers=headers,
            rows=rows,
            caption=_normalize_ligatures(caption),
            caption_position="above",
            footnotes=response.footnotes,
            extraction_strategy="vision",
        ))

    tables = _drop_repeated_tables(tables, from_fullpage)
    _assign_continuation_captions(tables)
    n_on_page: Counter[int] = Counter()
    for table in tables:
        if not table.caption:
            table.caption = f"{SYNTHETIC_CAPTION_PREFIX}table on page {table.page_num}"
        table.table_index = n_on_page[table.page_num]
        n_on_page[table.page_num] += 1
    return tables, details


def _drop_repeated_tables(
    tables: list[ExtractedTable], from_fullpage: list[bool],
) -> list[ExtractedTable]:
    """Remove each full-page table that repeats another table on its page.

    Compare the page, caption, headers and rows to recognise a repeat.

    Parameters
    ----------
    tables : list of ExtractedTable
        Tables extracted from one document.
    from_fullpage : list of bool
        True for each table extracted from a full-page retry.

    Returns
    -------
    list of ExtractedTable
        Remaining tables, in their original order.
    """
    def key(t: ExtractedTable) -> tuple:
        return t.page_num, t.caption, tuple(t.headers), tuple(map(tuple, t.rows))

    # We collect the cropped tables first because we may reach a repeat before its original.
    seen = {key(t) for t, fullpage in zip(tables, from_fullpage, strict=True) if not fullpage}
    kept = []
    for t, fullpage in zip(tables, from_fullpage, strict=True):
        if fullpage:
            if key(t) in seen:
                continue
            seen.add(key(t))
        kept.append(t)
    return kept


def _header_key(headers: list[str]) -> tuple[str, ...]:
    """Return the words of the column headers, for comparing two tables."""
    # Drop punctuation because the model can write the same apostrophe in different ways.
    words = (" ".join(re.findall(r"\w+", header.lower())) for header in headers)
    return tuple(w for w in words if w)


def _assign_continuation_captions(tables: list[ExtractedTable]) -> None:
    """Give each continued table without a caption the caption of its first part, in place.

    Recognise a continued table by comparing its column headers with those of the
    captioned tables at most two pages away.

    Parameters
    ----------
    tables : list of ExtractedTable
        Tables of one document.
    """
    for t in tables:
        if t.caption and not t.caption.startswith(SYNTHETIC_CAPTION_PREFIX):
            continue
        if not t.headers or len(t.headers) < 2:
            continue

        t_key = _header_key(t.headers)
        if not t_key:
            continue

        # Search for a captioned table with matching headers
        for other in tables:
            if other is t:
                continue
            if not other.caption or other.caption.startswith(SYNTHETIC_CAPTION_PREFIX):
                continue
            if abs(other.page_num - t.page_num) > 2:
                continue

            if t_key == _header_key(other.headers):
                t.caption = f"{other.caption} (continued)"
                logger.debug(
                    "Assigned continuation caption on page %d from page %d: '%s'",
                    t.page_num, other.page_num, t.caption[:60],
                )
                break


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
