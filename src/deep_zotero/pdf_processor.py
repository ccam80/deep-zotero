"""PDF extraction via pymupdf4llm with pymupdf-layout.

pymupdf-layout MUST be imported before pymupdf4llm to activate
ML-based layout detection (tables, figures, headers, footers, OCR).
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import pymupdf.layout  # noqa: F401 — activates layout engine, MUST be before pymupdf4llm
import pymupdf4llm
import pymupdf
from pymupdf4llm.helpers.document_layout import select_ocr_function

from .models import (
    PageExtraction,
    DocumentExtraction,
    ExtractedFigure,
    ExtractedTable,
    SectionSpan,
    CONFIDENCE_SCHEME_MATCH,
    CONFIDENCE_GAP_FILL,
)
from .section_classifier import categorize_heading
from .feature_extraction.vision_extract import compute_recrop_bbox
from .feature_extraction.postprocessors.cell_cleaning import clean_cells
from .feature_extraction.captions import (
    DetectedCaption,
    _parse_caption_number,
    find_all_captions,
)
from .feature_extraction.table_crops import plan_table_crops
from .feature_extraction.sideways import (
    SidewaysRegion,
    extract_sideways_page,
    find_sideways_region,
)
from .orphan_recovery import run_recovery

if TYPE_CHECKING:
    from collections.abc import Callable, Container

    from .feature_extraction.vision_api import VisionAPI, TableVisionSpec

logger = logging.getLogger(__name__)

# We skip OCR on pages with at least this many legible hidden characters.
_MIN_TEXT_LAYER_CHARS = 100

# We treat the visible text as a stamp below this share of the page's total text area.
_MAX_STAMP_TEXT_SHARE = 0.15

# We treat a page as an image from this share of image coverage upwards.
_MIN_OCR_IMAGE_SHARE = 0.5
_OCR_DPI = 150

# We drop page text when at least this share of its words and numbers is in a vision table.
_MIN_TABLE_BOX_OVERLAP = 0.5
_MIN_TEXT_BOX_OVERLAP = 0.8
# We need this many words and numbers to recognise table text outside a table or picture box.
_MIN_TEXT_BOX_TOKENS = 4

# Pattern for filtering page identifiers from section-header boxes (e.g. "R1356")
_PAGE_ID_RE = re.compile(r"^R?\d+$")

from .feature_extraction.captions import (
    _TABLE_CAPTION_RE,
    _TABLE_CAPTION_RE_RELAXED,
    _TABLE_LABEL_ONLY_RE,
    _FIG_CAPTION_RE as _FIG_CAPTION_RE_COMP,
)
_CAP_PATTERNS = (_TABLE_CAPTION_RE, _TABLE_CAPTION_RE_RELAXED, _TABLE_LABEL_ONLY_RE)


# Prefix for synthetic captions assigned to orphan tables/figures
SYNTHETIC_CAPTION_PREFIX = "Uncaptioned "


# ---------------------------------------------------------------------------
# Deferred vision work dataclasses
# ---------------------------------------------------------------------------

@dataclass
class _CropInfo:
    """Per-table crop metadata for deferred vision resolution."""
    page_num: int
    caption_text: str
    crop_bbox: tuple[float, float, float, float]
    rotation: int = 0            # clockwise degrees by which to turn the crop
    raw_text: str | None = None  # OCR text of the crop, or None if we did not use OCR
    from_layout: bool = False    # True if we know of the table only from the layout step
    text_boxes: list["_TextBox"] = field(default_factory=list)


@dataclass
class _TextBox:
    """Place in a page's markdown of the text from one layout box."""
    start: int
    end: int
    box_class: str


@dataclass
class PendingVisionWork:
    """Collected vision specs awaiting batch API submission.

    Stored on DocumentExtraction.pending_vision by extract_document()
    when a VisionAPI is provided.  Consumed by resolve_pending_vision().
    """
    specs: list          # list[TableVisionSpec]
    crop_infos: list     # list[_CropInfo]
    pdf_path: Path

# --- Layout-artifact table detection ---
# Spaced-out header words from Elsevier article-info boxes.
# Each word requires at least one internal whitespace gap (the spaced-letter
# formatting that Elsevier uses) so plain "article" / "abstract" in a normal
# header column does NOT match.
_ARTICLE_INFO_RE = re.compile(
    r"a\s+r\s*t\s*i\s*c\s*l\s*e|i\s+n\s*f\s*o|a\s+b\s*s\s*t\s*r\s*a\s*c\s*t",
    re.IGNORECASE,
)
# TOC-like cell: "N  Section Title  PageNum"  (e.g. "2 Review of methods 907")
_TOC_LINE_RE = re.compile(r"^\d+\s+[A-Z].*\d{2,}$")
# TOC entries packed into a single cell (after newline collapse):
# "page 1 Introduction 904 . 2 Review of methods 907 . 3 ..."
# Look for 3+ occurrences of "digit(s) Title-word ... digit(s)" separated by anything.
_TOC_PACKED_RE = re.compile(r"\d+\s+[A-Z][a-z]+.*?\d{2,}")
# Multi-column TOC row: number in col 0, title in col 1, page in col 2
_TOC_MULTICOLUMN_RE = re.compile(r"^\.?\d+\.?$")
# Figure reference inside a table cell
_FIG_REF_IN_CELL_RE = re.compile(
    r"(?:Figure|Fig\.?)\s+\d+\b.*(?:diagram|block|schematic|overview|flowchart)",
    re.IGNORECASE,
)


def _tag_figure_data_tables(
    tables: "list[ExtractedTable]",
    figures: "list[ExtractedFigure]",
    *,
    overlap_threshold: float = 0.5,
) -> None:
    """Tag orphan tables that overlap significantly with a figure.

    Tables without a real caption whose bounding box overlaps a figure
    by more than ``overlap_threshold`` (fraction of table area) are
    tagged as ``"figure_data_table"`` artifacts.

    Args:
        tables: Tables to check (modified in place).
        figures: Figures to compare against.
        overlap_threshold: Minimum overlap ratio (table area fraction)
            to trigger tagging.
    """
    for t in tables:
        if t.artifact_type:
            continue
        if t.caption and not t.caption.startswith(SYNTHETIC_CAPTION_PREFIX):
            continue
        t_rect = pymupdf.Rect(t.bbox)
        t_area = t_rect.get_area()
        if t_area <= 0:
            continue
        for f in figures:
            if f.page_num != t.page_num:
                continue
            f_rect = pymupdf.Rect(f.bbox)
            overlap = t_rect & f_rect
            if not overlap.is_empty:
                overlap_ratio = overlap.get_area() / t_area
                if overlap_ratio > overlap_threshold:
                    t.artifact_type = "figure_data_table"
                    logger.info(
                        "Tagged table on page %d as figure_data_table "
                        "(%.0f%% overlap with figure)",
                        t.page_num, overlap_ratio * 100,
                    )
                    break


def _classify_artifact(table: "ExtractedTable") -> str | None:
    """Classify a table as a layout artifact or real data.

    Returns an artifact-type tag string, or None for real data tables.

    Tags:
    - ``"article_info_box"``  — Elsevier article-info / abstract header box
    - ``"table_of_contents"`` — sequential section-number + page-number rows
    - ``"diagram_as_table"``  — block diagram / figure text mis-parsed as table
    """
    header_text = " ".join(table.headers).strip()
    cell_parts = " ".join(c for row in table.rows for c in row) if table.rows else ""
    all_text = (header_text + " " + cell_parts).strip()

    # A "real" caption is one matching "Table N" patterns — spurious captions
    # (author affiliations, dates) don't protect a table from artifact detection.
    has_real_caption = bool(
        table.caption and any(p.match(table.caption) for p in _CAP_PATTERNS)
    )

    # Pattern 1: Elsevier article-info box (tables without real "Table N" captions)
    if not has_real_caption:
        if _ARTICLE_INFO_RE.search(header_text):
            return "article_info_box"

    # Pattern 2a: Table of contents — one entry per cell
    all_cells = list(table.headers) + [c for row in table.rows for c in row]
    toc_hits = sum(1 for c in all_cells if c.strip() and _TOC_LINE_RE.match(c.strip()))
    total_rows = len(table.rows) + (1 if table.headers else 0)
    if toc_hits >= 3 and toc_hits >= total_rows * 0.4:
        return "table_of_contents"

    # Pattern 2b: TOC packed into a single cell (entries joined on one line)
    if not has_real_caption:
        for c in all_cells:
            if c and len(_TOC_PACKED_RE.findall(c)) >= 3:
                return "table_of_contents"

    # Pattern 2c: Multi-column TOC (number | title | page across columns)
    if not has_real_caption and total_rows >= 2:
        mc_hits = 0
        all_rows = []
        if table.headers and len(table.headers) >= 3:
            all_rows.append(table.headers)
        all_rows.extend(table.rows)
        for row in all_rows:
            if len(row) >= 3:
                col0 = row[0].strip()
                col2 = row[-1].strip()
                if _TOC_MULTICOLUMN_RE.match(col0) and _TOC_MULTICOLUMN_RE.match(col2):
                    mc_hits += 1
        if mc_hits >= 2 and mc_hits >= total_rows * 0.4:
            return "table_of_contents"

    # Pattern 3: Block diagram / figure parsed as table — if the cell text
    # contains a figure caption ("Figure N. block diagram ..."), the table
    # is a misidentified figure regardless of fill rate.
    if not has_real_caption:
        if _FIG_REF_IN_CELL_RE.search(all_text):
            return "diagram_as_table"

    return None


def _extract_figures_for_page(
    page: "pymupdf.Page",
    page_num: int,
    page_chunk: dict,
    write_images: bool,
    images_dir: "Path | None",
    doc: "pymupdf.Document",
    all_captions: list,
) -> "list[ExtractedFigure]":
    """Detect and optionally render figures on a page."""
    from .feature_extraction.methods.figure_detection import detect_figures, render_figure

    figure_captions = [c for c in all_captions if c.caption_type == "figure"]
    figure_results = detect_figures(page, page_chunk, figure_captions) if page_chunk else []

    figures = []
    for fi, (fbbox, fcaption) in enumerate(figure_results):
        image_path = None
        if write_images and doc is not None and images_dir is not None:
            img = render_figure(doc, page_num, fbbox, Path(images_dir), fi)
            image_path = str(img) if img else None
        figures.append(ExtractedFigure(
            page_num=page_num,
            figure_index=fi,
            bbox=tuple(fbbox),
            caption=fcaption,
            image_path=Path(image_path) if image_path else None,
        ))
    return figures



def _is_hidden(span: dict) -> bool:
    """Return True if a text span is invisible to a reader.

    Parameters
    ----------
    span : dict
        Span from ``pymupdf.Page.get_texttrace``.

    Returns
    -------
    bool
        True if you cannot see the span on the page.
    """
    # Check for type 3 because PDF writers use that render mode for invisible text.
    return span["type"] == 3 or span["opacity"] == 0


def _text_areas(page: "pymupdf.Page") -> tuple[float, float]:
    """Return the areas of the visible and the invisible text on a page.

    Parameters
    ----------
    page : pymupdf.Page
        Page to measure.

    Returns
    -------
    visible, hidden : float
        Summed areas of the text spans, in square points.
    """
    visible = hidden = 0.0
    for span in page.get_texttrace():
        area = abs(pymupdf.Rect(span["bbox"]) & page.rect)
        if _is_hidden(span):
            hidden += area
        else:
            visible += area
    return visible, hidden


def _is_text_hidden(page: "pymupdf.Page") -> bool:
    """Return True if nearly all the text on a page is invisible.

    Parameters
    ----------
    page : pymupdf.Page
        Page to inspect.

    Returns
    -------
    bool
        True if you can see only a stamp's worth of the page's text.
    """
    visible, hidden = _text_areas(page)
    return hidden > 0 and visible < _MAX_STAMP_TEXT_SHARE * (hidden + visible)


def _has_text_layer(page: "pymupdf.Page") -> bool:
    """Return True if you can use a page's hidden text instead of OCR.

    Parameters
    ----------
    page : pymupdf.Page
        Page to inspect.

    Returns
    -------
    bool
        True if the page has at least ``_MIN_TEXT_LAYER_CHARS`` legible hidden characters.
    """
    legible = sum(
        1
        for span in page.get_texttrace()
        if _is_hidden(span)
        for char in span["chars"]
        if char[0] != 0xFFFD and not chr(char[0]).isspace()
    )
    return legible >= _MIN_TEXT_LAYER_CHARS


def _is_image_page(page: "pymupdf.Page") -> bool:
    """Return True if at least ``_MIN_OCR_IMAGE_SHARE`` of a page is covered by images."""
    images = pymupdf.Rect()
    for image in page.get_image_info():
        images |= pymupdf.Rect(image["bbox"]) & page.rect
    return not images.is_empty and abs(images) >= _MIN_OCR_IMAGE_SHARE * abs(page.rect)


def _find_unread_pages(doc: "pymupdf.Document") -> list[int]:
    """Return the image pages on which you can read only stamps repeated across pages.

    Parameters
    ----------
    doc : pymupdf.Document
        Document to search.

    Returns
    -------
    list of int
        Zero-based numbers of the pages that you need OCR to read.
    """
    unread = [
        page.number for page in doc if _is_image_page(page) and not _has_text_layer(page)
    ]
    if not unread:
        return []

    visible = [
        {
            "".join(chr(char[0]) for char in span["chars"]).strip()
            for span in page.get_texttrace()
            if not _is_hidden(span)
        }
        for page in doc
    ]
    # Drop text without letters so that we ignore page numbers when we look for repeats.
    visible = [{t for t in texts if re.search(r"[^\W\d_]", t)} for texts in visible]
    n_pages = Counter(text for texts in visible for text in texts)
    return [i for i in unread if all(n_pages[text] > 1 for text in visible[i])]


def _ocr_unless_text_layer(
    run_ocr: "Callable | None", skip: "Container[int]", ocr_pages: set[int]
) -> "Callable | None":
    """Return an OCR callback that skips pages with a text layer.

    Parameters
    ----------
    run_ocr : callable or None
        OCR callback selected by pymupdf4llm, or None if no OCR engine is installed.
    skip : container of int
        Zero-based numbers of further pages to skip.
    ocr_pages : set of int
        Set to which the callback adds the zero-based number of each page it reads.

    Returns
    -------
    callable or None
        Callback for the ``ocr_function`` argument of ``pymupdf4llm.to_markdown``,
        or None if no OCR engine is installed.
    """
    if run_ocr is None:
        return None

    def ocr_page(page, **kwargs):
        if page.number not in skip and not _has_text_layer(page):
            run_ocr(page, **kwargs)
            ocr_pages.add(page.number)

    return ocr_page


def _find_page_captions(
    page: "pymupdf.Page", chunk: dict, region: SidewaysRegion | None, from_ocr: bool
) -> list[DetectedCaption]:
    """Return the captions on a page that are outside its sideways region.

    Parameters
    ----------
    page : pymupdf.Page
        Page to search, with any OCR text.
    chunk : dict
        pymupdf4llm chunk of the page.
    region : SidewaysRegion or None
        Sideways region of the page.
    from_ocr : bool
        True if you read the page's text with OCR.

    Returns
    -------
    list of DetectedCaption
        Captions, from the top of the page down.
    """
    caption_boxes = [
        box["bbox"] for box in chunk.get("page_boxes", []) if box.get("class") == "caption"
    ]
    captions = find_all_captions(page, caption_boxes=caption_boxes, from_ocr=from_ocr)
    if region is None:
        return captions
    # Ignore captions read from stray characters in the hidden text of a sideways region.
    return [c for c in captions if not _has_center_in(c.bbox, region.bbox)]


def _collect_crops(
    page: "pymupdf.Page",
    chunk: dict,
    captions: list[DetectedCaption],
    region: SidewaysRegion | None,
    from_ocr: bool,
) -> list[_CropInfo]:
    """Return the parts of a page to send for table extraction.

    Parameters
    ----------
    page : pymupdf.Page
        Page to crop, with any OCR text.
    chunk : dict
        pymupdf4llm chunk of the page.
    captions : list of DetectedCaption
        Captions from `_find_page_captions`.
    region : SidewaysRegion or None
        Sideways region of the page.
    from_ocr : bool
        True if you read the page's text with OCR.

    Returns
    -------
    list of _CropInfo
        Crops, with the sideways region last.
    """
    pnum = chunk["metadata"]["page_number"]
    upright = chunk
    if region is not None:
        boxes = [b for b in chunk["page_boxes"] if not _has_center_in(b["bbox"], region.bbox)]
        upright = {**chunk, "page_boxes": boxes}

    crops = [
        _CropInfo(
            page_num=pnum,
            caption_text=crop.caption,
            crop_bbox=crop.bbox,
            # Keep the OCR text here because we cannot read it from the PDF file later.
            raw_text=page.get_text("text", clip=pymupdf.Rect(crop.bbox)) if from_ocr else None,
            text_boxes=_text_boxes_in_crop(chunk, crop.bbox),
            from_layout=crop.from_layout,
        )
        for crop in plan_table_crops(page.rect, captions, upright, from_ocr)
    ]
    if region is not None:
        crops.append(_CropInfo(
            page_num=pnum,
            caption_text="",
            crop_bbox=region.bbox,
            rotation=region.rotation,
            raw_text=chunk["text"],
            text_boxes=_text_boxes_in_crop(chunk, region.bbox),
        ))
    return crops


def _find_sideways_pages(
    doc: "pymupdf.Document", run_ocr: "Callable | None", language: str
) -> dict[int, SidewaysRegion]:
    """Find the scanned pages whose content is printed sideways.

    Parameters
    ----------
    doc : pymupdf.Document
        Document to search.
    run_ocr : callable or None
        OCR callback selected by pymupdf4llm, or None if no OCR engine is installed.
    language : str
        Tesseract language code.

    Returns
    -------
    dict of int to SidewaysRegion
        Sideways region of each such page, by zero-based page number.
    """
    if run_ocr is None:
        return {}
    regions = {}
    for page in doc:
        if not _is_image_page(page):
            continue
        visible = [
            pymupdf.Rect(span["bbox"])
            for span in page.get_texttrace()
            if not _is_hidden(span)
        ]
        region = find_sideways_region(page, visible, run_ocr, language)
        if region is not None:
            regions[page.number] = region
    return regions


def _restore_hidden_pages(
    doc: "pymupdf.Document", page_chunks: list[dict], kwargs: dict
) -> None:
    """Re-extract, in place, the pages on which nearly all the text is invisible.

    Parameters
    ----------
    doc : pymupdf.Document
        Document used to extract ``page_chunks``.
    page_chunks : list of dict
        One pymupdf4llm chunk per page, in page order.
    kwargs : dict
        Arguments used to extract ``page_chunks``.
    """
    run_ocr = kwargs["ocr_function"]
    if run_ocr is not None:
        # Run OCR here because pymupdf4llm does not run it on every page that needs it.
        for i in _find_unread_pages(doc):
            run_ocr(doc[i], dpi=_OCR_DPI, language=kwargs["ocr_language"])

    hidden = [i for i, page in enumerate(doc) if _is_text_hidden(page)]
    if not hidden:
        return

    # Skip OCR because we have already added its text to the document.
    restored = pymupdf4llm.to_markdown(
        doc, **{**kwargs, "pages": hidden, "use_ocr": False, "invisible_text": "KEEP"}
    )
    for i, chunk in zip(hidden, restored, strict=True):
        page_chunks[i] = chunk


def _restore_blank_pages(pdf_path: Path, page_chunks: list[dict], kwargs: dict) -> None:
    """Re-extract, in place, the blank pages that have header or footer boxes.

    Parameters
    ----------
    pdf_path : Path
        PDF to extract.
    page_chunks : list of dict
        One pymupdf4llm chunk per page, in page order.
    kwargs : dict
        Arguments used to extract ``page_chunks``.
    """
    blank = [
        i for i, chunk in enumerate(page_chunks)
        if not chunk.get("text", "").strip()
        and any(b.get("class") in ("page-header", "page-footer")
                for b in chunk.get("page_boxes", []))
    ]
    if not blank:
        return

    # We keep headers and footers here because they are the only text on these pages.
    restored = pymupdf4llm.to_markdown(
        str(pdf_path), **{**kwargs, "pages": blank, "header": True, "footer": True}
    )
    for i, chunk in zip(blank, restored, strict=True):
        page_chunks[i] = chunk


def extract_document(
    pdf_path: Path | str,
    *,
    write_images: bool = False,
    images_dir: Path | str | None = None,
    ocr_language: str = "eng",
    vision_api: "VisionAPI | None" = None,
) -> DocumentExtraction:
    """Extract a PDF document using pymupdf4llm with layout detection."""
    pdf_path = Path(pdf_path)

    kwargs: dict = dict(
        page_chunks=True,
        write_images=False,
        header=False,
        footer=False,
        show_progress=False,
        ocr_language=ocr_language,
    )
    run_ocr = select_ocr_function()
    ocr_pages: set[int] = set()

    with pymupdf.open(str(pdf_path)) as source:
        sideways = _find_sideways_pages(source, run_ocr, ocr_language)
        kwargs["ocr_function"] = _ocr_unless_text_layer(run_ocr, sideways, ocr_pages)
        page_chunks: list[dict] = pymupdf4llm.to_markdown(source, **kwargs)
        _restore_hidden_pages(source, page_chunks, kwargs)

        # Keep text that looks like a header because we have already set the real one aside.
        upright_kwargs = {
            **kwargs, "header": True, "footer": True, "use_ocr": False, "invisible_text": "KEEP",
        }
        for i, region in sideways.items():
            page_chunks[i].update(extract_sideways_page(
                source[i], region, run_ocr, ocr_language,
                lambda doc: pymupdf4llm.to_markdown(doc, **upright_kwargs),
            ))

        _restore_blank_pages(pdf_path, page_chunks, kwargs)

        # Search this copy of the document because we add the OCR text only to this one.
        page_captions = [
            _find_page_captions(source[i], chunk, sideways.get(i), i in ocr_pages)
            for i, chunk in enumerate(page_chunks)
        ]
        page_crops = [
            _collect_crops(source[i], chunk, page_captions[i], sideways.get(i), i in ocr_pages)
            for i, chunk in enumerate(page_chunks)
        ]

    # Build pages and full markdown
    pages: list[PageExtraction] = []
    md_parts: list[str] = []
    char_offset = 0

    for chunk in page_chunks:
        md = chunk.get("text", "")
        page_num = chunk.get("metadata", {}).get("page_number", 1)
        page_boxes = chunk.get("page_boxes", [])
        tables_on_page = sum(1 for b in page_boxes if b.get("class") == "table")
        images_on_page = sum(1 for b in page_boxes if b.get("class") == "picture")

        pages.append(PageExtraction(
            page_num=page_num,
            markdown=md,
            char_start=char_offset,
            tables_on_page=tables_on_page,
            images_on_page=images_on_page,
        ))
        md_parts.append(md)
        char_offset += len(md) + 1  # +1 for join newline

    full_markdown = "\n".join(md_parts)

    # --- Ligature normalization (all text) ---
    full_markdown = _normalize_ligatures(full_markdown)
    for p in pages:
        p.markdown = _normalize_ligatures(p.markdown)

    # Detect sections using toc_items or section-header page_boxes
    sections = _detect_sections(page_chunks, full_markdown, pages)

    # --- STRUCTURED EXTRACTION (use native PyMuPDF) ---
    doc = pymupdf.open(str(pdf_path))

    # --- Abstract detection ---
    # If no section is labelled "abstract", check first pages for abstract text
    has_abstract = any(s.label == "abstract" for s in sections)
    if not has_abstract and pages:
        abstract_span = _detect_abstract(pages, full_markdown, doc, sections)
        if abstract_span:
            sections = _insert_abstract(sections, abstract_span)

    figures: list[ExtractedFigure] = []
    fig_idx = 0

    # Per-page data collected for batch vision extraction
    crop_infos: list[_CropInfo] = []

    for chunk in page_chunks:
        pnum = chunk.get("metadata", {}).get("page_number", 1)
        page = doc[pnum - 1]

        page_label = None
        if sections and pages:
            from .section_classifier import assign_section
            for p in pages:
                if p.page_num == pnum:
                    page_label = assign_section(p.char_start, sections)
                    break

        all_captions_on_page = page_captions[pnum - 1]
        # Skip these pages because the layout step can mistake a reference list for a table.
        is_sideways = pnum - 1 in sideways
        if page_label == "references" and not all_captions_on_page and not is_sideways:
            continue

        page_figs = _extract_figures_for_page(
            page, pnum, chunk, write_images, images_dir, doc,
            all_captions=all_captions_on_page,
        )
        for f in page_figs:
            f.figure_index = fig_idx
            figures.append(f)
            fig_idx += 1

        if vision_api is not None:
            crop_infos.extend(page_crops[pnum - 1])

    # --- Vision spec collection (deferred — actual API call in resolve_pending_vision) ---
    tables: list[ExtractedTable] = []
    pending: PendingVisionWork | None = None

    if crop_infos:
        specs = [
            _vision_spec(
                doc, pdf_path, info, f"p{info.page_num}_t{seq_idx}", info.crop_bbox,
            )
            for seq_idx, info in enumerate(crop_infos)
        ]
        pending = PendingVisionWork(specs=specs, crop_infos=crop_infos, pdf_path=pdf_path)

    # --- Figure post-processing (independent of tables) ---
    for f in figures:
        f.caption = _normalize_ligatures(f.caption)

    # Orphan recovery: match floating captions to captionless figures
    run_recovery(doc, figures, tables, page_chunks)

    figures = [f for f in figures if f.caption is not None]

    # Compute stats (needs open doc, but not tables)
    stats = _compute_stats(pages, page_chunks, doc)

    if pending is not None:
        # Vision requested: defer table construction, post-processing,
        # completeness, and synthetic captions to resolve_pending_vision().
        doc.close()
        return DocumentExtraction(
            pages=pages,
            full_markdown=full_markdown,
            sections=sections,
            tables=[],
            figures=figures,
            stats=stats,
            quality_grade="",
            completeness=None,
            vision_details=None,
            pending_vision=pending,
        )

    # No vision: compute completeness with empty tables and finalize.
    completeness = _compute_completeness(doc, pages, sections, tables, figures, stats)
    doc.close()

    for f in figures:
        if not f.caption:
            f.caption = f"{SYNTHETIC_CAPTION_PREFIX}figure on page {f.page_num}"

    return DocumentExtraction(
        pages=pages,
        full_markdown=full_markdown,
        sections=sections,
        tables=tables,
        figures=figures,
        stats=stats,
        quality_grade=completeness.grade,
        completeness=completeness,
        vision_details=None,
    )


# ---------------------------------------------------------------------------
# Batch vision resolution
# ---------------------------------------------------------------------------


def _vision_spec(
    doc: "pymupdf.Document",
    pdf_path: Path,
    crop_info: _CropInfo,
    table_id: str,
    bbox: tuple[float, float, float, float],
) -> "TableVisionSpec":
    """Return the vision request for one crop of a table.

    Parameters
    ----------
    doc : pymupdf.Document
        Open document that contains the table.
    pdf_path : Path
        Path of the document.
    crop_info : _CropInfo
        Table to extract.
    table_id : str
        Identifier for the request.
    bbox : tuple of float
        Crop to send, in page coordinates.

    Returns
    -------
    TableVisionSpec
        Request for the vision API.
    """
    from .feature_extraction.vision_api import TableVisionSpec

    raw_text = crop_info.raw_text
    if raw_text is None:
        raw_text = doc[crop_info.page_num - 1].get_text("text", clip=pymupdf.Rect(bbox))
    return TableVisionSpec(
        table_id=table_id,
        pdf_path=pdf_path,
        page_num=crop_info.page_num,
        bbox=bbox,
        raw_text=raw_text,
        caption=crop_info.caption_text,
        garbled=False,
        rotation=crop_info.rotation,
        from_ocr=crop_info.raw_text is not None,
    )


def _has_center_in(
    box: tuple[float, float, float, float], region: tuple[float, float, float, float]
) -> bool:
    """Return True if the center of a box is inside a region."""
    x0, y0, x1, y1 = box
    return pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2) in pymupdf.Rect(region)


def _text_boxes_in_crop(
    chunk: dict, crop_bbox: tuple[float, float, float, float]
) -> list[_TextBox]:
    """Return the layout boxes centered in a crop, in the order of the page's text.

    Parameters
    ----------
    chunk : dict
        pymupdf4llm chunk of the page.
    crop_bbox : tuple of float
        Crop in page coordinates.

    Returns
    -------
    list of _TextBox
        Boxes that have text, with offsets into the ligature-normalized page text.
    """
    text = chunk.get("text", "")
    boxes = []
    for box in chunk.get("page_boxes", []):
        pos = box.get("pos")
        if not pos or not text[pos[0]:pos[1]].strip():
            continue
        if _has_center_in(box["bbox"], crop_bbox):
            start, end = (len(_normalize_ligatures(text[:p]) or "") for p in pos)
            boxes.append(_TextBox(start, end, box.get("class", "")))
    return sorted(boxes, key=lambda b: b.start)


def _text_tokens(text: str) -> Counter:
    """Count the numbers and the words of two or more letters in markdown text."""
    text = re.sub(r"<!--.*?-->|</?\w+>", " ", text, flags=re.DOTALL)
    return Counter(re.findall(r"\d+|[^\W\d_]{2,}", text.lower()))


def _overlap(tokens: Counter, reference: Counter) -> float:
    """Return the share of `tokens` that is also in `reference`, or 0 if there are none."""
    return (tokens & reference).total() / tokens.total() if tokens else 0.0


def _find_table_text(
    markdown: str, boxes: list[_TextBox], table: ExtractedTable
) -> list[_TextBox]:
    """Find the page text that repeats a table extracted by vision.

    Compare words and numbers, so that you keep any text missing from the vision table.

    Parameters
    ----------
    markdown : str
        Text of the page.
    boxes : list of _TextBox
        Layout boxes in the table's crop, in the order of the page's text.
    table : ExtractedTable
        Table extracted from the crop.

    Returns
    -------
    list of _TextBox
        Boxes with the table and its caption, or an empty list if the table is in none of them.
    """
    cells = [*table.headers, *(cell for row in table.rows for cell in row), table.footnotes]
    table_tokens = _text_tokens(" ".join(cells))
    caption_tokens = _text_tokens(table.caption or "")

    captions: list[_TextBox] = []
    bodies: list[_TextBox] = []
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
    ext: DocumentExtraction, crop_infos: list[_CropInfo], tables: list[ExtractedTable]
) -> None:
    """Replace, in place, the page text of each vision table with the table's caption.

    Parameters
    ----------
    ext : DocumentExtraction
        Extraction whose pages, full text and sections to update.
    crop_infos : list of _CropInfo
        Crops from which the tables were extracted.
    tables : list of ExtractedTable
        Tables extracted by vision.
    """
    pages = {p.page_num: p for p in ext.pages}
    boxes = {(info.page_num, tuple(info.crop_bbox)): info.text_boxes for info in crop_infos}

    # Collect each edit as (start, end, replacement) with offsets into the full text.
    edits: dict[tuple[int, int], str] = {}
    for table in tables:
        page = pages[table.page_num]
        found = _find_table_text(
            page.markdown, boxes.get((table.page_num, tuple(table.bbox)), []), table,
        )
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


def resolve_pending_vision(
    extractions: dict[str, DocumentExtraction],
    vision_api: "VisionAPI",
) -> None:
    """Batch all pending vision specs across documents into a single API call.

    Mutates each DocumentExtraction in-place: populates tables, vision_details,
    completeness, and quality_grade.

    Call this after extracting all documents with ``extract_document(...,
    vision_api=api)`` so that every table across every paper is submitted in
    one Anthropic Batch API request (plus one re-crop batch if needed, plus
    one full-page resend batch for incomplete/unparsable/empty responses).

    Args:
        extractions: Mapping of doc_key -> DocumentExtraction with
            ``pending_vision`` set by ``extract_document()``.
        vision_api: VisionAPI instance.
    """
    # --- Collect all specs across all documents ---
    all_specs: list[TableVisionSpec] = []
    mapping: list[tuple[str, int]] = []  # (doc_key, local_index)

    for doc_key, ext in extractions.items():
        pending: PendingVisionWork | None = ext.pending_vision  # type: ignore[assignment]
        if pending is None or not pending.specs:
            continue
        for i, spec in enumerate(pending.specs):
            # Make table_id globally unique for the batch
            spec.table_id = f"{doc_key}__{spec.table_id}"
            all_specs.append(spec)
            mapping.append((doc_key, i))

    if not all_specs:
        # No tables anywhere — still finalize each document
        for _doc_key, ext in extractions.items():
            if ext.pending_vision is not None:
                _finalize_document_no_tables(ext)
        return

    import time as _time

    n_docs = len({dk for dk, _ in mapping})
    logger.info(
        "Vision wave 1/3: submitting %d tables across %d documents "
        "(est. 10-30min for batch processing)",
        len(all_specs), n_docs,
    )

    # --- Single batch call for all tables ---
    _w1_start = _time.perf_counter()
    all_responses = vision_api.extract_tables_batch(all_specs)
    _w1_elapsed = _time.perf_counter() - _w1_start
    n_parse_ok = sum(1 for r in all_responses if r.parse_success)
    logger.info(
        "Vision wave 1/3 complete: %d/%d parsed OK in %.1fmin",
        n_parse_ok, len(all_responses), _w1_elapsed / 60,
    )

    # Distribute responses back to per-document lists
    per_doc_responses: dict[str, list] = defaultdict(list)
    for (doc_key, _local_idx), resp in zip(mapping, all_responses):
        per_doc_responses[doc_key].append(resp)

    # --- Batch 2: recrop + full-page combined ---
    # After batch 1, two disjoint sets need a second attempt:
    #   Recrops:   model parsed OK but requests a tighter crop
    #   Full-page: parse failure, incomplete w/o recrop coords, or parsed-but-empty
    # These are disjoint (recrop requires parse_success=True) so they share one batch.
    b2_specs: list[TableVisionSpec] = []
    b2_mapping: list[tuple[str, int, str]] = []  # (doc_key, local_index, "recrop"|"fullpage")

    for doc_key, ext in extractions.items():
        pending = ext.pending_vision  # type: ignore[assignment]
        if pending is None or not pending.specs:
            continue
        responses = per_doc_responses.get(doc_key, [])
        if not responses:
            continue

        doc = pymupdf.open(str(pending.pdf_path))
        try:
            for local_idx, resp in enumerate(responses):
                if not resp.is_table:
                    continue
                crop_info = pending.crop_infos[local_idx]
                page = doc[crop_info.page_num - 1]

                # Recrop: parsed OK, model says crop needs adjustment
                if resp.recrop_needed and resp.recrop_bbox_pct is not None:
                    new_bbox = compute_recrop_bbox(
                        crop_info.crop_bbox, resp.recrop_bbox_pct, crop_info.rotation,
                    )
                    b2_specs.append(_vision_spec(
                        doc, pending.pdf_path, crop_info,
                        f"{doc_key}__recrop_p{crop_info.page_num}_t{local_idx}", new_bbox,
                    ))
                    b2_mapping.append((doc_key, local_idx, "recrop"))
                    continue

                # Retry a layout crop only when we could not parse the response.
                if crop_info.from_layout and resp.parse_success:
                    continue

                # Full-page triggers (disjoint from recrop):
                needs_fullpage = False
                if resp.is_incomplete and not resp.recrop_needed:
                    needs_fullpage = True
                elif resp.parse_success and not resp.headers and not resp.rows:
                    needs_fullpage = True
                elif not resp.parse_success:
                    needs_fullpage = True

                if needs_fullpage:
                    # Resend a layout crop as it is, because without a caption the model
                    # could transcribe a different table from the full page.
                    rect = page.rect
                    bbox = (rect.x0, rect.y0, rect.x1, rect.y1)
                    b2_specs.append(_vision_spec(
                        doc, pending.pdf_path, crop_info,
                        f"{doc_key}__fullpage_p{crop_info.page_num}_t{local_idx}",
                        crop_info.crop_bbox if crop_info.from_layout else bbox,
                    ))
                    b2_mapping.append((doc_key, local_idx, "fullpage"))
        finally:
            doc.close()

    per_doc_recrop: dict[str, dict[int, object]] = defaultdict(dict)
    per_doc_fullpage: dict[str, dict[int, object]] = defaultdict(dict)
    if b2_specs:
        n_recrop = sum(1 for _, _, k in b2_mapping if k == "recrop")
        n_fullpage = len(b2_specs) - n_recrop
        logger.info(
            "Vision wave 2/3: %d tables (%d recrop + %d full-page) "
            "(est. 10-30min for batch processing)",
            len(b2_specs), n_recrop, n_fullpage,
        )
        _w2_start = _time.perf_counter()
        b2_responses = vision_api.extract_tables_batch(b2_specs)
        _w2_elapsed = _time.perf_counter() - _w2_start
        logger.info(
            "Vision wave 2/3 complete in %.1fmin", _w2_elapsed / 60,
        )
        for (doc_key, local_idx, kind), resp in zip(b2_mapping, b2_responses):
            if kind == "recrop":
                per_doc_recrop[doc_key][local_idx] = resp
            else:
                per_doc_fullpage[doc_key][local_idx] = resp

    # --- Batch 3: failed-recrop follow-up (rare) ---
    # If any recrop came back broken (still incomplete, parse failure, or empty),
    # fall back to full-page for those tables only.
    b3_specs: list[TableVisionSpec] = []
    b3_mapping: list[tuple[str, int]] = []

    for doc_key, recrop_dict in per_doc_recrop.items():
        pending = extractions[doc_key].pending_vision  # type: ignore[assignment]
        if pending is None:
            continue
        need_followup: list[tuple[int, object]] = []
        for local_idx, rc_resp in recrop_dict.items():
            if pending.crop_infos[local_idx].from_layout:
                continue
            if rc_resp.parse_success and not rc_resp.is_incomplete and (rc_resp.headers or rc_resp.rows):
                continue
            need_followup.append((local_idx, rc_resp))

        if not need_followup:
            continue

        doc = pymupdf.open(str(pending.pdf_path))
        try:
            for local_idx, _rc_resp in need_followup:
                crop_info = pending.crop_infos[local_idx]
                page = doc[crop_info.page_num - 1]
                rect = page.rect
                b3_specs.append(_vision_spec(
                    doc, pending.pdf_path, crop_info,
                    f"{doc_key}__fullpage_p{crop_info.page_num}_t{local_idx}",
                    (rect.x0, rect.y0, rect.x1, rect.y1),
                ))
                b3_mapping.append((doc_key, local_idx))
        finally:
            doc.close()

    if b3_specs:
        logger.info(
            "Vision wave 3/3 (failed-recrop follow-up): %d tables "
            "(est. 10-30min for batch processing)",
            len(b3_specs),
        )
        _w3_start = _time.perf_counter()
        b3_responses = vision_api.extract_tables_batch(b3_specs)
        n_recovered = 0
        for (doc_key, local_idx), resp in zip(b3_mapping, b3_responses):
            per_doc_fullpage[doc_key][local_idx] = resp
            if resp.parse_success and (resp.headers or resp.rows):
                n_recovered += 1
        _w3_elapsed = _time.perf_counter() - _w3_start
        logger.info(
            "Vision wave 3/3 complete in %.1fmin: recovered %d/%d failed recrops",
            _w3_elapsed / 60, n_recovered, len(b3_specs),
        )

    # --- Build tables and finalize each document ---
    for doc_key, ext in extractions.items():
        pending = ext.pending_vision  # type: ignore[assignment]
        if pending is None:
            continue
        if not pending.specs:
            _finalize_document_no_tables(ext)
            continue

        responses = per_doc_responses.get(doc_key, [])
        recrop_for_doc = per_doc_recrop.get(doc_key, {})
        fullpage_for_doc = per_doc_fullpage.get(doc_key, {})
        tables, vision_details = _build_tables_from_responses(
            responses, pending.crop_infos, recrop_for_doc,
            fullpage_responses=fullpage_for_doc,
        )

        # --- Post-process tables (needs doc re-opened) ---
        doc = pymupdf.open(str(pending.pdf_path))
        try:
            if tables:
                # Skip sideways tables, which have the running head above them, and layout
                # tables, whose titles we include in their crops.
                skip = {
                    (c.page_num, tuple(c.crop_bbox))
                    for c in pending.crop_infos if c.rotation or c.from_layout
                }
                _assign_heading_captions(
                    doc, [t for t in tables if (t.page_num, t.bbox) not in skip],
                )
                _assign_continuation_captions(tables)
                for t in tables:
                    t.caption = _normalize_ligatures(t.caption)
                for t in tables:
                    t.artifact_type = _classify_artifact(t)
                    if t.artifact_type:
                        logger.info(
                            "Tagged table on page %d as artifact: %s",
                            t.page_num, t.artifact_type,
                        )

                # Figure-table overlap detection
                # Leave out layout tables because the layout step has separate boxes for pictures.
                from_layout = {
                    (c.page_num, tuple(c.crop_bbox)) for c in pending.crop_infos if c.from_layout
                }
                _tag_figure_data_tables(
                    [t for t in tables if (t.page_num, t.bbox) not in from_layout], ext.figures,
                )

                tables = [t for t in tables if not t.artifact_type]

            # Orphan recovery for figures (cross-page caption matching)
            # page_chunks not available here; pass empty list — recovery
            # still works via caption scanning on the open doc.
            run_recovery(doc, ext.figures, tables, [])

            _drop_table_text(ext, pending.crop_infos, tables)

            completeness = _compute_completeness(
                doc, ext.pages, ext.sections, tables, ext.figures, ext.stats,
            )
        finally:
            doc.close()

        # Synthetic captions
        for t in tables:
            if not t.caption:
                t.caption = f"{SYNTHETIC_CAPTION_PREFIX}table on page {t.page_num}"
        for f in ext.figures:
            if not f.caption:
                f.caption = f"{SYNTHETIC_CAPTION_PREFIX}figure on page {f.page_num}"

        # Update extraction in-place
        ext.tables = tables
        ext.vision_details = vision_details if vision_details else None
        ext.completeness = completeness
        ext.quality_grade = completeness.grade
        ext.pending_vision = None


def _finalize_document_no_tables(ext: DocumentExtraction) -> None:
    """Finalize a document that had vision requested but no table specs."""
    pending: PendingVisionWork = ext.pending_vision  # type: ignore[assignment]
    doc = pymupdf.open(str(pending.pdf_path))
    try:
        completeness = _compute_completeness(
            doc, ext.pages, ext.sections, ext.tables, ext.figures, ext.stats,
        )
    finally:
        doc.close()

    for f in ext.figures:
        if not f.caption:
            f.caption = f"{SYNTHETIC_CAPTION_PREFIX}figure on page {f.page_num}"

    ext.completeness = completeness
    ext.quality_grade = completeness.grade
    ext.pending_vision = None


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


def _build_tables_from_responses(
    responses: list,
    crop_infos: list[_CropInfo],
    recrop_responses: dict[int, object],
    fullpage_responses: dict[int, object] | None = None,
) -> tuple[list[ExtractedTable], list[dict]]:
    """Convert vision API responses into ExtractedTable objects and detail dicts.

    Args:
        recrop_responses: Re-crop batch results keyed by local index.
        fullpage_responses: Full-page retry results keyed by local index.
            Populated when the effective response was degenerate (empty,
            incomplete without recrop coords, or parse failure).
    """
    tables: list[ExtractedTable] = []
    vision_details: list[dict] = []
    from_fullpage: list[bool] = []
    _fullpage = fullpage_responses or {}

    for i, (orig_resp, crop_info) in enumerate(zip(responses, crop_infos)):
        resp = orig_resp  # may be overridden by recrop or fullpage
        recropped = False
        recrop_bbox_pct_used: list[float] | None = None
        fullpage_attempted = i in _fullpage

        if i in recrop_responses:
            recrop_resp = recrop_responses[i]
            # Only override if the recrop actually parsed — a failed recrop
            # should fall back to the (valid but incomplete) initial response.
            if (
                not recrop_resp.is_incomplete
                and recrop_resp.parse_success
                and recrop_resp.is_table
            ):
                recrop_bbox_pct_used = orig_resp.recrop_bbox_pct
                resp = recrop_resp
                recropped = True

        # Full-page override: applied after recrop, only if the result has content
        fullpage_parse_success: bool | None = None
        if fullpage_attempted:
            fp_resp = _fullpage[i]
            fullpage_parse_success = fp_resp.parse_success
            if fp_resp.parse_success and (fp_resp.headers or fp_resp.rows):
                resp = fp_resp

        detail = {
            "text_layer_caption": crop_info.caption_text,
            "vision_caption": resp.caption,
            "page_num": crop_info.page_num,
            "crop_bbox": list(crop_info.crop_bbox),
            "recropped": recropped,
            "recrop_bbox_pct": recrop_bbox_pct_used,
            "parse_success": resp.parse_success,
            "is_table": resp.is_table,
            "is_incomplete": resp.is_incomplete,
            "incomplete_reason": resp.incomplete_reason,
            "recrop_needed": orig_resp.recrop_needed,
            "raw_response": resp.raw_response,
            "headers": resp.headers,
            "rows": resp.rows,
            "footnotes": resp.footnotes,
            "table_label": resp.table_label,
            "fullpage_attempted": fullpage_attempted,
            "fullpage_parse_success": fullpage_parse_success,
        }
        vision_details.append(detail)

        if not resp.is_table:
            logger.info(
                "Page %d: no table in the crop for %r",
                crop_info.page_num, crop_info.caption_text[:80],
            )
            continue
        if not resp.parse_success or not (resp.headers or resp.rows):
            logger.warning(
                "Page %d: no table read from the crop for %r",
                crop_info.page_num, crop_info.caption_text[:80],
            )
            continue

        cleaned_headers, cleaned_rows = clean_cells(resp.headers, resp.rows)
        caption_text = resp.caption or crop_info.caption_text
        # Use the caption from the page's text when the model leaves out the table number.
        if _parse_caption_number(crop_info.caption_text) and not _parse_caption_number(caption_text):
            caption_text = crop_info.caption_text

        from_fullpage.append(resp is _fullpage.get(i))
        tables.append(ExtractedTable(
            page_num=crop_info.page_num,
            table_index=0,
            bbox=tuple(crop_info.crop_bbox),
            headers=cleaned_headers,
            rows=cleaned_rows,
            caption=caption_text,
            caption_position="above",
            footnotes=resp.footnotes,
            extraction_strategy="vision",
        ))

    tables = _drop_repeated_tables(tables, from_fullpage)
    table_idx_per_page: dict[int, int] = defaultdict(int)
    for t in tables:
        t.table_index = table_idx_per_page[t.page_num]
        table_idx_per_page[t.page_num] += 1

    return tables, vision_details


# ---------------------------------------------------------------------------
# Section detection
# ---------------------------------------------------------------------------

def _strip_md_formatting(text: str) -> str:
    """Strip markdown formatting characters (#, *, _, parens, leading numbers/dots)."""
    text = re.sub(r"^#+\s*", "", text)
    text = text.replace("**", "").replace("*", "").replace("_", "")
    # Remove leading section numbers like "1.", "2.1.", "3.2.1."
    text = re.sub(r"^\d+(\.\d+)*\.?\s*", "", text)
    # Remove surrounding parens and extra whitespace
    text = re.sub(r"\(\s*([a-z])\s*\)", "", text)
    return text.strip()


def _detect_sections(
    page_chunks: list[dict],
    full_markdown: str,
    pages: list[PageExtraction],
) -> list[SectionSpan]:
    """Detect sections using toc_items (preferred) or section-header page_boxes (fallback)."""
    total_len = len(full_markdown)
    if total_len == 0:
        return []

    # Strategy 1: Use toc_items if available
    toc_entries = []
    for chunk in page_chunks:
        for item in chunk.get("toc_items", []):
            toc_entries.append(item)

    if toc_entries:
        return _sections_from_toc(toc_entries, page_chunks, full_markdown, pages)

    # Strategy 2: Fall back to section-header page_boxes
    return _sections_from_header_boxes(page_chunks, full_markdown, pages)


def _sections_from_toc(
    toc_entries: list[list],
    page_chunks: list[dict],
    full_markdown: str,
    pages: list[PageExtraction],
) -> list[SectionSpan]:
    """Build sections from PDF table-of-contents entries matched to section-header boxes."""
    total_len = len(full_markdown)

    # Build page-indexed section-header box lookup
    header_boxes_by_page: dict[int, list[dict]] = {}
    for chunk in page_chunks:
        page_num = chunk.get("metadata", {}).get("page_number", 1)
        text = chunk.get("text", "")
        for box in chunk.get("page_boxes", []):
            if box.get("class") == "section-header":
                pos = box.get("pos")
                if pos and isinstance(pos, (list, tuple)) and len(pos) == 2:
                    box_text = text[pos[0]:pos[1]]
                    header_boxes_by_page.setdefault(page_num, []).append({
                        "text": box_text,
                        "pos": pos,
                        "page_num": page_num,
                    })

    # Match TOC entries to section-header boxes, get global char offsets
    # Only use level-1 and level-2 entries
    matched: list[tuple[int, int, str, str]] = []  # (global_offset, level, toc_title, heading_text)

    for entry in toc_entries:
        level, title, page = entry[0], entry[1], entry[2]
        if level > 3:
            continue
        # For level-3+, only include if the heading has a high-value keyword match
        if level == 3:
            clean = _strip_md_formatting(title)
            cat, weight = categorize_heading(clean)
            if not cat or weight < 0.85:
                continue

        toc_clean = _strip_md_formatting(title).lower().strip()
        if not toc_clean:
            continue

        # Find matching section-header box on the correct page (or adjacent pages,
        # since TOC page numbers can be off by 1 from layout engine detection)
        matched_box = None
        for search_page in [page, page + 1, page - 1]:
            boxes_on_page = header_boxes_by_page.get(search_page, [])
            for hbox in boxes_on_page:
                box_clean = _strip_md_formatting(hbox["text"]).lower().strip()
                if toc_clean in box_clean or box_clean in toc_clean:
                    matched_box = hbox
                    break
            if matched_box:
                break

        if matched_box is None:
            logger.debug("TOC entry %r (page %d) not matched to any section-header box", title, page)
            continue

        # Compute global char offset using the page the box was actually found on
        actual_page = matched_box["page_num"]
        page_obj = None
        for p in pages:
            if p.page_num == actual_page:
                page_obj = p
                break
        if page_obj is None:
            continue

        global_offset = page_obj.char_start + matched_box["pos"][0]
        matched.append((global_offset, level, title, matched_box["text"]))

    if not matched:
        return _sections_from_header_boxes(page_chunks, full_markdown, pages)

    # Sort by global offset
    matched.sort(key=lambda x: x[0])

    # Two-pass classification:
    # Pass 1: Keyword match or defer
    # Pass 2: L2+ entries inherit from keyword-matched L1 parent;
    #         everything else → unknown
    labels: list[str] = []
    confs: list[float] = []

    # Build parallel lists: classified labels and the matched entry info
    entries: list[tuple[int, int, str, str]] = matched  # (offset, level, toc_title, heading_text)

    # Pass 1: keyword classification
    for global_offset, level, toc_title, heading_text in entries:
        clean_title = _strip_md_formatting(toc_title)
        cat, weight = categorize_heading(clean_title)
        if cat:
            labels.append(cat)
            confs.append(CONFIDENCE_SCHEME_MATCH)
        else:
            labels.append("__deferred__")
            confs.append(CONFIDENCE_GAP_FILL)

    # Pass 2: L2+ entries inherit from their keyword-matched L1 parent.
    # This is structural inheritance (subsection belongs to parent), not
    # position guessing. L1 entries without keywords stay deferred → unknown.
    for i in range(len(entries)):
        if labels[i] != "__deferred__":
            continue
        if entries[i][1] >= 2:  # level 2 or deeper
            for j in range(i - 1, -1, -1):
                if entries[j][1] == 1 and labels[j] not in ("__deferred__", "unknown", "preamble"):
                    labels[i] = labels[j]
                    break

    # Remaining deferred → unknown
    for i in range(len(entries)):
        if labels[i] == "__deferred__":
            labels[i] = "unknown"

    # Build classified tuples
    classified: list[tuple[int, str, str, float]] = []
    for i in range(len(entries)):
        classified.append((entries[i][0], labels[i], entries[i][3], confs[i]))

    return _build_spans(classified, total_len)


def _sections_from_header_boxes(
    page_chunks: list[dict],
    full_markdown: str,
    pages: list[PageExtraction],
) -> list[SectionSpan]:
    """Build sections from section-header page_boxes (for PDFs without TOC)."""
    total_len = len(full_markdown)

    headers: list[tuple[int, str]] = []  # (global_offset, heading_text)

    for chunk in page_chunks:
        page_num = chunk.get("metadata", {}).get("page_number", 1)
        text = chunk.get("text", "")
        page_obj = None
        for p in pages:
            if p.page_num == page_num:
                page_obj = p
                break
        if page_obj is None:
            continue

        for box in chunk.get("page_boxes", []):
            if box.get("class") != "section-header":
                continue
            pos = box.get("pos")
            if not (pos and isinstance(pos, (list, tuple)) and len(pos) == 2):
                continue

            heading_text = text[pos[0]:pos[1]].strip()
            cleaned = _strip_md_formatting(heading_text).strip()

            # Filter page identifiers
            if _PAGE_ID_RE.match(cleaned):
                continue

            global_offset = page_obj.char_start + pos[0]
            headers.append((global_offset, heading_text))

    if not headers:
        return [SectionSpan(
            label="unknown",
            char_start=0,
            char_end=total_len,
            heading_text="",
            confidence=0.5,
        )]

    headers.sort(key=lambda x: x[0])

    # Classify
    classified: list[tuple[int, str, str, float]] = []
    for global_offset, heading_text in headers:
        clean = _strip_md_formatting(heading_text)
        cat, weight = categorize_heading(clean)
        if cat:
            classified.append((global_offset, cat, heading_text, CONFIDENCE_SCHEME_MATCH))
        else:
            classified.append((global_offset, "__deferred__", heading_text, CONFIDENCE_GAP_FILL))

    # Classify: keyword match or unknown (no TOC levels to inherit from)
    for i, (offset, label, heading_text, conf) in enumerate(classified):
        if label != "__deferred__":
            continue
        classified[i] = (offset, "unknown", heading_text, CONFIDENCE_GAP_FILL)

    return _build_spans(classified, total_len)


def _build_spans(
    classified: list[tuple[int, str, str, float]],
    total_len: int,
) -> list[SectionSpan]:
    """Build SectionSpan list from classified entries, covering the full document."""
    spans: list[SectionSpan] = []

    if classified[0][0] > 0:
        spans.append(SectionSpan(
            label="preamble",
            char_start=0,
            char_end=classified[0][0],
            heading_text="",
            confidence=CONFIDENCE_SCHEME_MATCH,
        ))

    for i, (offset, label, heading_text, conf) in enumerate(classified):
        char_end = classified[i + 1][0] if i + 1 < len(classified) else total_len
        spans.append(SectionSpan(
            label=label,
            char_start=offset,
            char_end=char_end,
            heading_text=heading_text,
            confidence=conf,
        ))

    return spans


def _detect_abstract(
    pages: list[PageExtraction],
    full_markdown: str,
    doc: pymupdf.Document,
    sections: list[SectionSpan],
) -> SectionSpan | None:
    """Detect abstract using three-tier approach.

    Tier 2: Already labelled via TOC — return None.
    Tier 1: Keyword match ('abstract') in first 3 pages.
    Tier 3: Font-based detection — differently-styled prose block.
    """
    import re

    # Tier 2: Already detected via TOC
    if any(s.label == "abstract" for s in sections):
        return None

    # Tier 1: Keyword detection in first 3 pages
    for page in pages[:3]:
        page_text = page.markdown
        lower = page_text.lower()
        match = re.search(
            r"(?:^|\n)\s*(?:#{1,3}\s*)?(?:\*\*)?abstract(?:\*\*)?\.?\s*[\n:]?",
            lower,
        )
        if match:
            abs_start = page.char_start + match.start()
            rest = page_text[match.end():]
            next_heading = re.search(r"\n\s*(?:#{1,3}\s|\*\*\d)", rest)
            if next_heading:
                abs_end = page.char_start + match.end() + next_heading.start()
            else:
                abs_end = page.char_start + len(page_text)
            return SectionSpan(
                label="abstract",
                char_start=abs_start,
                char_end=abs_end,
                heading_text="Abstract",
                confidence=CONFIDENCE_SCHEME_MATCH,
            )

    # Tier 3: Font-based detection (find differently-styled prose in first pages)
    if len(doc) < 4:
        return None

    # Compute body font from pages 3+
    font_counts: dict[tuple[str, float], int] = {}
    for page_idx in range(3, min(len(doc), 10)):
        page = doc[page_idx]
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    font_key = (span.get("font", ""), round(span.get("size", 0), 1))
                    char_count = len(span.get("text", ""))
                    font_counts[font_key] = font_counts.get(font_key, 0) + char_count

    if not font_counts:
        return None

    body_font = max(font_counts, key=font_counts.get)
    body_font_name, body_font_size = body_font

    # Scan first 3 pages for differently-styled prose blocks
    candidates: list[tuple[int, int, str]] = []  # (char_start, char_end, text)
    for page_idx in range(min(3, len(doc))):
        page = doc[page_idx]
        page_obj = pages[page_idx] if page_idx < len(pages) else None
        if page_obj is None:
            continue

        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue

            # Get dominant font for this block
            block_font_counts: dict[tuple[str, float], int] = {}
            block_text = ""
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    font_key = (span.get("font", ""), round(span.get("size", 0), 1))
                    char_count = len(span.get("text", ""))
                    block_font_counts[font_key] = block_font_counts.get(font_key, 0) + char_count
                    block_text += span.get("text", "")
                block_text += " "
            block_text = block_text.strip()

            if not block_text or len(block_text) < 100:
                continue

            # Skip if it looks like affiliations/emails
            if re.search(r"@[\w.]+\.\w+", block_text):
                continue

            if not block_font_counts:
                continue

            block_font = max(block_font_counts, key=block_font_counts.get)
            # Different font = potential abstract
            if block_font != body_font and abs(block_font[1] - body_font_size) > 0.3:
                candidates.append((
                    page_obj.char_start,
                    page_obj.char_start + len(page_obj.markdown),
                    block_text,
                ))

    if len(candidates) == 1:
        return SectionSpan(
            label="abstract",
            char_start=candidates[0][0],
            char_end=candidates[0][1],
            heading_text="Abstract",
            confidence=CONFIDENCE_GAP_FILL,
        )

    return None


def _insert_abstract(
    sections: list[SectionSpan],
    abstract: SectionSpan,
) -> list[SectionSpan]:
    """Insert an abstract span into the sections list, adjusting boundaries."""
    result = []
    inserted = False
    for s in sections:
        if not inserted and s.char_start <= abstract.char_start < s.char_end:
            if abstract.char_start > s.char_start:
                result.append(SectionSpan(
                    label=s.label,
                    char_start=s.char_start,
                    char_end=abstract.char_start,
                    heading_text=s.heading_text,
                    confidence=s.confidence,
                ))
            abs_end = min(abstract.char_end, s.char_end)
            result.append(SectionSpan(
                label="abstract",
                char_start=abstract.char_start,
                char_end=abs_end,
                heading_text="Abstract",
                confidence=CONFIDENCE_SCHEME_MATCH,
            ))
            if abs_end < s.char_end:
                result.append(SectionSpan(
                    label=s.label,
                    char_start=abs_end,
                    char_end=s.char_end,
                    heading_text=s.heading_text,
                    confidence=s.confidence,
                ))
            inserted = True
        else:
            result.append(s)

    if not inserted:
        result.append(abstract)
        result.sort(key=lambda s: s.char_start)

    return result



def _assign_heading_captions(
    doc: pymupdf.Document,
    tables: list[ExtractedTable],
) -> None:
    """Assign captions to orphan tables from bold/italic headings above them.

    Some tables (e.g. "Abbreviations", glossary-style) have a heading above
    that is not formatted as "Table N" but is visually a title.  Scans
    ``page.get_text("dict")`` blocks in the zone above each orphan table
    for short bold or italic text and uses it as the caption.

    The scan zone is adaptive: computed from the page's actual median line
    spacing (median * 4 lines).
    """
    for t in tables:
        if t.caption and not t.caption.startswith(SYNTHETIC_CAPTION_PREFIX):
            continue  # already has a real caption

        page = doc[t.page_num - 1]
        table_top = t.bbox[1]

        # Adaptive scan zone: compute from page's median line spacing
        text_dict = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
        blocks = text_dict["blocks"]

        line_spacings = []
        for block in blocks:
            if block.get("type") != 0:
                continue
            block_lines = block.get("lines", [])
            for li in range(1, len(block_lines)):
                spacing = block_lines[li]["bbox"][1] - block_lines[li - 1]["bbox"][3]
                if 0 < spacing < 50:
                    line_spacings.append(spacing)

        if line_spacings:
            line_spacings.sort()
            median_spacing = line_spacings[len(line_spacings) // 2]
            # Compute median line height too
            line_heights = []
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    h = line["bbox"][3] - line["bbox"][1]
                    if h > 0:
                        line_heights.append(h)
            if line_heights:
                line_heights.sort()
                median_height = line_heights[len(line_heights) // 2]
            else:
                median_height = 12
            scan_distance = (median_spacing + median_height) * 4
        else:
            scan_distance = 60

        scan_top = max(0, table_top - scan_distance)

        best_text = None
        best_y = -1.0

        for block in blocks:
            if block.get("type") != 0:  # text block only
                continue
            for line in block.get("lines", []):
                line_y = line["bbox"][3]  # bottom of line
                if line_y < scan_top or line_y > table_top:
                    continue

                spans = line.get("spans", [])
                if not spans:
                    continue

                text = "".join(s["text"] for s in spans).strip()
                if not text or len(text) > 120:
                    continue
                if len(text.split()) > 15:
                    continue

                # Check if bold or italic via font name patterns
                is_styled = False
                for s in spans:
                    font = s.get("font", "")
                    flags = s.get("flags", 0)
                    if any(p in font for p in (".B", "-Bold", "-bd", "Bold")):
                        is_styled = True
                        break
                    if flags & 2:  # italic flag
                        is_styled = True
                        break

                # Skip running heads / page headers (e.g. "Author Journal 2014, 18:650"
                # or "Sensors 2019, 19, 959")
                if re.search(r"\d{4},?\s*\d+[,:(]\s*\d+", text):
                    continue

                if is_styled and line_y > best_y:
                    best_text = text
                    best_y = line_y

        if best_text:
            # Strip markdown bold markers if present
            cleaned = best_text.strip("*").strip()
            t.caption = cleaned
            logger.debug(
                "Assigned heading caption to orphan table on page %d: '%s'",
                t.page_num, cleaned[:60],
            )


def _assign_continuation_captions(tables: list[ExtractedTable]) -> None:
    """Detect continuation tables and assign inherited captions.

    A table with no caption whose column headers match a captioned table
    on a nearby page (within 2 pages) is treated as a continuation.
    """
    for t in tables:
        if t.caption and not t.caption.startswith(SYNTHETIC_CAPTION_PREFIX):
            continue
        if not t.headers or len(t.headers) < 2:
            continue

        t_key = tuple(h.strip().lower() for h in t.headers if h.strip())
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

            o_key = tuple(h.strip().lower() for h in other.headers if h.strip())
            if t_key == o_key:
                t.caption = f"{other.caption} (continued)"
                logger.debug(
                    "Assigned continuation caption on page %d from page %d: '%s'",
                    t.page_num, other.page_num, t.caption[:60],
                )
                break




# ---------------------------------------------------------------------------
# Content quality detection
# ---------------------------------------------------------------------------

_MATH_GREEK_RE = re.compile(r"[\u0391-\u03C9\u2200-\u22FF=±×÷²³∑∏∫∂∇]")

def _detect_garbled_spacing(text: str) -> tuple[bool, str]:
    """Flag text where average word length > 25 chars (missing word spaces).

    Skips cells containing Greek letters or math operators — these are
    legitimate technical content, not garbled extraction artifacts.
    Also excludes hyphenated words from the average computation, since
    compound technical terms (e.g. "sulfamethoxazole-trimethoprim") are
    legitimate long words.

    Returns (is_garbled, reason).
    """
    if not text or not text.strip():
        return False, ""
    if _MATH_GREEK_RE.search(text):
        return False, ""
    words = text.split()
    if not words:
        return False, ""
    # Exclude hyphenated words from average (they're compound terms, not garbled)
    non_hyphenated = [w for w in words if "-" not in w]
    if not non_hyphenated:
        return False, ""
    avg_len = sum(len(w) for w in non_hyphenated) / len(non_hyphenated)
    if avg_len > 25:
        return True, f"avg word length {avg_len:.0f} chars (likely merged words)"
    return False, ""


def _normalize_ligatures(text: str | None) -> str | None:
    """Replace common ligature codepoints with their ASCII equivalents."""
    if not text:
        return text
    from .feature_extraction.postprocessors.cell_cleaning import _normalize_ligatures as _impl
    return _impl(text)


def _detect_interleaved_chars(
    text: str,
    *,
    threshold: float = 0.4,
) -> tuple[bool, str]:
    """Flag text where single-char alphabetic tokens exceed a threshold ratio.

    Only counts alphabetic single-char tokens.  Digits, punctuation,
    and decimal numbers (e.g. ".906", ",") are not interleaving signals.

    Min token count scales with cell size: max(5, len(text)//10).

    Args:
        text: Cell text to analyze.
        threshold: Ratio of single-alpha tokens above which text is
            flagged as interleaved.

    Returns (is_interleaved, reason).
    """
    if not text or not text.strip():
        return False, ""
    tokens = text.split()
    min_tokens = max(5, len(text) // 10)
    if len(tokens) < min_tokens:
        return False, ""
    single_chars = sum(1 for t in tokens if len(t) == 1 and t.isalpha())
    ratio = single_chars / len(tokens)
    if ratio > threshold:
        return True, f"{ratio:.0%} of tokens are single alpha chars (likely interleaved columns)"
    return False, ""


def _detect_encoding_artifacts(text: str) -> tuple[bool, list[str]]:
    """Detect ligature glyphs that indicate encoding problems.

    Returns (has_artifacts, list of found artifact strings).
    """
    # Common ligature codepoints that appear when PDF text extraction
    # fails to decompose ligatures
    _LIGATURES = [
        "\ufb00",  # ff
        "\ufb01",  # fi
        "\ufb02",  # fl
        "\ufb03",  # ffi
        "\ufb04",  # ffl
    ]
    if not text:
        return False, []
    found = [lig for lig in _LIGATURES if lig in text]
    return bool(found), found


def _check_content_readability(table: "ExtractedTable") -> dict:
    """Combine all quality checks into a per-table report.

    Returns dict with keys: garbled_cells, interleaved_cells,
    encoding_artifacts (bool), details (list[str]).
    """
    garbled = 0
    interleaved = 0
    has_encoding = False
    details: list[str] = []

    for ri, row in enumerate(table.rows):
        for ci, cell in enumerate(row):
            g, g_reason = _detect_garbled_spacing(cell)
            if g:
                garbled += 1
                details.append(f"row {ri} col {ci}: {g_reason}")
            i, i_reason = _detect_interleaved_chars(cell)
            if i:
                interleaved += 1
                details.append(f"row {ri} col {ci}: {i_reason}")

    if table.caption:
        enc, enc_list = _detect_encoding_artifacts(table.caption)
        if enc:
            has_encoding = True
            details.append(f"caption encoding artifacts: {enc_list}")

    return {
        "garbled_cells": garbled,
        "interleaved_cells": interleaved,
        "encoding_artifacts": has_encoding,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Stats and quality grading
# ---------------------------------------------------------------------------

def _compute_stats(
    pages: list[PageExtraction], page_chunks: list[dict],
    doc: pymupdf.Document | None = None,
) -> dict:
    """Compute extraction statistics.

    If doc is provided, detects OCR pages by comparing native text
    (page.get_text()) with the markdown output. Pages where native
    text is empty but markdown has content were processed by OCR.
    """
    total_pages = len(pages)
    text_pages = 0
    empty_pages = 0
    ocr_pages = 0

    for i, page in enumerate(pages):
        md = page.markdown.strip()
        if md:
            text_pages += 1
            # Check if this page needed OCR
            if doc and i < len(doc):
                native_text = doc[i].get_text().strip()
                if len(native_text) < 20 and len(md) > 20:
                    ocr_pages += 1
        else:
            empty_pages += 1

    return {
        "total_pages": total_pages,
        "text_pages": text_pages,
        "ocr_pages": ocr_pages,
        "empty_pages": empty_pages,
    }


def _compute_completeness(
    doc: pymupdf.Document,
    pages: list[PageExtraction],
    sections: list[SectionSpan],
    tables: list[ExtractedTable],
    figures: list[ExtractedFigure],
    stats: dict,
) -> "ExtractionCompleteness":
    from .models import ExtractionCompleteness
    from .feature_extraction.captions import find_all_captions

    fig_nums: set[str] = set()
    tab_nums: set[str] = set()

    for page in doc:
        for cap in find_all_captions(page, include_figures=True, include_tables=True):
            if cap.number:
                if cap.caption_type == "figure":
                    fig_nums.add(cap.number)
                elif cap.caption_type == "table":
                    tab_nums.add(cap.number)

    # At this point, artifacts and false-positive figures have already been
    # removed by extract_document(). Work directly with the cleaned lists.
    figures_with_captions = sum(1 for f in figures if f.caption)
    tables_with_captions = sum(1 for t in tables if t.caption)

    # --- Content quality signals ---
    garbled_cells = 0
    interleaved_cells = 0
    encoding_artifact_captions = 0
    tables_1x1 = 0
    for t in tables:
        report = _check_content_readability(t)
        garbled_cells += report["garbled_cells"]
        interleaved_cells += report["interleaved_cells"]
        if report["encoding_artifacts"]:
            encoding_artifact_captions += 1
        if t.num_rows <= 1 and t.num_cols <= 1:
            tables_1x1 += 1

    # Duplicate captions: count caption texts that appear more than once.
    # Exclude "(continued)" captions — multi-page tables legitimately
    # produce multiple continuation captions with the same text.
    _CONTINUED_RE = re.compile(r"\(continued\)", re.IGNORECASE)
    all_captions: list[str] = []
    for f in figures:
        if f.caption and not _CONTINUED_RE.search(f.caption):
            all_captions.append(f.caption.strip())
    for t in tables:
        if t.caption and not _CONTINUED_RE.search(t.caption):
            all_captions.append(t.caption.strip())
    seen_captions: set[str] = set()
    duplicate_captions = 0
    for cap in all_captions:
        if cap in seen_captions:
            duplicate_captions += 1
        seen_captions.add(cap)

    # Caption number gaps: find missing integers in 1..max sequences
    def _find_gaps(nums: set[str]) -> list[str]:
        int_nums = set()
        for n in nums:
            try:
                int_nums.add(int(n))
            except ValueError:
                pass  # skip non-integer like "A.1", "S1"
        if not int_nums:
            return []
        full_range = set(range(1, max(int_nums) + 1))
        missing = sorted(full_range - int_nums)
        return [str(m) for m in missing]

    # Compute gaps from caption numbers found on pages
    figure_number_gaps = _find_gaps(fig_nums)
    table_number_gaps = _find_gaps(tab_nums)

    # Unmatched captions: caption numbers found on pages but not on any
    # extracted object's caption.  This is a set-level check (not just count).
    matched_fig_nums: set[str] = set()
    for f in figures:
        if f.caption:
            num = _parse_caption_number(f.caption)
            if num:
                matched_fig_nums.add(num)

    matched_tab_nums: set[str] = set()
    for t in tables:
        if t.caption:
            num = _parse_caption_number(t.caption)
            if num:
                matched_tab_nums.add(num)

    unmatched_fig = sorted(fig_nums - matched_fig_nums, key=lambda x: (len(x), x))
    unmatched_tab = sorted(tab_nums - matched_tab_nums, key=lambda x: (len(x), x))

    return ExtractionCompleteness(
        text_pages=stats.get("text_pages", 0),
        empty_pages=stats.get("empty_pages", 0),
        ocr_pages=stats.get("ocr_pages", 0),
        figures_found=len(figures),
        figure_captions_found=len(fig_nums),
        figures_missing=max(0, len(fig_nums) - len(figures)),
        tables_found=len(tables),
        table_captions_found=len(tab_nums),
        tables_missing=max(0, len(tab_nums) - len(tables)),
        figures_with_captions=len(figures),
        tables_with_captions=tables_with_captions,
        sections_identified=len([s for s in sections if s.label != "preamble"]),
        unknown_sections=len([s for s in sections if s.label == "unknown"]),
        has_abstract=any(s.label == "abstract" for s in sections),
        garbled_table_cells=garbled_cells,
        interleaved_table_cells=interleaved_cells,
        encoding_artifact_captions=encoding_artifact_captions,
        tables_1x1=tables_1x1,
        duplicate_captions=duplicate_captions,
        figure_number_gaps=figure_number_gaps,
        table_number_gaps=table_number_gaps,
        unmatched_figure_captions=unmatched_fig,
        unmatched_table_captions=unmatched_tab,
    )
