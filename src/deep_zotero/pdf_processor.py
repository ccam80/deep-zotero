"""PDF extraction via pymupdf4llm with pymupdf-layout.

pymupdf-layout MUST be imported before pymupdf4llm to activate
ML-based layout detection (tables, figures, headers, footers, OCR).
"""
from __future__ import annotations

import logging
import re
from collections import Counter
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
    ExtractionCompleteness,
    PendingVisionWork,
    SectionSpan,
    TextBox,
    CONFIDENCE_SCHEME_MATCH,
    CONFIDENCE_GAP_FILL,
)
from .section_classifier import categorize_heading
from .feature_extraction.captions import _parse_caption_number, find_all_captions
from .feature_extraction.sideways import (
    SidewaysRegion,
    extract_sideways_page,
    find_sideways_region,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Container

    from .feature_extraction.vision_api import VisionAPI

logger = logging.getLogger(__name__)

# We skip OCR on pages with at least this many legible hidden characters.
_MIN_TEXT_LAYER_CHARS = 100

# We treat the visible text as a stamp below this share of the page's total text area.
_MAX_STAMP_TEXT_SHARE = 0.15

# We treat a page as an image from this share of image coverage upwards.
_MIN_OCR_IMAGE_SHARE = 0.5
_OCR_DPI = 150

# Pattern for filtering page identifiers from section-header boxes (e.g. "R1356")
_PAGE_ID_RE = re.compile(r"^R?\d+$")

# Prefix for synthetic captions assigned to orphan tables/figures
SYNTHETIC_CAPTION_PREFIX = "Uncaptioned "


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
    run_ocr: "Callable | None", skip: "Container[int]"
) -> "Callable | None":
    """Return an OCR callback that skips pages with a text layer.

    Parameters
    ----------
    run_ocr : callable or None
        OCR callback selected by pymupdf4llm, or None if no OCR engine is installed.
    skip : container of int
        Zero-based numbers of further pages to skip.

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

    return ocr_page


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
    """Extract the text and sections of a PDF.

    To extract figures and tables too, pass a vision API, then pass the result to
    ``visuals.resolve_pending_vision``.

    Parameters
    ----------
    pdf_path : Path or str
        PDF to extract.
    write_images : bool
        True to save an image of each figure.
    images_dir : Path or str, optional
        Folder for the figure images.
    ocr_language : str
        Tesseract language code.
    vision_api : VisionAPI, optional
        API that you will use to extract the figures and tables.

    Returns
    -------
    DocumentExtraction
        Extraction without figures or tables. If you passed a vision API, it has
        ``pending_vision`` set and no quality grade.
    """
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

    with pymupdf.open(str(pdf_path)) as source:
        sideways = _find_sideways_pages(source, run_ocr, ocr_language)
        kwargs["ocr_function"] = _ocr_unless_text_layer(run_ocr, skip=sideways)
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

    stats = _compute_stats(pages, page_chunks, doc)

    pending = completeness = None
    if vision_api is not None:
        pending = PendingVisionWork(
            pdf_path=pdf_path,
            images_dir=Path(images_dir) if write_images and images_dir is not None else None,
            pages=pages,
            text_boxes={
                page.page_num: _find_text_boxes(chunk)
                for page, chunk in zip(pages, page_chunks, strict=True)
            },
            sideways={i + 1: region for i, region in sideways.items()},
        )
    else:
        # Leave captions out of the grade because we look for figures and tables only with vision.
        completeness = _compute_completeness(
            doc, pages, sections, [], [], stats, count_captions=False,
        )
    doc.close()

    return DocumentExtraction(
        pages=pages,
        full_markdown=full_markdown,
        sections=sections,
        tables=[],
        figures=[],
        stats=stats,
        quality_grade=completeness.grade if completeness else "",
        completeness=completeness,
        pending_vision=pending,
    )


def _find_text_boxes(chunk: dict) -> list[TextBox]:
    """Return the layout boxes of a page that have text, in the order of the text.

    Parameters
    ----------
    chunk : dict
        pymupdf4llm chunk of the page.

    Returns
    -------
    list of TextBox
        Boxes with offsets into the ligature-normalized page text.
    """
    text = chunk.get("text", "")
    boxes = []
    for box in chunk.get("page_boxes", []):
        pos = box.get("pos")
        if not pos or not text[pos[0]:pos[1]].strip():
            continue
        start, end = (len(_normalize_ligatures(text[:p]) or "") for p in pos)
        boxes.append(TextBox(start, end, box.get("class", ""), tuple(box["bbox"])))
    return sorted(boxes, key=lambda b: b.start)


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
    count_captions: bool = True,
) -> ExtractionCompleteness:
    """Compare the extracted figures and tables with the captions on the pages.

    Parameters
    ----------
    doc : pymupdf.Document
        Document that was extracted.
    pages : list of PageExtraction
        Pages of the document.
    sections : list of SectionSpan
        Sections found in the text.
    tables : list of ExtractedTable
        Extracted tables.
    figures : list of ExtractedFigure
        Extracted figures.
    stats : dict
        Page counts from ``_compute_stats``.
    count_captions : bool
        False to grade the text only.

    Returns
    -------
    ExtractionCompleteness
        Counts of what was found and what is missing.
    """
    fig_nums: set[str] = set()
    tab_nums: set[str] = set()

    for page in doc if count_captions else ():
        for cap in find_all_captions(page, include_figures=True, include_tables=True):
            if cap.number:
                if cap.caption_type == "figure":
                    fig_nums.add(cap.number)
                elif cap.caption_type == "table":
                    tab_nums.add(cap.number)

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
