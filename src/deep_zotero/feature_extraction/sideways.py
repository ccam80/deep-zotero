"""Find and extract content printed sideways on scanned pages."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pymupdf


_INK_DPI = 100
_INK_LEVEL = 160

# We OCR a page in each direction when this share of its ink looks like sideways text.
_MIN_SIDEWAYS_INK_SHARE = 0.25

# We accept a direction when we read this many times more text than on the upright page.
_MIN_READING_GAIN = 2.0
_MIN_READING_SCORE = 100

_COMPARE_DPI = 150
_READ_DPI = 400

# We test a strip at the edge of a page for upright text up to this height in points.
_MAX_EDGE_LINE_HEIGHT = 24.0
_PADDING = 4.0
_MARGIN = 36.0


def rotated_size(
    bbox: tuple[float, float, float, float], rotation: int,
) -> tuple[float, float]:
    """Return the width and height of a region after you turn it by `rotation` degrees."""
    x0, y0, x1, y1 = bbox
    return (y1 - y0, x1 - x0) if rotation % 180 else (x1 - x0, y1 - y0)


def to_page_rect(
    rect: tuple[float, float, float, float],
    region: tuple[float, float, float, float],
    rotation: int,
) -> tuple[float, float, float, float]:
    """Convert a box in a turned region to page coordinates.

    Parameters
    ----------
    rect : tuple of float
        Box measured from the top left corner of the turned region.
    region : tuple of float
        Region in page coordinates.
    rotation : int
        Clockwise degrees by which the region is turned, a multiple of 90.

    Returns
    -------
    tuple of float
        Box in page coordinates.
    """
    turn = pymupdf.Matrix(rotation)
    corner = (pymupdf.Rect(region) * turn).tl
    return tuple((pymupdf.Rect(rect) + (*corner, *corner)) * ~turn)


@dataclass(frozen=True)
class SidewaysRegion:
    """Part of a page printed sideways.

    Parameters
    ----------
    bbox : tuple of float
        Region in page coordinates.
    rotation : int
        Clockwise degrees by which you turn the region to read it, 90 or 270.
    above, below : str
        Upright text between the region and the top and bottom of the page.
    """

    bbox: tuple[float, float, float, float]
    rotation: int
    above: str = ""
    below: str = ""


def find_sideways_region(
    page: pymupdf.Page,
    covers: list[pymupdf.Rect],
    run_ocr: Callable,
    language: str,
) -> SidewaysRegion | None:
    """Find the sideways part of a scanned page.

    Parameters
    ----------
    page : pymupdf.Page
        Scanned page to inspect.
    covers : list of pymupdf.Rect
        Areas to ignore, such as visible text stamped on the scan.
    run_ocr : callable
        OCR callback selected by pymupdf4llm.
    language : str
        Tesseract language code.

    Returns
    -------
    SidewaysRegion or None
        The region, or None if you read the page best upright.
    """
    ink = _page_ink(page, covers)
    if _sideways_ink_share(ink) < _MIN_SIDEWAYS_INK_SHARE:
        return None

    body = _ink_rect(ink, 0, len(ink), page)
    scores = {
        rotation: _reading_score(_read(page, body, rotation, run_ocr, language)[0])
        for rotation in (0, 90, 270)
    }
    rotation = max((90, 270), key=scores.get)
    if scores[rotation] < max(_MIN_READING_SCORE, _MIN_READING_GAIN * scores[0]):
        return None

    # Peel upright lines such as running heads off the top and bottom of the page.
    bands = _ink_bands(ink)
    above, below = [], []
    for lines, edge in ((above, 0), (below, -1)):
        while len(bands) > 1:
            band = _ink_rect(ink, *bands[edge], page)
            if band.height > _MAX_EDGE_LINE_HEIGHT:
                break
            words, text = _read(page, band, 0, run_ocr, language)
            turned, _ = _read(page, band, rotation, run_ocr, language)
            if _reading_score(words) <= _reading_score(turned):
                break
            lines.append(text)
            bands.pop(edge)

    region = _ink_rect(ink, bands[0][0], bands[-1][1], page)
    return SidewaysRegion(
        bbox=tuple(region),
        rotation=rotation,
        above="\n\n".join(above),
        below="\n\n".join(reversed(below)),
    )


def extract_sideways_page(
    page: pymupdf.Page,
    region: SidewaysRegion,
    run_ocr: Callable,
    language: str,
    to_chunks: Callable[[pymupdf.Document], list[dict]],
) -> dict:
    """Extract the text of a page that has a sideways region.

    Parameters
    ----------
    page : pymupdf.Page
        Page to extract.
    region : SidewaysRegion
        Region found by `find_sideways_region`.
    run_ocr : callable
        OCR callback selected by pymupdf4llm.
    language : str
        Tesseract language code.
    to_chunks : callable
        Function that returns the pymupdf4llm page chunks of a document.

    Returns
    -------
    dict
        The page's ``text``, and its ``page_boxes`` in page coordinates.
    """
    doc = _upright_copy(page, pymupdf.Rect(region.bbox), region.rotation, _READ_DPI)
    with doc:
        run_ocr(doc[0], dpi=_READ_DPI, language=language)
        chunk = to_chunks(doc)[0]

    prefix = f"{region.above}\n\n" if region.above else ""
    suffix = f"\n\n{region.below}\n" if region.below else ""
    boxes = []
    for box in chunk.get("page_boxes", []):
        rect = pymupdf.Rect(box["bbox"]) - (_MARGIN, _MARGIN, _MARGIN, _MARGIN)
        box = {**box, "bbox": to_page_rect(tuple(rect), region.bbox, region.rotation)}
        if box.get("pos"):
            box["pos"] = tuple(p + len(prefix) for p in box["pos"])
        boxes.append(box)
    return {"text": prefix + chunk["text"] + suffix, "page_boxes": boxes}


def _page_ink(page: pymupdf.Page, covers: list[pymupdf.Rect]) -> np.ndarray:
    """Return a boolean image of the dark pixels on a page.

    Parameters
    ----------
    page : pymupdf.Page
        Page to render.
    covers : list of pymupdf.Rect
        Areas to leave blank.

    Returns
    -------
    numpy.ndarray
        Image with one row per pixel row, at ``_INK_DPI``.
    """
    pix = page.get_pixmap(dpi=_INK_DPI, colorspace=pymupdf.csGRAY)
    grey = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)
    ink = grey[:, : pix.width] < _INK_LEVEL
    scale = _INK_DPI / 72
    for rect in covers:
        x0, y0, x1, y1 = (max(0, round(v * scale)) for v in rect)
        ink[y0 : y1 + 1, x0 : x1 + 1] = False
    return ink


def _sideways_ink_share(ink: np.ndarray) -> float:
    """Return the share of a page's ink that looks like sideways text.

    Parameters
    ----------
    ink : numpy.ndarray
        Image from `_page_ink`.

    Returns
    -------
    float
        Share between 0 and 1.
    """
    sideways = total = 0
    for y in range(0, ink.shape[0], _INK_DPI):
        for x in range(0, ink.shape[1], _INK_DPI):
            tile = ink[y : y + _INK_DPI, x : x + _INK_DPI]
            amount = int(tile.sum())
            if amount < _INK_DPI or min(tile.shape) < 2:
                continue
            # We compare neighbouring ink totals because they differ most across lines of text.
            stacked_down = np.mean(np.diff(tile.sum(axis=1).astype(float)) ** 2)
            stacked_across = np.mean(np.diff(tile.sum(axis=0).astype(float)) ** 2)
            total += amount
            if stacked_across > stacked_down:
                sideways += amount
    return sideways / total if total else 0.0


def _ink_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    """Return the pixel rows of each inked band between blank rows, top to bottom."""
    inked = np.concatenate(([False], ink.any(axis=1), [False]))
    edges = np.flatnonzero(inked[1:] != inked[:-1])
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def _ink_rect(ink: np.ndarray, top: int, bottom: int, page: pymupdf.Page) -> pymupdf.Rect:
    """Return a padded box around the ink between two pixel rows, in page coordinates."""
    rows = np.flatnonzero(ink[top:bottom].any(axis=1))
    columns = np.flatnonzero(ink[top:bottom].any(axis=0))
    pixels = (columns[0], top + rows[0], columns[-1] + 1, top + rows[-1] + 1)
    x0, y0, x1, y1 = (float(v) * 72 / _INK_DPI for v in pixels)
    return pymupdf.Rect(x0 - _PADDING, y0 - _PADDING, x1 + _PADDING, y1 + _PADDING) & page.rect


def _upright_copy(
    page: pymupdf.Page, clip: pymupdf.Rect, rotation: int, dpi: int
) -> pymupdf.Document:
    """Return a one-page document with an image of part of a page, turned upright.

    Parameters
    ----------
    page : pymupdf.Page
        Page to copy from.
    clip : pymupdf.Rect
        Part of the page to copy.
    rotation : int
        Clockwise degrees by which to turn the copy.
    dpi : int
        Resolution of the copy.

    Returns
    -------
    pymupdf.Document
        Document with the copy inside a margin of ``_MARGIN`` points.
    """
    matrix = pymupdf.Matrix(dpi / 72, dpi / 72).prerotate(rotation)
    pix = page.get_pixmap(matrix=matrix, clip=clip)
    width, height = rotated_size(tuple(clip), rotation)
    doc = pymupdf.open()
    copy = doc.new_page(width=width + 2 * _MARGIN, height=height + 2 * _MARGIN)
    copy.insert_image(
        pymupdf.Rect(_MARGIN, _MARGIN, _MARGIN + width, _MARGIN + height), pixmap=pix
    )
    return doc


def _read(
    page: pymupdf.Page, clip: pymupdf.Rect, rotation: int, run_ocr: Callable, language: str
) -> tuple[list[str], str]:
    """Run OCR on part of a page turned by `rotation` and return its words and text."""
    with _upright_copy(page, clip, rotation, _COMPARE_DPI) as doc:
        run_ocr(doc[0], dpi=_COMPARE_DPI, language=language)
        words = [word[4] for word in doc[0].get_text("words", sort=True)]
    return words, " ".join(words)


def _reading_score(words: list[str]) -> int:
    """Count the characters in the entries that you can recognise as words or numbers."""
    score = 0
    for word in words:
        word = word.strip(".,;:()[]|")
        is_word = len(word) > 3 and word.isalpha() and (word[1:].islower() or word.isupper())
        if is_word or word.replace(".", "", 1).isdecimal():
            score += len(word)
    return score
