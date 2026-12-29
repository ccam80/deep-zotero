"""OCR extraction tests — verify pymupdf-layout OCR works on image-only pages."""
from pathlib import Path
import pymupdf
from deep_zotero.pdf_processor import extract_document


def _create_scanned_pdf(output_path: Path) -> Path:
    """Create a PDF with one image-only page (text rendered as image).

    This simulates a scanned document page. The text 'The quick brown fox
    jumps over the lazy dog' is rendered as a raster image and embedded.
    """
    doc = pymupdf.open()

    # Page 1: normal text (control)
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text((72, 100), "This is a normal text page.", fontsize=12)

    # Page 2: text rendered as image (simulates scan)
    page2 = doc.new_page(width=612, height=792)
    # Create a temporary doc with text, render to pixmap, insert as image
    tmp = pymupdf.open()
    tmp_page = tmp.new_page(width=400, height=100)
    tmp_page.insert_text(
        (20, 50),
        "The quick brown fox jumps over the lazy dog",
        fontsize=14,
    )
    pix = tmp_page.get_pixmap(dpi=200)
    tmp.close()
    # Insert the pixmap as an image on page 2
    img_rect = pymupdf.Rect(72, 100, 472, 300)
    page2.insert_image(img_rect, pixmap=pix)

    doc.save(str(output_path))
    doc.close()
    return output_path


def test_ocr_extracts_text_from_image_page(tmp_path):
    """The image-only page must produce some text via OCR."""
    pdf_path = _create_scanned_pdf(tmp_path / "scanned.pdf")
    ex = extract_document(pdf_path)

    assert len(ex.pages) == 2

    # Page 1 (normal text) should have text
    assert len(ex.pages[0].markdown.strip()) > 10, (
        "Page 1 (normal text) has no content"
    )

    # Page 2 (image-only) — if OCR is working, it should extract some text.
    # At minimum, some words from "The quick brown fox..." should appear.
    page2_text = ex.pages[1].markdown.lower()
    # We check for at least 2 words from the phrase to account for OCR errors
    ocr_words_found = sum(
        1 for w in ["quick", "brown", "fox", "jumps", "lazy", "dog"]
        if w in page2_text
    )
    assert ocr_words_found >= 2, (
        f"OCR failed: only {ocr_words_found}/6 expected words found in page 2. "
        f"Page 2 text: {ex.pages[1].markdown[:200]!r}"
    )


def test_ocr_pages_counted_in_stats(tmp_path):
    """Stats must report ocr_pages > 0 when OCR was used."""
    pdf_path = _create_scanned_pdf(tmp_path / "scanned.pdf")
    ex = extract_document(pdf_path)

    # OCR must work — Tesseract is a required dependency.
    # If this fails, the environment is misconfigured, not the code.
    assert ex.stats["ocr_pages"] >= 1, (
        f"OCR page not counted in stats. ocr_pages={ex.stats['ocr_pages']}. "
        f"Page 2 text: {ex.pages[1].markdown[:200]!r}. "
        f"Stats: {ex.stats}"
    )


def _create_stamped_scan(output_path: Path, hidden_text: str) -> Path:
    """Create a one-page scan with hidden text and a visible margin stamp."""
    scan = pymupdf.open()
    scan_page = scan.new_page(width=486, height=720)
    scan_page.insert_textbox(
        pymupdf.Rect(70, 80, 416, 640),
        "The quick brown fox jumps over the lazy dog. " * 12,
        fontsize=12,
    )
    pix = scan_page.get_pixmap(dpi=200)

    doc = pymupdf.open()
    page = doc.new_page(width=486, height=720)
    page.insert_image(page.rect, pixmap=pix)
    page.insert_textbox(
        pymupdf.Rect(70, 80, 416, 640), hidden_text, fontsize=12, render_mode=3
    )
    page.insert_text(
        (8, 630),
        "Downloaded by a reader. Redistribution subject to license or copyright",
        fontsize=10,
        rotate=90,
    )
    doc.save(str(output_path))
    return output_path


def test_stamped_scan_uses_its_text_layer(tmp_path):
    """Check that extraction returns the hidden text of a stamped scan."""
    # Use hidden words that differ from the scanned words to tell the two sources apart.
    hidden = "Numerical methods solve ordinary differential equations accurately. " * 8
    ex = extract_document(_create_stamped_scan(tmp_path / "stamped.pdf", hidden))

    text = ex.pages[0].markdown.lower()
    assert "differential" in text
    assert "quick brown fox" not in text


def test_stamped_scan_without_text_layer_is_ocred(tmp_path):
    """Check that extraction runs OCR on a scan with little hidden text."""
    ex = extract_document(_create_stamped_scan(tmp_path / "sparse.pdf", "p. 7"))

    assert "quick brown fox" in ex.pages[0].markdown.lower()


def test_stamped_scan_is_extracted_among_digital_pages(tmp_path):
    """Check that extraction returns the hidden text of one scan in a digital document."""
    hidden = "Numerical methods solve ordinary differential equations accurately. " * 8
    scan_path = _create_stamped_scan(tmp_path / "stamped.pdf", hidden)

    doc = pymupdf.open()
    for _ in range(3):
        page = doc.new_page(width=486, height=720)
        page.insert_textbox(
            pymupdf.Rect(70, 80, 416, 640),
            "This digital page describes heart rate variability. " * 8,
            fontsize=12,
        )
    with pymupdf.open(str(scan_path)) as scan:
        doc.insert_pdf(scan)
    doc.save(str(tmp_path / "mixed.pdf"))

    pages = extract_document(tmp_path / "mixed.pdf").pages
    assert all("heart rate variability" in p.markdown for p in pages[:3])
    assert "differential" in pages[3].markdown


def test_ocr_runs_on_stamped_scans_that_pymupdf4llm_skips(tmp_path, monkeypatch):
    """Check that extraction runs OCR on image pages with only a repeated stamp."""
    monkeypatch.setattr(
        "pymupdf4llm.helpers.document_layout.make_ocr_decision",
        lambda page, use_ocr: (False, 0, False),
    )
    doc = pymupdf.open()
    with pymupdf.open(str(_create_stamped_scan(tmp_path / "scan.pdf", ""))) as scan:
        doc.insert_pdf(scan)
        doc.insert_pdf(scan)
        doc.insert_pdf(scan)
    doc[2].insert_text((70, 700), "Figure 1. A caption found only on this page.")
    doc.save(str(tmp_path / "skipped.pdf"))

    pages = extract_document(tmp_path / "skipped.pdf").pages
    assert "quick brown fox" in pages[0].markdown.lower()
    assert "quick brown fox" in pages[1].markdown.lower()
    assert "quick brown fox" not in pages[2].markdown.lower()
