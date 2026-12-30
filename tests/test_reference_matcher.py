"""Tests for linking tables and figures to the text."""
import pytest

from deep_zotero._reference_matcher import link_references
from deep_zotero.models import Chunk, ExtractedFigure, ExtractedTable


def _make_chunks(texts_with_pages):
    """Helper to build chunks from (text, page_num) pairs."""
    chunks = []
    offset = 0
    for i, (text, page_num) in enumerate(texts_with_pages):
        chunks.append(Chunk(
            text=text,
            chunk_index=i,
            page_num=page_num,
            char_start=offset,
            char_end=offset + len(text),
        ))
        offset += len(text) + 1  # +1 for join newline
    return chunks, "\n".join(t for t, _ in texts_with_pages)


def _table(number, page_num=1):
    return ExtractedTable(
        page_num=page_num, table_index=0, bbox=(0, 0, 1, 1), headers=["A"], rows=[["1"]], number=number,
    )


def _link(texts_with_pages, *, tables=(), figures=()):
    chunks, full_markdown = _make_chunks(texts_with_pages)
    link_references(full_markdown, chunks, list(tables), list(figures))


@pytest.mark.parametrize("number, mention", [
    ("1", "As shown in Table 1, the results are significant."),
    ("II", "TABLE II lists the results."),
    ("A1", "See Table A1."),
    ("13.2", "See Table 13.2."),
    ("4", "See Tables 4 and 5."),
    ("4", "See Tab. 4a."),
])
def test_table_is_linked_to_the_text_that_mentions_its_number(number, mention):
    table = _table(number)
    _link([("Introduction.", 1), (mention, 2), ("Conclusion.", 3)], tables=[table])

    assert table.reference_chunk == 1
    assert table.reference_context == mention


@pytest.mark.parametrize("number, mention", [
    ("1", "See Table 12."), ("1", "See Table 1.2."), ("I", "See Table II."), ("1", "See Table A1."),
    ("1", "See Figure 1."),
])
def test_another_number_is_not_a_mention(number, mention):
    table = _table(number)
    _link([("Introduction.", 1), (mention, 2)], tables=[table])

    assert table.reference_chunk == 0


@pytest.mark.parametrize("mention", ["Figure 3 shows it.", "(Fig. 3)", "Figs. 3 and 4", "Fig 3b"])
def test_figure_is_linked_to_the_text_that_mentions_its_number(mention):
    figure = ExtractedFigure(page_num=1, figure_index=0, bbox=(0, 0, 1, 1), caption="Fig. 3. Plot", number="3")
    _link([("Introduction.", 1), (mention, 2)], figures=[figure])

    assert figure.reference_chunk == 1


@pytest.mark.parametrize("number", ["1", ""])
def test_table_without_a_mention_is_linked_to_its_page(number):
    table = _table(number, page_num=2)
    _link([("Page one.", 1), ("Page two.", 2), ("More of page two.", 2)], tables=[table])

    assert table.reference_chunk == 1


def test_no_text_leaves_a_table_without_a_link():
    table = _table("1")
    link_references("", [], [table], [])

    assert table.reference_chunk == -1
    assert table.reference_context is None


def test_figure_searchable_text_includes_context():
    """to_searchable_text includes reference_context when set."""
    fig = ExtractedFigure(
        page_num=1, figure_index=0, bbox=(0, 0, 1, 1),
        caption="Figure 1. Architecture diagram",
        reference_context="The architecture shown in Figure 1 demonstrates the layered approach.",
    )
    text = fig.to_searchable_text()
    assert "Figure 1. Architecture diagram" in text
    assert "layered approach" in text


def test_figure_searchable_text_without_context():
    """to_searchable_text works normally without reference_context."""
    fig = ExtractedFigure(
        page_num=1, figure_index=0, bbox=(0, 0, 1, 1),
        caption="Figure 1. Architecture diagram",
    )
    text = fig.to_searchable_text()
    assert text == "Figure 1. Architecture diagram"
