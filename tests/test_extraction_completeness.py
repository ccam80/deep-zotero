"""Tests for the counts and grade of an extraction."""
import pytest

from deep_zotero.models import ExtractedTable, ExtractionCompleteness
from deep_zotero.pdf_processor import _compute_completeness

PAPERS = ["noname1.pdf", "noname2.pdf", "noname3.pdf"]


@pytest.mark.parametrize("name", PAPERS)
def test_nothing_is_missing_from_the_fixture_papers(extracted_papers, name):
    found = extracted_papers[name].completeness

    assert found.tables_unread == 0
    assert found.failed_pages == 0
    assert found.duplicate_captions == 0
    assert found.tables_1x1 == 0
    assert found.sections_identified > 0


def _grade(**counts) -> str:
    fields = dict(
        text_pages=10, empty_pages=0, ocr_pages=0, figures_found=0, tables_found=0, sections_identified=3,
    )
    return ExtractionCompleteness(**{**fields, **counts}).grade


def test_grade_falls_as_more_is_missing():
    grades = [_grade(tables_found=10 - n, tables_unread=n) for n in range(11)]

    assert grades == sorted(grades)
    assert grades[0] < grades[1] < grades[-1]
    assert [_grade(failed_pages=n) for n in range(11)] == grades


def test_document_without_text_has_the_lowest_grade():
    assert _grade(text_pages=0, empty_pages=10) > _grade(failed_pages=10)


def test_document_without_sections_is_not_graded_highest():
    assert _grade(sections_identified=0) > _grade()


def test_continued_tables_are_not_counted_as_duplicate_captions():
    def table(**fields):
        return ExtractedTable(1, 0, (0, 0, 1, 1), ["A"], [["1"]], "Table 1. X (continued)", **fields)

    continued = [table(continues_previous=True) for _ in range(2)]
    repeated = [table() for _ in range(2)]

    assert _compute_completeness([], continued, [], {}).duplicate_captions == 0
    assert _compute_completeness([], repeated, [], {}).duplicate_captions == 1
