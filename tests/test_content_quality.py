"""Unit tests for content quality detection functions."""
from deep_zotero.pdf_processor import (
    _detect_garbled_spacing,
    _detect_interleaved_chars,
    _detect_encoding_artifacts,
    _check_content_readability,
    _normalize_ligatures,
    SYNTHETIC_CAPTION_PREFIX,
)
from deep_zotero.feature_extraction.postprocessors.cell_cleaning import (
    _looks_numeric,
)
from deep_zotero.models import ExtractedTable


# ---- _detect_garbled_spacing ----

class TestDetectGarbledSpacing:

    def test_normal_text_not_garbled(self):
        ok, _ = _detect_garbled_spacing("The quick brown fox jumps over the lazy dog")
        assert not ok

    def test_merged_words_flagged(self):
        # Simulate merged words (no spaces) — avg word length >> 25
        ok, reason = _detect_garbled_spacing(
            "ThisisaveryverylongstringwithnospacesthatrepresentsgarbageextractedPDFtext"
        )
        assert ok
        assert "avg word length" in reason

    def test_empty_text_not_garbled(self):
        ok, _ = _detect_garbled_spacing("")
        assert not ok

    def test_whitespace_only_not_garbled(self):
        ok, _ = _detect_garbled_spacing("   \n\t  ")
        assert not ok

    def test_short_words_pass(self):
        ok, _ = _detect_garbled_spacing("a b c d e f g h i j")
        assert not ok

    def test_borderline_passes(self):
        # 24 char word — just under threshold
        ok, _ = _detect_garbled_spacing("abcdefghijklmnopqrstuvwx normal words here")
        assert not ok

    def test_greek_letters_not_flagged(self):
        """Cells with Greek characters are technical content, not garbled."""
        ok, _ = _detect_garbled_spacing("sπ,τ=1averylongmathexpressionwithgreek")
        assert not ok

    def test_math_operators_not_flagged(self):
        """Cells with math operators (=, ±, ×) are technical content."""
        ok, _ = _detect_garbled_spacing("0992±0013iverylongconcatenatedfiltercoeff")
        assert not ok

    def test_superscripts_not_flagged(self):
        ok, _ = _detect_garbled_spacing("thisIsAVeryLongCellWith²exponents³")
        assert not ok


# ---- _detect_interleaved_chars ----

class TestDetectInterleavedChars:

    def test_normal_text_not_interleaved(self):
        ok, _ = _detect_interleaved_chars("The quick brown fox jumps over the lazy dog")
        assert not ok

    def test_interleaved_flagged(self):
        # >40% single alpha-char tokens
        ok, reason = _detect_interleaved_chars("a b c d e f g h real word here")
        assert ok
        assert "single alpha chars" in reason

    def test_leading_decimals_not_flagged(self):
        """Cells with leading-decimal numbers should not be flagged."""
        ok, _ = _detect_interleaved_chars(".906 .870 , . .432 .123 .456 .789")
        assert not ok

    def test_math_notation_sparse_not_flagged(self):
        """Single-letter variables diluted by normal words pass."""
        ok, _ = _detect_interleaved_chars("C × A × V → R states of the world")
        assert not ok

    def test_empty_not_interleaved(self):
        ok, _ = _detect_interleaved_chars("")
        assert not ok

    def test_too_few_tokens_not_flagged(self):
        # <5 tokens — not flagged even if all single chars
        ok, _ = _detect_interleaved_chars("a b c d")
        assert not ok

    def test_normal_sentence_passes(self):
        ok, _ = _detect_interleaved_chars("Heart rate variability is a measure of autonomic function")
        assert not ok


# ---- _detect_encoding_artifacts ----

class TestDetectEncodingArtifacts:

    def test_clean_text_no_artifacts(self):
        ok, found = _detect_encoding_artifacts("Figure 1. Normal caption text")
        assert not ok
        assert found == []

    def test_fi_ligature_detected(self):
        ok, found = _detect_encoding_artifacts("The \ufb01rst finding shows")
        assert ok
        assert "\ufb01" in found

    def test_fl_ligature_detected(self):
        ok, found = _detect_encoding_artifacts("The \ufb02ow rate was")
        assert ok
        assert "\ufb02" in found

    def test_ffi_ligature_detected(self):
        ok, found = _detect_encoding_artifacts("The e\ufb03cient method")
        assert ok
        assert "\ufb03" in found

    def test_empty_text_no_artifacts(self):
        ok, found = _detect_encoding_artifacts("")
        assert not ok
        assert found == []

    def test_multiple_ligatures(self):
        ok, found = _detect_encoding_artifacts("The \ufb01rst \ufb02ow was e\ufb03cient")
        assert ok
        assert len(found) == 3


# ---- _check_content_readability ----

class TestCheckContentReadability:

    def _make_table(self, rows, caption=None, headers=None):
        return ExtractedTable(
            page_num=1,
            table_index=0,
            bbox=(0, 0, 100, 100),
            headers=headers or [],
            rows=rows,
            caption=caption,
        )

    def test_clean_table_passes(self):
        table = self._make_table(
            [["Cell A", "Cell B"], ["Value 1", "Value 2"]],
            caption="Table 1. Results",
        )
        rpt = _check_content_readability(table)
        assert rpt["garbled_cells"] == 0
        assert rpt["interleaved_cells"] == 0
        assert not rpt["encoding_artifacts"]
        assert rpt["details"] == []

    def test_garbled_cell_detected(self):
        table = self._make_table(
            [["ThisisaveryverylongstringwithnospacesthatrepresentsgarbageextractedPDFtext", "OK"]],
        )
        rpt = _check_content_readability(table)
        assert rpt["garbled_cells"] >= 1

    def test_interleaved_cell_detected(self):
        table = self._make_table(
            [["a b c d e f g h real word", "OK"]],
        )
        rpt = _check_content_readability(table)
        assert rpt["interleaved_cells"] >= 1

    def test_encoding_artifact_in_caption(self):
        table = self._make_table(
            [["Cell", "Cell"]],
            caption="Table 1. The \ufb01rst finding",
        )
        rpt = _check_content_readability(table)
        assert rpt["encoding_artifacts"]

    def test_no_caption_no_encoding_check(self):
        table = self._make_table(
            [["Cell", "Cell"]],
            caption=None,
        )
        rpt = _check_content_readability(table)
        assert not rpt["encoding_artifacts"]


# ---- _normalize_ligatures ----

class TestNormalizeLigatures:

    def test_fi_ligature(self):
        assert _normalize_ligatures("The \ufb01rst \ufb01nding") == "The first finding"

    def test_fl_ligature(self):
        assert _normalize_ligatures("The \ufb02ow rate") == "The flow rate"

    def test_ffi_ligature(self):
        assert _normalize_ligatures("e\ufb03cient") == "efficient"

    def test_ffl_ligature(self):
        assert _normalize_ligatures("ba\ufb04e") == "baffle"

    def test_ff_ligature(self):
        assert _normalize_ligatures("co\ufb00ee") == "coffee"

    def test_multiple_ligatures(self):
        assert _normalize_ligatures("The \ufb01rst \ufb02ow was e\ufb03cient") == "The first flow was efficient"

    def test_none_passthrough(self):
        assert _normalize_ligatures(None) is None

    def test_empty_passthrough(self):
        assert _normalize_ligatures("") == ""

    def test_clean_text_unchanged(self):
        text = "Normal text without ligatures"
        assert _normalize_ligatures(text) == text


# ---- SYNTHETIC_CAPTION_PREFIX ----

class TestSyntheticCaptionPrefix:

    def test_prefix_value(self):
        """Ensure the prefix is stable for downstream checks."""
        assert SYNTHETIC_CAPTION_PREFIX == "Uncaptioned "
# ---- _looks_numeric ----

class TestLooksNumeric:

    def test_plain_integer(self):
        assert _looks_numeric("42") is True

    def test_decimal(self):
        assert _looks_numeric("3.14") is True

    def test_leading_dot(self):
        assert _looks_numeric(".4198") is True

    def test_negative(self):
        assert _looks_numeric("-3.14") is True

    def test_with_stat_marker(self):
        assert _looks_numeric("0.4198*") is True

    def test_with_dagger(self):
        assert _looks_numeric("0.512\u2020") is True

    def test_multi_value(self):
        assert _looks_numeric(".9931 .1789") is True

    def test_text_not_numeric(self):
        assert _looks_numeric("hello") is False

    def test_dotfile_not_numeric(self):
        assert _looks_numeric(".gitignore") is False

    def test_empty(self):
        assert _looks_numeric("") is False
