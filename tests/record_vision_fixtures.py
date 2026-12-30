"""Record live vision answers into tests/fixtures/vision_responses.json.

You need these answers to test figures and tables offline. The replay in conftest
sends them through the real request and parsing code.

Record again after you change the prompt, the model or how pages are rendered. A test
raises a KeyError with the request ID if an answer is missing.

    .venv/Scripts/python.exe tests/record_vision_fixtures.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).parent
_PAPERS_DIR = _TESTS_DIR / "fixtures" / "papers"
_OUT_PATH = _TESTS_DIR / "fixtures" / "vision_responses.json"
_PAPER_NAMES = ["noname1.pdf", "noname2.pdf", "noname3.pdf"]


def _resolve_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    config_path = Path(
        os.environ.get("DEEP_ZOTERO_CONFIG", _TESTS_DIR.parent / "config.json")
    )
    if config_path.exists():
        key = json.loads(config_path.read_text(encoding="utf-8")).get("anthropic_api_key")
        if key:
            return key
    print(
        "ERROR: no Anthropic API key. Set ANTHROPIC_API_KEY or put "
        "anthropic_api_key in config.json.",
        file=sys.stderr,
    )
    sys.exit(1)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from deep_zotero.feature_extraction.vision_api import VisionAPI
    from deep_zotero.pdf_processor import extract_document
    from deep_zotero.visuals import resolve_pending_vision

    recorded: dict[str, str] = {}

    class RecordingVisionAPI(VisionAPI):
        """VisionAPI that keeps every answer, by request ID."""

        def _submit_and_poll(self, requests, **kwargs):
            answers = super()._submit_and_poll(requests, **kwargs)
            recorded.update(answers)
            return answers

    api = RecordingVisionAPI(
        api_key=_resolve_api_key(),
        cost_log_path=_TESTS_DIR / "_record_vision_costs.json",
    )

    # Stems, not filenames: the doc key lands in the Batch API custom_id, which
    # must match ^[a-zA-Z0-9_-]{1,64}$ — a dot 400s the request.
    extractions = {}
    for name in _PAPER_NAMES:
        pdf = _PAPERS_DIR / name
        if not pdf.exists():
            print(f"ERROR: missing fixture PDF {pdf}", file=sys.stderr)
            return 1
        print(f"Extracting {name}...")
        extractions[pdf.stem] = extract_document(pdf, vision_api=api)

    print("\nSubmitting vision batches (this can take 10-30 minutes)...")
    resolve_pending_vision(extractions, vision_api=api)

    _OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _OUT_PATH.write_text(
        json.dumps(recorded, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    print(f"\nRecorded {len(recorded)} answers to {_OUT_PATH}")
    for stem, ext in extractions.items():
        print(f"  {stem}: {len(ext.figures)} figures, {len(ext.tables)} tables, grade {ext.completeness.grade}")
    print(f"  session cost: ${api.session_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
