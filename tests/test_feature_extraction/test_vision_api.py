"""Tests for vision_api.py."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from deep_zotero.feature_extraction.page_vision import PageSpec
from deep_zotero.feature_extraction.vision_api import (
    VisionAPI,
    TableVisionSpec,
    _CUSTOM_ID_RE,
    build_custom_id,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_api(cache: bool = True) -> VisionAPI:
    """Construct a VisionAPI without a real Anthropic client."""
    with patch("deep_zotero.feature_extraction.vision_api.anthropic") as mock_anthropic:
        mock_anthropic.Anthropic.return_value = MagicMock()
        api = VisionAPI(api_key="test-key", cache=cache)
    return api


def _make_spec(table_id: str = "5SIZVS65_table_1") -> TableVisionSpec:
    return TableVisionSpec(
        table_id=table_id,
        pdf_path=Path("/fake/paper.pdf"),
        page_num=1,
        bbox=(10.0, 20.0, 200.0, 400.0),
        raw_text="Col1 Col2\nval1 val2",
        caption="Table 1. Results",
        garbled=False,
    )


def _valid_json_response() -> str:
    return json.dumps({
        "table_label": "Table 1",
        "caption": "Table 1. Results",
        "is_incomplete": False,
        "incomplete_reason": "",
        "headers": ["Col1", "Col2"],
        "rows": [["val1", "val2"]],
        "footnotes": "",
        "recrop": {"needed": False, "bbox_pct": [0, 0, 100, 100]},
    })


# ---------------------------------------------------------------------------
# TestPrepareTable
# ---------------------------------------------------------------------------

class TestPrepareTable:

    def test_returns_list_of_pairs(self):
        """_prepare_table returns a list with one tuple; second element is 'image/png'."""
        api = _make_api()
        spec = _make_spec()

        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)

        with patch("deep_zotero.feature_extraction.vision_api.pymupdf") as mock_pymupdf, \
             patch("deep_zotero.feature_extraction.vision_api.render_table_region") as mock_render:
            mock_pymupdf.open.return_value = mock_doc
            mock_render.return_value = [(b"fake_png", "image/png")]

            result = api._prepare_table(spec)

        assert len(result) == 1
        assert result[0][1] == "image/png"

    def test_base64_encoded(self):
        """First element of each tuple must be valid base64."""
        api = _make_api()
        spec = _make_spec()

        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)

        with patch("deep_zotero.feature_extraction.vision_api.pymupdf") as mock_pymupdf, \
             patch("deep_zotero.feature_extraction.vision_api.render_table_region") as mock_render:
            mock_pymupdf.open.return_value = mock_doc
            mock_render.return_value = [(b"fake_png_bytes", "image/png")]

            result = api._prepare_table(spec)

        # Must not raise
        decoded = base64.b64decode(result[0][0])
        assert decoded == b"fake_png_bytes"

    def test_multi_strip(self):
        """When render_table_region returns 2 strips, _prepare_table returns 2 tuples."""
        api = _make_api()
        spec = _make_spec()

        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)

        with patch("deep_zotero.feature_extraction.vision_api.pymupdf") as mock_pymupdf, \
             patch("deep_zotero.feature_extraction.vision_api.render_table_region") as mock_render:
            mock_pymupdf.open.return_value = mock_doc
            mock_render.return_value = [
                (b"strip1", "image/png"),
                (b"strip2", "image/png"),
            ]

            result = api._prepare_table(spec)

        assert len(result) == 2
        assert result[0][1] == "image/png"
        assert result[1][1] == "image/png"
        # Both must be valid base64
        assert base64.b64decode(result[0][0]) == b"strip1"
        assert base64.b64decode(result[1][0]) == b"strip2"

    def test_document_closed(self):
        """PDF document's .close() must be called exactly once, even if rendering raises."""
        api = _make_api()
        spec = _make_spec()

        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)

        with patch("deep_zotero.feature_extraction.vision_api.pymupdf") as mock_pymupdf, \
             patch("deep_zotero.feature_extraction.vision_api.render_table_region") as mock_render:
            mock_pymupdf.open.return_value = mock_doc
            mock_render.return_value = [(b"data", "image/png")]

            api._prepare_table(spec)

        mock_doc.close.assert_called_once()

    def test_document_closed_on_render_error(self):
        """PDF document's .close() must be called even when render_table_region raises."""
        api = _make_api()
        spec = _make_spec()

        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)

        with patch("deep_zotero.feature_extraction.vision_api.pymupdf") as mock_pymupdf, \
             patch("deep_zotero.feature_extraction.vision_api.render_table_region") as mock_render:
            mock_pymupdf.open.return_value = mock_doc
            mock_render.side_effect = RuntimeError("render failed")

            with pytest.raises(RuntimeError):
                api._prepare_table(spec)

        mock_doc.close.assert_called_once()


# ---------------------------------------------------------------------------
# TestBuildRequest
# ---------------------------------------------------------------------------

class TestBuildRequest:

    def _build(self, spec: TableVisionSpec | None = None,
               images: list | None = None,
               cache: bool = True) -> dict:
        api = _make_api(cache=cache)
        if spec is None:
            spec = _make_spec()
        if images is None:
            images = [(base64.b64encode(b"img").decode("ascii"), "image/png")]
        return api._build_request(spec, images)

    def test_custom_id_format(self):
        """custom_id must be '{table_id}__transcriber'."""
        spec = _make_spec("5SIZVS65_table_1")
        request = self._build(spec=spec)
        assert request["custom_id"] == "5SIZVS65_table_1__transcriber"

    def test_system_prompt_cache_control(self):
        """With cache=True, system block must have cache_control == {'type': 'ephemeral'}."""
        request = self._build(cache=True)
        system = request["params"]["system"]
        assert len(system) == 1
        assert system[0]["cache_control"] == {"type": "ephemeral"}

    def test_no_cache_control_when_disabled(self):
        """With cache=False, system block must not have 'cache_control'."""
        request = self._build(cache=False)
        system = request["params"]["system"]
        assert len(system) == 1
        assert "cache_control" not in system[0]

    def test_user_content_structure(self):
        """1 image: user_content has 2 blocks — text first, then image; image has source.type='base64'."""
        b64 = base64.b64encode(b"img_data").decode("ascii")
        request = self._build(images=[(b64, "image/png")])
        user_content = request["params"]["messages"][0]["content"]

        assert len(user_content) == 2
        assert user_content[0]["type"] == "text"
        assert user_content[1]["type"] == "image"
        assert user_content[1]["source"]["type"] == "base64"

    def test_user_content_text_contains_raw_text(self):
        """The text block must contain the raw_text from the spec."""
        spec = _make_spec()
        request = self._build(spec=spec)
        user_content = request["params"]["messages"][0]["content"]
        assert spec.raw_text in user_content[0]["text"]

    def test_multi_image_content(self):
        """2 images: user_content has 3 blocks — 1 text + 2 images in order."""
        b64a = base64.b64encode(b"img_a").decode("ascii")
        b64b = base64.b64encode(b"img_b").decode("ascii")
        request = self._build(images=[(b64a, "image/png"), (b64b, "image/png")])
        user_content = request["params"]["messages"][0]["content"]

        assert len(user_content) == 3
        assert user_content[0]["type"] == "text"
        assert user_content[1]["type"] == "image"
        assert user_content[1]["source"]["data"] == b64a
        assert user_content[2]["type"] == "image"
        assert user_content[2]["source"]["data"] == b64b

    def test_model_matches_init(self):
        """params.model must match the model passed to __init__."""
        with patch("deep_zotero.feature_extraction.vision_api.anthropic") as mock_anthropic:
            mock_anthropic.Anthropic.return_value = MagicMock()
            api = VisionAPI(api_key="test-key", model="claude-haiku-4-5-20251001")
        images = [(base64.b64encode(b"img").decode("ascii"), "image/png")]
        request = api._build_request(_make_spec(), images)
        assert request["params"]["model"] == api._model

    def test_garbled_warning_in_context(self):
        """With garbled=True, user content text block must contain 'GARBLED SYMBOL ENCODING'."""
        spec = TableVisionSpec(
            table_id="tbl_garbled",
            pdf_path=Path("/fake/paper.pdf"),
            page_num=1,
            bbox=(0.0, 0.0, 100.0, 200.0),
            raw_text="some garbled text",
            caption=None,
            garbled=True,
        )
        request = self._build(spec=spec)
        user_content = request["params"]["messages"][0]["content"]
        assert "GARBLED SYMBOL ENCODING" in user_content[0]["text"]


# ---------------------------------------------------------------------------
# TestExtractTablesBatch
# ---------------------------------------------------------------------------

class TestExtractTablesBatch:

    def test_empty_specs(self):
        """extract_tables_batch([]) must return []."""
        api = _make_api()
        result = api.extract_tables_batch([])
        assert result == []

    def test_successful_extraction(self):
        """2 specs: returns 2 AgentResponse objects both with parse_success=True."""
        api = _make_api()
        spec1 = _make_spec("paper_table_1")
        spec2 = _make_spec("paper_table_2")

        valid_json = _valid_json_response()
        submit_results = {
            "paper_table_1__transcriber": valid_json,
            "paper_table_2__transcriber": valid_json,
        }

        with patch.object(api, "_prepare_table", return_value=[(base64.b64encode(b"img").decode("ascii"), "image/png")]), \
             patch.object(api, "_submit_and_poll", return_value=submit_results):
            responses = api.extract_tables_batch([spec1, spec2])

        assert len(responses) == 2
        assert responses[0].parse_success is True
        assert responses[1].parse_success is True
        assert responses[0].headers == ["Col1", "Col2"]
        assert responses[0].rows == [["val1", "val2"]]

    def test_missing_result(self):
        """When a spec's result is absent, that response has parse_success=False."""
        api = _make_api()
        spec1 = _make_spec("paper_table_1")
        spec2 = _make_spec("paper_table_2")

        submit_results = {
            "paper_table_1__transcriber": _valid_json_response(),
            # spec2 is missing
        }

        with patch.object(api, "_prepare_table", return_value=[(base64.b64encode(b"img").decode("ascii"), "image/png")]), \
             patch.object(api, "_submit_and_poll", return_value=submit_results):
            responses = api.extract_tables_batch([spec1, spec2])

        assert len(responses) == 2
        assert responses[0].parse_success is True
        assert responses[1].parse_success is False
        assert responses[1].headers == []
        assert responses[1].rows == []

    def test_result_order_matches_input(self):
        """Output order must match input order regardless of dict iteration order."""
        api = _make_api()
        spec_a = _make_spec("A")
        spec_b = _make_spec("B")
        spec_c = _make_spec("C")

        def make_json(label: str) -> str:
            return json.dumps({
                "table_label": label,
                "caption": f"Table {label}",
                "is_incomplete": False,
                "incomplete_reason": "",
                "headers": [label],
                "rows": [[label]],
                "footnotes": "",
                "recrop": {"needed": False, "bbox_pct": [0, 0, 100, 100]},
            })

        # Return results in reversed order (C, B, A) as dict
        submit_results = {
            "C__transcriber": make_json("C"),
            "B__transcriber": make_json("B"),
            "A__transcriber": make_json("A"),
        }

        with patch.object(api, "_prepare_table", return_value=[(base64.b64encode(b"img").decode("ascii"), "image/png")]), \
             patch.object(api, "_submit_and_poll", return_value=submit_results):
            responses = api.extract_tables_batch([spec_a, spec_b, spec_c])

        assert len(responses) == 3
        # Output must be A, B, C order (matching input)
        assert responses[0].headers == ["A"]
        assert responses[1].headers == ["B"]
        assert responses[2].headers == ["C"]

    def test_calls_prepare_and_build(self):
        """_prepare_table and _build_request must each be called once for a single spec."""
        api = _make_api()
        spec = _make_spec()

        fake_images = [(base64.b64encode(b"img").decode("ascii"), "image/png")]
        fake_request = {
            "custom_id": f"{spec.table_id}__transcriber",
            "params": {"model": "claude-haiku-4-5-20251001", "max_tokens": 4096,
                       "system": [], "messages": []},
        }

        with patch.object(api, "_prepare_table", return_value=fake_images) as mock_prepare, \
             patch.object(api, "_build_request", return_value=fake_request) as mock_build, \
             patch.object(api, "_submit_and_poll", return_value={
                 f"{spec.table_id}__transcriber": _valid_json_response()
             }):
            api.extract_tables_batch([spec])

        mock_prepare.assert_called_once_with(spec)
        mock_build.assert_called_once_with(spec, fake_images)


# ---------------------------------------------------------------------------
# custom_id hardening
# ---------------------------------------------------------------------------

class TestBuildCustomId:
    def test_plain_ids_pass_through(self):
        assert build_custom_id("5SIZVS65__p3_t0") == "5SIZVS65__p3_t0__transcriber"

    @pytest.mark.parametrize("table_id", [
        "noname1.pdf__p8_t0",          # dot — the Batch API rejects it
        "my paper__p1_t0",             # space
        "café/note__p1_t0",            # non-ascii and slash
        "a+b=c__p1_t0",                # punctuation
    ])
    def test_illegal_characters_are_sanitised(self, table_id):
        assert _CUSTOM_ID_RE.match(build_custom_id(table_id))

    def test_over_long_ids_are_truncated_to_the_limit(self):
        cid = build_custom_id("x" * 200)
        assert len(cid) == 64
        assert _CUSTOM_ID_RE.match(cid)

    def test_distinct_long_ids_do_not_collide(self):
        a = build_custom_id("y" * 100 + "_a")
        b = build_custom_id("y" * 100 + "_b")
        assert a != b

    def test_is_deterministic(self):
        assert build_custom_id("noname1.pdf__p8_t0") == build_custom_id("noname1.pdf__p8_t0")

    def test_role_is_included(self):
        assert build_custom_id("t1", "recrop") != build_custom_id("t1", "transcriber")


class TestValidateCustomIds:
    def test_accepts_generated_ids(self):
        reqs = [{"custom_id": build_custom_id(f"doc__p1_t{i}")} for i in range(3)]
        VisionAPI._validate_custom_ids(reqs)

    def test_rejects_illegal_id_naming_the_index(self):
        reqs = [{"custom_id": "ok_1"}, {"custom_id": "bad.id"}]
        with pytest.raises(ValueError, match=r"requests\[1\]"):
            VisionAPI._validate_custom_ids(reqs)

    def test_rejects_over_long_id(self):
        with pytest.raises(ValueError):
            VisionAPI._validate_custom_ids([{"custom_id": "a" * 65}])

    def test_rejects_duplicates(self):
        reqs = [{"custom_id": "same"}, {"custom_id": "same"}]
        with pytest.raises(ValueError, match="Duplicate"):
            VisionAPI._validate_custom_ids(reqs)

    def test_create_batch_validates_before_calling_the_api(self):
        api = _make_api()
        api._client = MagicMock()

        with pytest.raises(ValueError):
            api._create_batch([{"custom_id": "bad.id"}])

        api._client.messages.batches.create.assert_not_called()


class TestCostAttribution:
    def test_table_id_keeps_its_doc_prefix(self, tmp_path):
        """cid.split('__')[0] would record the doc key as the table_id."""
        api = _make_api()
        api._cost_log_path = tmp_path / "costs.json"

        cid = build_custom_id("noname2__p8_t0")
        usage = MagicMock(input_tokens=10, output_tokens=20,
                          cache_creation_input_tokens=0, cache_read_input_tokens=0)
        message = MagicMock(usage=usage)
        message.content = [
            MagicMock(type="thinking", text="not the answer"),
            MagicMock(type="text", text=_valid_json_response()),
        ]
        result = MagicMock(custom_id=cid)
        result.result = MagicMock(type="succeeded", message=message)

        api._client.messages.batches.retrieve.return_value = MagicMock(processing_status="ended")
        api._client.messages.batches.results.return_value = [result]

        with patch("deep_zotero.feature_extraction.vision_api.time.sleep"):
            api._poll_batch("batch_1", expected_count=1)

        entries = json.loads(api._cost_log_path.read_text(encoding="utf-8"))
        assert entries[0]["table_id"] == "noname2__p8_t0"
        assert entries[0]["agent_role"] == "transcriber"


class TestSubmitAndPoll:
    @staticmethod
    def _run(requests, **kwargs):
        """Return the answers, the size of each batch, and the order of the API calls."""
        api = _make_api()
        batches, calls = [], []

        def create(batch):
            batches.append(list(batch))
            calls.append("submit")
            return str(len(batches) - 1)

        def poll(batch_id, _count):
            calls.append("poll")
            return {r["custom_id"]: "ok" for r in batches[int(batch_id)]}

        with patch.object(api, "_create_batch", create), patch.object(api, "_poll_batch", poll):
            answers = api._submit_and_poll(requests, **kwargs)
        return answers, [len(b) for b in batches], calls

    def test_requests_are_split_by_size_and_all_submitted_before_waiting(self):
        requests = [{"custom_id": f"r{i}", "params": "x" * 100} for i in range(5)]
        size = len(json.dumps(requests[0]))

        answers, sizes, calls = self._run(iter(requests), max_batch_bytes=2 * size)

        assert sizes == [2, 2, 1]
        assert calls == ["submit"] * 3 + ["poll"] * 3
        assert set(answers) == {r["custom_id"] for r in requests}

    def test_no_requests_make_no_batch(self):
        assert self._run([]) == ({}, [], [])


class TestLocateItems:
    @pytest.fixture
    def specs(self, tmp_path):
        path = tmp_path / "paper.pdf"
        with pymupdf.open() as doc:
            for _ in range(2):
                doc.new_page(width=600, height=800)
            doc.save(str(path))
        return [PageSpec(f"doc__page{n}", path, n) for n in (1, 2)]

    @staticmethod
    def _answer(box=(100, 200, 300, 400), caption="Fig. 1.\nA  plot", neighbours=False, zooms=()):
        return json.dumps({
            "items": [{
                "kind": "figure", "box": box, "caption": caption, "caption_box": [],
                "number": "1", "continues_previous": False,
            }],
            "see_neighbours": neighbours,
            "zoom_boxes": list(zooms),
        })

    def test_boxes_are_returned_in_page_coordinates(self, specs):
        api = _make_api()

        def submit(requests):
            answers = {}
            for request in requests:
                [image, _text] = request["params"]["messages"][0]["content"]
                pixmap = pymupdf.Pixmap(base64.b64decode(image["source"]["data"]))
                box = (0, 0, pixmap.width, pixmap.height)
                answers[request["custom_id"]] = self._answer(box)
            return answers

        with patch.object(api, "_submit_and_poll", submit):
            located = api.locate_items_batch(specs)

        for [item] in located:
            assert item.bbox == pytest.approx((0, 0, 600, 800), abs=1)
            assert item.caption == "Fig. 1. A plot"
            assert item.caption_bbox is None

    def test_only_a_failed_page_is_sent_again(self, specs):
        api = _make_api()
        sent = []

        def submit(requests):
            requests = list(requests)
            sent.append([r["custom_id"] for r in requests])
            # Answer the second page only when it is sent again.
            return {
                r["custom_id"]: self._answer() if i == 0 else "not JSON"
                for i, r in enumerate(requests)
            }

        with patch.object(api, "_submit_and_poll", submit):
            located = api.locate_items_batch(specs)

        assert [len(ids) for ids in sent] == [2, 1]
        assert all(located)

    def test_page_that_always_fails_is_none(self, specs):
        api = _make_api()
        with patch.object(api, "_submit_and_poll", lambda requests: {} if list(requests) else {}):
            assert api.locate_items_batch(specs) == [None, None]

    def _ask(self, specs, first, second):
        """Return the located items, and the requests of the second turn."""
        api = _make_api()
        turns = []

        def submit(requests):
            turns.append(list(requests))
            answer = first if len(turns) == 1 else second
            return {r["custom_id"]: answer for r in turns[-1]} if answer else {}

        with patch.object(api, "_submit_and_poll", submit):
            return api.locate_items_batch(specs), turns[1:]

    def test_clear_page_gets_one_turn(self, specs):
        _located, later_turns = self._ask(specs, self._answer(), None)

        assert later_turns == []

    def test_neighbouring_pages_are_sent_when_asked_for(self, specs):
        located, [requests] = self._ask(
            specs, self._answer(neighbours=True), self._answer(caption="Fig. 1. Better"),
        )

        assert [[i.caption for i in items] for items in located] == [["Fig. 1. Better"]] * 2
        for request, name in zip(requests, ("next", "previous")):
            question, answer, extra = request["params"]["messages"]
            assert (question["role"], answer["role"], extra["role"]) == ("user", "assistant", "user")
            assert answer["content"] == self._answer(neighbours=True)
            # Expect one neighbour because the document has two pages.
            assert [c["type"] for c in extra["content"]] == ["text", "image", "text"]
            assert name in extra["content"][0]["text"]

    def test_enlarged_area_has_a_higher_resolution(self, specs):
        box = (100, 200, 500, 400)
        _located, [requests] = self._ask(specs[:1], self._answer(zooms=[box]), self._answer())

        image = requests[0]["params"]["messages"][2]["content"][1]
        pixmap = pymupdf.Pixmap(base64.b64decode(image["source"]["data"]))
        assert pixmap.width > box[2] - box[0]
        assert pixmap.width / pixmap.height == pytest.approx(2, rel=0.05)

    def test_first_answer_is_kept_if_the_second_turn_fails(self, specs):
        located, _ = self._ask(specs, self._answer(neighbours=True), None)

        assert [[i.caption for i in items] for items in located] == [["Fig. 1. A plot"]] * 2
