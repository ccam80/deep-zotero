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



# ---------------------------------------------------------------------------
# custom_id hardening
# ---------------------------------------------------------------------------

class TestBuildCustomId:
    def test_plain_ids_pass_through(self):
        assert build_custom_id("5SIZVS65__page3", "turn1") == "5SIZVS65__page3__turn1"

    @pytest.mark.parametrize("table_id", [
        "noname1.pdf__p8_t0",          # dot — the Batch API rejects it
        "my paper__p1_t0",             # space
        "café/note__p1_t0",            # non-ascii and slash
        "a+b=c__p1_t0",                # punctuation
    ])
    def test_illegal_characters_are_sanitised(self, table_id):
        assert _CUSTOM_ID_RE.match(build_custom_id(table_id, "turn1"))

    def test_over_long_ids_are_truncated_to_the_limit(self):
        cid = build_custom_id("x" * 200, "turn1")
        assert len(cid) == 64
        assert _CUSTOM_ID_RE.match(cid)

    def test_distinct_long_ids_do_not_collide(self):
        a = build_custom_id("y" * 100 + "_a", "turn1")
        b = build_custom_id("y" * 100 + "_b", "turn1")
        assert a != b

    def test_is_deterministic(self):
        assert build_custom_id("noname1.pdf__p8", "turn1") == build_custom_id("noname1.pdf__p8", "turn1")

    def test_role_is_included(self):
        assert build_custom_id("t1", "turn1") != build_custom_id("t1", "turn2")


class TestValidateCustomIds:
    def test_accepts_generated_ids(self):
        reqs = [{"custom_id": build_custom_id(f"doc__page{i}", "turn1")} for i in range(3)]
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

        cid = build_custom_id("noname2__page8", "turn2")
        usage = MagicMock(input_tokens=10, output_tokens=20,
                          cache_creation_input_tokens=0, cache_read_input_tokens=0)
        message = MagicMock(usage=usage)
        message.content = [
            MagicMock(type="thinking", text="not the answer"),
            MagicMock(type="text", text="{}"),
        ]
        result = MagicMock(custom_id=cid)
        result.result = MagicMock(type="succeeded", message=message)

        api._client.messages.batches.retrieve.return_value = MagicMock(processing_status="ended")
        api._client.messages.batches.results.return_value = [result]

        with patch("deep_zotero.feature_extraction.vision_api.time.sleep"):
            api._poll_batch("batch_1", expected_count=1)

        entries = json.loads(api._cost_log_path.read_text(encoding="utf-8"))
        assert entries[0]["table_id"] == "noname2__page8"
        assert entries[0]["agent_role"] == "turn2"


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


class TestReadPages:
    @pytest.fixture
    def specs(self, tmp_path):
        path = tmp_path / "paper.pdf"
        with pymupdf.open() as doc:
            for n in range(3):
                doc.new_page(width=600, height=800).insert_text((100, 100), f"Words on page {n + 1}")
            doc.save(str(path))
        return [PageSpec(f"doc__page{n}", path, n) for n in (1, 2, 3)]

    @staticmethod
    def _answer(box=(100, 200, 300, 400), caption="Fig. 1.\nA  plot", turn=0, pages=(), zooms=(), rows=()):
        return json.dumps({
            "turn": turn,
            "items": [{
                "kind": "table" if rows else "figure", "box": box, "caption": caption,
                "caption_box": [], "number": "1", "continued": False,
                "rows": list(rows), "notes": "",
            }],
            "pages": list(pages),
            "zooms": [{"box": box, "turn": turn} for box, turn in zooms],
        })

    @staticmethod
    def _image(block: dict) -> pymupdf.Pixmap:
        return pymupdf.Pixmap(base64.b64decode(block["source"]["data"]))

    def _ask(self, specs, *answers):
        """Return the items read, and the requests of each round after the first.

        Pass one answer for each round, or None for a round without answers.
        """
        api = _make_api()
        rounds = []

        def submit(requests):
            rounds.append(list(requests))
            answer = answers[len(rounds) - 1] if len(rounds) <= len(answers) else None
            return {r["custom_id"]: answer for r in rounds[-1]} if answer else {}

        with patch.object(api, "_submit_and_poll", submit):
            return api.read_pages_batch(specs), rounds[1:]

    def test_boxes_are_returned_in_page_coordinates(self, specs):
        api = _make_api()

        def submit(requests):
            answers = {}
            for request in requests:
                [image, _text] = request["params"]["messages"][0]["content"]
                pixmap = self._image(image)
                answers[request["custom_id"]] = self._answer((0, 0, pixmap.width, pixmap.height))
            return answers

        with patch.object(api, "_submit_and_poll", submit):
            read = api.read_pages_batch(specs)

        for [item] in read:
            assert item.bbox == pytest.approx((0, 0, 600, 800), abs=1)
            assert item.caption == "Fig. 1. A plot"
            assert item.caption_bbox is None

    def test_page_is_sent_with_its_number_and_stored_text(self, specs):
        _read, [again] = self._ask(specs[1:2], None, self._answer())

        text = again[0]["params"]["messages"][0]["content"][1]["text"]
        assert "page 2 of 3" in text
        assert "Words on page 2" in text

    def test_cells_of_a_table_are_returned_as_given(self, specs):
        rows = [["Group", "Mean"], ["Totals", ""], ["A", "\u22120.5"]]
        [[table]], _ = self._ask(specs[:1], self._answer(rows=rows))

        assert table.kind == "table"
        assert table.rows == rows

    def test_only_a_failed_page_is_sent_again(self, specs):
        api = _make_api()
        sent = []

        def submit(requests):
            requests = list(requests)
            sent.append([r["custom_id"] for r in requests])
            # Answer the later pages only when they are sent again.
            return {
                r["custom_id"]: self._answer() if i == 0 else "not JSON"
                for i, r in enumerate(requests)
            }

        with patch.object(api, "_submit_and_poll", submit):
            read = api.read_pages_batch(specs[:2])

        assert [len(ids) for ids in sent] == [2, 1]
        assert all(read)

    def test_page_that_always_fails_is_none(self, specs):
        read, _ = self._ask(specs, None)

        assert read == [None, None, None]

    def test_clear_page_gets_one_turn(self, specs):
        _read, later_rounds = self._ask(specs, self._answer())

        assert later_rounds == []

    def test_each_table_is_sent_enlarged_for_a_second_answer(self, tmp_path):
        path = tmp_path / "tables.pdf"
        wide, tall = pymupdf.Rect(100, 100, 500, 200), pymupdf.Rect(100, 400, 200, 700)
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=800)
            for rect in (wide, tall):
                page.draw_rect(rect, color=None, fill=(0, 0, 0))
            doc.save(str(path))
        api = _make_api()
        rounds = []

        def item(rect, rows):
            box = [round(v * self._scale) for v in rect]
            return {"kind": "table", "box": box, "caption": "", "caption_box": [], "number": "",
                    "continued": False, "rows": rows, "notes": ""}

        def submit(requests):
            [request] = requests
            rounds.append(request)
            first = self._image(request["params"]["messages"][0]["content"][0])
            self._scale = first.width / 600
            rows = [["draft"]] if len(rounds) == 1 else [["checked"]]
            answer = {"turn": 0, "items": [item(wide, rows), item(tall, rows)], "pages": [], "zooms": []}
            return {request["custom_id"]: json.dumps(answer)}

        with patch.object(api, "_submit_and_poll", submit):
            [tables] = api.read_pages_batch([PageSpec("doc__page1", path, 1)])

        assert len(rounds) == 2
        assert [t.rows for t in tables] == [[["checked"]]] * 2
        extra = rounds[1]["params"]["messages"][2]["content"]
        assert [c["type"] for c in extra] == ["text", "image", "text", "image", "text"]
        first, second = self._image(extra[1]), self._image(extra[3])
        assert first.width > first.height and second.height > second.width
        # Expect each crop to be mostly its dark table, at a higher resolution than the page.
        assert first.width > wide.width * self._scale
        assert first.pixel(first.width // 2, first.height // 2)[0] < 128

    def test_first_copy_of_a_table_is_kept_if_the_second_answer_fails(self, specs):
        rows = [["Group", "Mean"]]
        [[table]], later_rounds = self._ask(specs[:1], self._answer(rows=rows), None)

        assert later_rounds
        assert table.rows == rows

    def test_other_pages_are_sent_when_asked_for(self, specs):
        first = self._answer(pages=[1, 2, 3, 9])
        read, [requests] = self._ask(specs[1:2], first, self._answer(caption="Fig. 1. Better"))

        assert [[i.caption for i in items] for items in read] == [["Fig. 1. Better"]]
        question, answer, extra = requests[0]["params"]["messages"]
        assert (question["role"], answer["role"], extra["role"]) == ("user", "assistant", "user")
        assert answer["content"] == first
        # Expect pages 1 and 3 because the model has page 2 and the document has no page 9.
        assert [c["type"] for c in extra["content"]] == ["text", "image", "text", "image", "text"]
        assert ("Page 1" in extra["content"][0]["text"], "Page 3" in extra["content"][2]["text"]) == (True, True)

    def test_enlarged_area_has_a_higher_resolution(self, specs):
        box = (100, 200, 500, 400)
        _read, [requests] = self._ask(specs[:1], self._answer(zooms=[(box, 0)]), self._answer())

        pixmap = self._image(requests[0]["params"]["messages"][2]["content"][1])
        assert pixmap.width > box[2] - box[0]
        assert pixmap.width / pixmap.height == pytest.approx(2, rel=0.05)

    def test_enlarged_area_is_turned_as_asked(self, specs):
        box = (100, 200, 500, 400)
        _read, [requests] = self._ask(specs[:1], self._answer(zooms=[(box, 90)]), self._answer())

        pixmap = self._image(requests[0]["params"]["messages"][2]["content"][1])
        assert pixmap.height / pixmap.width == pytest.approx(2, rel=0.05)

    def test_model_gets_another_turn_each_time_it_asks_until_the_last(self, specs):
        asking = self._answer(pages=[2])
        _read, later_rounds = self._ask(specs[:1], *[asking] * 10)

        n_messages = [len(requests[0]["params"]["messages"]) for requests in later_rounds]
        assert n_messages == list(range(3, 3 + 2 * len(later_rounds), 2))
        assert len(later_rounds) < 9
        notices = [m["content"][-1]["text"] for m in later_rounds[-1][0]["params"]["messages"][2::2]]
        assert ["last turn" in notice for notice in notices] == [False] * (len(notices) - 1) + [True]

    def test_earlier_answer_is_kept_if_a_later_turn_fails(self, specs):
        read, _ = self._ask(specs[:1], self._answer(pages=[2]), None)

        assert [[i.caption for i in items] for items in read] == [["Fig. 1. A plot"]]

    def test_sideways_page_is_sent_again_turned(self, tmp_path):
        path = tmp_path / "sideways.pdf"
        mark = pymupdf.Rect(100, 300, 160, 340)
        with pymupdf.open() as doc:
            doc.new_page(width=600, height=800).draw_rect(mark, color=None, fill=(0, 0, 0))
            doc.save(str(path))
        api = _make_api()
        images = []

        def submit(requests):
            [request] = requests
            image = self._image(request["params"]["messages"][0]["content"][0])
            images.append(image)
            if len(images) == 1:
                return {request["custom_id"]: self._answer(turn=90)}
            # Answer with the box around the dark pixels of the turned image.
            dark = [
                (x, y) for x in range(0, image.width, 2) for y in range(0, image.height, 2)
                if image.pixel(x, y)[0] < 128
            ]
            xs, ys = zip(*dark)
            box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
            return {request["custom_id"]: self._answer(box)}

        with patch.object(api, "_submit_and_poll", submit):
            [[item]] = api.read_pages_batch([PageSpec("doc__page1", path, 1)])

        upright, turned = images
        assert len(images) == 2
        assert (turned.width > turned.height) and (upright.height > upright.width)
        assert item.bbox == pytest.approx(tuple(mark), abs=3)

    def test_page_is_turned_again_until_the_model_reports_it_upright(self, specs):
        _read, later_rounds = self._ask(
            specs[:1], self._answer(turn=270), self._answer(turn=180), self._answer(caption="Fig. 1. Upright"),
        )

        # Expect a turn of 270 and then of 270 + 180, which the request IDs name.
        ids = [requests[0]["custom_id"] for requests in later_rounds]
        assert [i.rsplit("__", 1)[1] for i in ids] == ["turn1r270", "turn1r90"]

    def test_page_is_not_turned_for_ever(self, specs):
        read, later_rounds = self._ask(specs[:1], *[self._answer(turn=90)] * 20)

        assert len(later_rounds) < 6
        assert read[0]

    def test_first_answer_is_kept_if_the_turned_page_fails(self, specs):
        read, turned_rounds = self._ask(specs[:1], self._answer(turn=270), None)

        assert turned_rounds
        assert [[i.caption for i in items] for items in read] == [["Fig. 1. A plot"]]
