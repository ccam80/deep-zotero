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


BOX = (100, 200, 300, 400)


def _item(kind="figure", box=BOX, caption="Fig. 1.\nA  plot", rows=None, continued=False) -> dict:
    """Return an item of an answer, with cells if you pass rows."""
    item = {
        "kind": kind, "box": list(box), "caption": caption, "caption_box": [],
        "number": "1", "continued": continued,
    }
    return item if rows is None else {**item, "rows": rows, "notes": ""}


def _answer(*items, turn=None, pages=(), zooms=()) -> str:
    """Return an answer. Pass turn for an answer of the first stage."""
    answer = {
        "items": list(items or [_item()]),
        "pages": list(pages),
        "zooms": [{"box": list(box), "turn": zoom_turn} for box, zoom_turn in zooms],
    }
    return json.dumps(answer if turn is None else {"turn": turn, **answer})


def _image(block: dict) -> pymupdf.Pixmap:
    return pymupdf.Pixmap(base64.b64decode(block["source"]["data"]))


def _extra(request: dict) -> list[dict]:
    """Return the content of the last user message of a request."""
    return request["params"]["messages"][-1]["content"]


def _ask(specs, *answers):
    """Return the items read, and the requests of each round after the first.

    Pass one answer for each round, or None for a round without answers. The function
    gives no answer in the rounds after those.
    """
    api = _make_api()
    rounds = []

    def submit(requests):
        rounds.append(list(requests))
        answer = answers[len(rounds) - 1] if len(rounds) <= len(answers) else None
        return {r["custom_id"]: answer for r in rounds[-1]} if answer else {}

    with patch.object(api, "_submit_and_poll", submit):
        return api.read_pages_batch(specs), rounds[1:]


@pytest.fixture
def specs(tmp_path):
    path = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        for n in range(3):
            doc.new_page(width=600, height=800).insert_text((100, 100), f"Words on page {n + 1}")
        doc.save(str(path))
    return [PageSpec(f"doc__page{n}", path, n) for n in (1, 2, 3)]


class TestLocating:
    def test_boxes_are_returned_in_page_coordinates(self, specs):
        api = _make_api()

        def submit(requests):
            answers = {}
            for request in requests:
                pixmap = _image(request["params"]["messages"][0]["content"][0])
                answers[request["custom_id"]] = _answer(_item(box=(0, 0, pixmap.width, pixmap.height)))
            return answers

        with patch.object(api, "_submit_and_poll", submit):
            read = api.read_pages_batch(specs)

        for [item] in read:
            assert item.bbox == pytest.approx((0, 0, 600, 800), abs=1)
            assert item.caption == "Fig. 1. A plot"
            assert item.caption_bbox is None

    def test_page_is_sent_with_its_number_and_stored_text(self, specs):
        _read, [again, *_] = _ask(specs[1:2], None, _answer(turn=0))

        text = again[0]["params"]["messages"][0]["content"][1]["text"]
        assert "page 2 of 3" in text
        assert "Words on page 2" in text

    def test_only_a_failed_page_is_sent_again(self, specs):
        api = _make_api()
        sent = []

        def submit(requests):
            requests = list(requests)
            sent.append([r["custom_id"] for r in requests])
            # Answer the later pages only when they are sent again.
            return {
                r["custom_id"]: _answer(turn=0) if i == 0 else "not JSON"
                for i, r in enumerate(requests)
            }

        with patch.object(api, "_submit_and_poll", submit):
            read = api.read_pages_batch(specs[:2])

        assert [len(ids) for ids in sent[:2]] == [2, 1]
        assert all(read)

    def test_page_that_always_fails_is_none(self, specs):
        read, _ = _ask(specs, None)

        assert read == [None, None, None]


class TestReading:
    def test_every_page_gets_a_second_look(self, specs):
        read, [second] = _ask(specs, _answer(turn=0), _answer(_item(caption="Fig. 1. Better")))

        assert len(second) == 3
        assert [[i.caption for i in items] for items in read] == [["Fig. 1. Better"]] * 3
        for request in second:
            question, answer, extra = request["params"]["messages"]
            assert (question["role"], answer["role"], extra["role"]) == ("user", "assistant", "user")
            assert answer["content"] == _answer(turn=0)

    def test_first_answer_is_kept_if_the_second_look_fails(self, specs):
        read, _ = _ask(specs[:1], _answer(turn=0), None)

        assert [[i.caption for i in items] for items in read] == [["Fig. 1. A plot"]]

    def test_each_table_is_sent_enlarged_and_its_cells_are_returned(self, tmp_path):
        path = tmp_path / "tables.pdf"
        wide, tall = pymupdf.Rect(100, 100, 500, 200), pymupdf.Rect(100, 400, 200, 700)
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=800)
            for rect in (wide, tall):
                page.draw_rect(rect, color=None, fill=(0, 0, 0))
            doc.save(str(path))
        api = _make_api()
        rounds = []
        rows = [["Group", "Mean"], ["Totals", ""], ["A", "\u22120.5"]]

        def submit(requests):
            [request] = requests
            rounds.append(request)
            scale = _image(request["params"]["messages"][0]["content"][0]).width / 600
            boxes = [[round(v * scale) for v in rect] for rect in (wide, tall)]
            if len(rounds) == 1:
                answer = _answer(*(_item("table", box, "Table 1. A") for box in boxes), turn=0)
            else:
                answer = _answer(*(_item("table", box, "Table 1. A", rows) for box in boxes))
            return {request["custom_id"]: answer}

        with patch.object(api, "_submit_and_poll", submit):
            [tables] = api.read_pages_batch([PageSpec("doc__page1", path, 1)])

        assert len(rounds) == 2
        assert [t.rows for t in tables] == [rows, rows]
        extra = _extra(rounds[1])
        assert [c["type"] for c in extra] == ["text", "image", "text", "image", "text"]
        first, second = _image(extra[1]), _image(extra[3])
        assert first.width > first.height and second.height > second.width
        # Expect each image to show its dark table, at a higher resolution than the page.
        assert first.width > 2 * wide.width
        assert first.pixel(first.width // 2, first.height // 2)[0] < 128

    def test_table_added_in_the_second_look_is_sent_enlarged_before_its_cells_count(self, specs):
        table = dict(kind="table", box=(100, 500, 300, 700), caption="Table 1. Late")
        read, [_second, third] = _ask(
            specs[:1],
            _answer(turn=0),
            _answer(_item(), _item(**table, rows=[["from the page"]])),
            _answer(_item(), _item(**table, rows=[["from the enlarged image"]])),
        )

        assert [c["type"] for c in _extra(third[0])] == ["text", "image", "text"]
        assert read[0][1].rows == [["from the enlarged image"]]

    def test_table_keeps_no_cells_if_the_model_never_sees_it_enlarged(self, specs):
        table = dict(kind="table", box=(100, 500, 300, 700), caption="Table 1. Late")
        read, _ = _ask(specs[:1], _answer(turn=0), _answer(_item(), _item(**table, rows=[["from the page"]])))

        assert read[0][1].rows == []

    @pytest.mark.parametrize("caption, continued, page, has_previous_page", [
        ("", False, 2, True),
        ("Table 2 (continued)", True, 2, True),
        ("Table 2. Results", False, 2, False),
        ("", False, 1, False),
    ])
    def test_previous_page_is_sent_for_a_table_that_could_continue_it(
        self, specs, caption, continued, page, has_previous_page,
    ):
        located = _answer(_item("table", caption=caption, continued=continued), turn=0)
        _read, [second, *_] = _ask(specs[page - 1:page], located)

        texts = [c["text"] for c in _extra(second[0]) if c["type"] == "text"]
        assert any("previous page" in text for text in texts) == has_previous_page

    def test_other_pages_are_sent_when_asked_for(self, specs):
        _read, [second, *_] = _ask(specs[1:2], _answer(turn=0, pages=[1, 2, 3, 9]))

        # Expect pages 1 and 3 because the model has page 2 and the document has no page 9.
        extra = _extra(second[0])
        assert [c["type"] for c in extra] == ["text", "image", "text", "image", "text"]
        assert ("Page 1" in extra[0]["text"], "Page 3" in extra[2]["text"]) == (True, True)

    def test_enlarged_area_has_a_higher_resolution(self, specs):
        box = (100, 200, 500, 400)
        _read, [second, *_] = _ask(specs[:1], _answer(turn=0, zooms=[(box, 0)]))

        pixmap = _image(_extra(second[0])[1])
        assert pixmap.width > box[2] - box[0]
        assert pixmap.width / pixmap.height == pytest.approx(2, rel=0.05)

    def test_enlarged_area_is_turned_as_asked(self, specs):
        box = (100, 200, 500, 400)
        _read, [second, *_] = _ask(specs[:1], _answer(turn=0, zooms=[(box, 90)]))

        pixmap = _image(_extra(second[0])[1])
        assert pixmap.height / pixmap.width == pytest.approx(2, rel=0.05)

    def test_model_gets_another_turn_each_time_it_asks_until_the_last(self, specs):
        _read, later_rounds = _ask(specs[:1], _answer(turn=0), *[_answer(pages=[2])] * 10)

        n_messages = [len(requests[0]["params"]["messages"]) for requests in later_rounds]
        assert n_messages == list(range(3, 3 + 2 * len(later_rounds), 2))
        assert len(later_rounds) < 9
        notices = [m["content"][-1]["text"] for m in later_rounds[-1][0]["params"]["messages"][2::2]]
        assert ["last turn" in notice for notice in notices] == [False] * (len(notices) - 1) + [True]


class TestSidewaysPages:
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
            image = _image(request["params"]["messages"][0]["content"][0])
            images.append(image)
            if len(images) == 1:
                return {request["custom_id"]: _answer(turn=90)}
            # Answer with the box around the dark pixels of the turned image.
            dark = [
                (x, y) for x in range(0, image.width, 2) for y in range(0, image.height, 2)
                if image.pixel(x, y)[0] < 128
            ]
            xs, ys = zip(*dark)
            box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
            return {request["custom_id"]: _answer(_item(box=box), turn=0)}

        with patch.object(api, "_submit_and_poll", submit):
            [[item]] = api.read_pages_batch([PageSpec("doc__page1", path, 1)])

        upright, turned = images[:2]
        assert (turned.width > turned.height) and (upright.height > upright.width)
        assert item.bbox == pytest.approx(tuple(mark), abs=3)

    def test_page_is_turned_again_until_the_model_reports_it_upright(self, specs):
        _read, later_rounds = _ask(
            specs[:1], _answer(turn=270), _answer(turn=180), _answer(turn=0), _answer(),
        )

        # Expect a turn of 270 and then of 270 + 180, which the request IDs name.
        ids = [requests[0]["custom_id"].rsplit("__", 1)[1] for requests in later_rounds]
        assert ids == ["turn1r270", "turn1r90", "turn2r90"]

    def test_page_is_not_turned_for_ever(self, specs):
        read, later_rounds = _ask(specs[:1], *[_answer(turn=90)] * 20)

        assert len(later_rounds) < 9
        assert read[0]

    def test_first_answer_is_kept_if_the_turned_page_fails(self, specs):
        read, turned_rounds = _ask(specs[:1], _answer(turn=270), None)

        assert turned_rounds
        assert [[i.caption for i in items] for items in read] == [["Fig. 1. A plot"]]
