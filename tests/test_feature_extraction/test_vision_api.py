"""Tests for vision_api.py."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from deep_zotero.feature_extraction.page_vision import PageAnswer, PageItem, PageSpec, TableAnswer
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
ROWS = [["Group", "Mean"], ["Totals", ""], ["A", "\u22120.5"]]


def _item(kind="figure", box=BOX, caption="Fig. 1.\nA  plot", continued=False) -> dict:
    return {
        "kind": kind, "box": list(box), "caption": caption, "caption_page": 0, "caption_box": [],
        "number": "1", "continued": continued,
    }


def _requests(pages=(), zooms=()) -> dict:
    return {
        "pages": list(pages),
        "zooms": [{"box": list(box), "turn": zoom_turn} for box, zoom_turn in zooms],
    }


def _located(*items, turn=0, **asked) -> str:
    """Return an answer of the first stage, with one figure unless you pass items."""
    return json.dumps({"turn": turn, "items": list(items or [_item()]), **_requests(**asked)})


def _cells(rows=ROWS, notes="", continued=False, **asked) -> str:
    """Return an answer of the second stage."""
    return json.dumps({"rows": rows, "notes": notes, "continued": continued, **_requests(**asked)})


def _image(block: dict) -> pymupdf.Pixmap:
    return pymupdf.Pixmap(base64.b64decode(block["source"]["data"]))


def _role(request: dict) -> str:
    return request["custom_id"].rsplit("__", 1)[1]


def _is_for_table(request: dict) -> bool:
    return "__t" in request["custom_id"]


def _content(request: dict, message: int = -1) -> list[dict]:
    return request["params"]["messages"][message]["content"]


def _texts(request: dict, message: int = -1) -> str:
    return "\n".join(c["text"] for c in _content(request, message) if c["type"] == "text")


def _read(specs, answer):
    """Return the items read, and every round of requests.

    Pass a function that returns the answer for a request, or None for no answer.
    """
    api = _make_api()
    rounds = []

    def submit(requests):
        rounds.append(list(requests))
        answers = {r["custom_id"]: answer(r) for r in rounds[-1]}
        return {key: text for key, text in answers.items() if text is not None}

    with patch.object(api, "_submit_and_poll", submit):
        return api.read_pages_batch(specs), rounds


def _by_role(**answers):
    """Return a function that answers each request by the role in its ID."""
    return lambda request: answers.get(("table_" if _is_for_table(request) else "") + _role(request))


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
        def answer(request):
            pixmap = _image(_content(request, 0)[0])
            return _located(_item(box=(0, 0, pixmap.width, pixmap.height)))

        read, _ = _read(specs, answer)

        for [item] in read:
            assert item.bbox == pytest.approx((0, 0, 600, 800), abs=1)
            assert item.caption == "Fig. 1. A plot"
            assert item.caption_bbox is None

    def test_page_is_sent_twice_with_requests_that_differ_only_in_their_last_line(self, specs):
        _read_items, [first, *_] = _read(specs[1:2], lambda request: _located())

        assert [_role(r) for r in first] == ["a", "b"]
        assert _content(first[0])[:-1] == _content(first[1])[:-1]
        assert _content(first[0])[-1] != _content(first[1])[-1]
        assert "cache_control" in _content(first[0])[-2]
        assert "page 2 of 3" in _texts(first[0])
        assert "Words on page 2" in _texts(first[0])
        assert "stage 1" in _texts(first[0])

    def test_request_is_cached_after_the_instructions_the_page_and_the_whole_of_it(self, specs):
        _read_items, [[request, _], *_] = _read(specs[:1], lambda request: _located())

        [instructions] = request["params"]["system"]
        _image_block, page_text, *_, last, _reading = _content(request)
        assert all("cache_control" in block for block in (instructions, page_text, last))

    def test_pages_on_which_the_answers_agree_are_not_asked_about_again(self, specs):
        _read_items, rounds = _read(specs, lambda request: _located())

        assert len(rounds) == 1

    def test_model_settles_two_answers_that_differ(self, specs):
        answers = _by_role(
            a=_located(_item(caption="Fig. 1. One")),
            b=_located(_item(caption="Fig. 1. Other")),
            settle=_located(_item(caption="Fig. 1. Settled")),
        )

        read, [_first, second] = _read(specs[:1], answers)

        assert [_role(r) for r in second] == ["settle"]
        assert "Fig. 1. One" in _texts(second[0]) and "Fig. 1. Other" in _texts(second[0])
        assert [i.caption for i in read[0]] == ["Fig. 1. Settled"]

    def test_settled_answer_replaces_both_answers(self, specs):
        both = _item(caption="Fig. 1. Both", box=(100, 200, 300, 400))
        one = _item("table", (100, 600, 300, 700), "Table 1. One")
        other = _item("table", (100, 600, 300, 800), "Table 1. Other")
        whole = _item(caption="Fig. 1. Whole", box=(100, 200, 300, 500))
        answers = _by_role(a=_located(both, one), b=_located(both, other), settle=_located(whole))

        read, [_first, second] = _read(specs[:1], answers)

        text = _texts(second[0])
        assert "Fig. 1. Both" in text and "Table 1. One" in text and "Table 1. Other" in text
        assert [i.caption for i in read[0]] == ["Fig. 1. Whole"]

    def test_one_answer_that_asks_for_a_page_is_shown_it_before_the_answers_are_compared(self, specs):
        answers = _by_role(
            a=_located(_item(caption=""), pages=[2]), b=_located(_item(caption="")),
            amore1=_located(_item(caption="Fig. 1. From page 2")),
            settle=_located(_item(caption="Fig. 1. Settled")),
        )

        read, [_first, more, settling] = _read(specs[:1], answers)

        assert [_role(r) for r in more] == ["amore1"]
        # Expect page 2 in the settling request, because one of the two answers saw it.
        assert "Page 2" in _texts(settling[0]) and "Fig. 1. From page 2" in _texts(settling[0])
        assert [i.caption for i in read[0]] == ["Fig. 1. Settled"]

    def test_item_without_a_usable_box_is_left_out(self, specs):
        read, _ = _read(specs[:1], lambda request: _located(_item(box=()), _item()))

        assert len(read[0]) == 1

    def test_second_answer_is_kept_if_the_model_settles_nothing(self, specs):
        answers = _by_role(a=_located(_item(caption="Fig. 1. One")), b=_located(_item(caption="Fig. 1. Other")))

        read, _ = _read(specs[:1], answers)

        assert [i.caption for i in read[0]] == ["Fig. 1. Other"]

    def test_single_answer_is_used_as_it_is(self, specs):
        read, rounds = _read(specs[:1], _by_role(b=_located()))

        assert [i.caption for i in read[0]] == ["Fig. 1. A plot"]
        # Expect the first round and one more for the request without an answer.
        assert [[_role(r) for r in requests] for requests in rounds] == [["a", "b"], ["a"]]

    def test_page_that_always_fails_is_none(self, specs):
        read, _ = _read(specs, lambda request: None)

        assert read == [None, None, None]

    def test_other_pages_are_sent_when_asked_for(self, specs):
        asking = _located(pages=[1, 2, 3, 9])

        _read_items, [_first, second] = _read(specs[1:2], _by_role(a=asking, b=asking, amore1=_located(), bmore1=_located()))

        question, answer, extra = second[0]["params"]["messages"]
        assert (question["role"], answer["role"], extra["role"]) == ("user", "assistant", "user")
        assert answer["content"] == _located(pages=[1, 2, 3, 9])
        # Expect pages 1 and 3 because the model has page 2 and the document has no page 9.
        # Expect the line that says which reading it is after them.
        assert [c["type"] for c in extra["content"]] == ["text", "image", "text", "image", "text", "text"]
        assert ("Page 1" in extra["content"][0]["text"], "Page 3" in extra["content"][2]["text"]) == (True, True)

    @pytest.mark.parametrize("zoom_turn, is_wide", [(0, True), (90, False)])
    def test_enlarged_area_has_a_higher_resolution_and_the_turn_asked_for(self, specs, zoom_turn, is_wide):
        box = (100, 200, 500, 400)
        asking = _located(zooms=[(box, zoom_turn)])

        _read_items, [_first, second] = _read(specs[:1], _by_role(a=asking, b=asking, amore1=_located(), bmore1=_located()))

        pixmap = _image(_content(second[0])[1])
        assert max(pixmap.width, pixmap.height) > box[2] - box[0]
        assert (pixmap.width > pixmap.height) == is_wide

    def test_model_gets_another_turn_each_time_it_asks_until_the_last(self, specs):
        asking = _located(pages=[2])

        _read_items, [_first, *later] = _read(specs[:1], lambda request: asking)

        assert 0 < len(later) < 6
        assert [len(requests[0]["params"]["messages"]) for requests in later] == list(range(3, 3 + 2 * len(later), 2))
        notices = [_texts(later[-1][0], n) for n in range(2, 2 * len(later) + 1, 2)]
        assert ["last turn" in notice for notice in notices] == [False] * (len(notices) - 1) + [True]


def _answer(items: list[PageItem], turn: int = 0) -> PageAnswer:
    return PageAnswer(items=items, turn=turn)


class TestAgreement:
    FIGURE = PageItem("figure", (100, 100, 300, 300), "Fig. 1. A plot", None, "1")

    @pytest.mark.parametrize("change, agrees", [
        ({}, True),
        ({"caption": "Fig. 1.  A\u00a0plot"}, True),
        ({"caption": "Fig. 1. A plot."}, False),
        ({"kind": "table"}, False),
        ({"number": "2"}, False),
        ({"bbox": (102, 101, 301, 302)}, True),
        ({"bbox": (100, 100, 300, 340)}, False),
        ({"bbox": (140, 100, 340, 300)}, False),
    ])
    def test_located_items_agree_within_a_tenth_of_their_box(self, change, agrees):
        from dataclasses import replace

        other = replace(self.FIGURE, **change)

        assert _answer([self.FIGURE]).agrees_with(_answer([other])) == agrees

    def test_answers_with_different_counts_or_turns_differ(self):
        one = _answer([self.FIGURE])

        assert not one.agrees_with(_answer([self.FIGURE, self.FIGURE]))
        assert not one.agrees_with(_answer([self.FIGURE], turn=90))

    def test_order_of_the_items_does_not_matter(self):
        table = PageItem("table", (100, 400, 300, 600), "Table 1. Results", None, "1")

        assert _answer([self.FIGURE, table]).agrees_with(_answer([table, self.FIGURE]))

    @pytest.mark.parametrize("change, agrees", [
        ({}, True),
        ({"rows": [["Group", " Mean"], ["A", "\u2212 0.5"]]}, True),
        ({"rows": [["Group", "Mean"], ["A", "\u22120.6"]]}, False),
        ({"rows": [["Group", "Mean"]]}, False),
        ({"notes": "SD: deviation"}, False),
        ({"continued": True}, False),
    ])
    def test_cells_agree_when_only_their_spaces_differ(self, change, agrees):
        fields = {"rows": [["Group", "Mean"], ["A", "\u22120.5"]], "notes": "", "continued": False}

        assert TableAnswer(**fields).agrees_with(TableAnswer(**{**fields, **change})) == agrees


class TestReading:
    @staticmethod
    def _table(caption="Table 1. Results", box=(100, 100, 500, 200), continued=False) -> dict:
        return _item("table", box, caption, continued)

    def test_each_table_is_read_from_its_own_enlarged_image(self, tmp_path):
        path = tmp_path / "tables.pdf"
        wide, tall = pymupdf.Rect(100, 100, 500, 200), pymupdf.Rect(100, 400, 200, 700)
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=800)
            for rect in (wide, tall):
                page.draw_rect(rect, color=None, fill=(0, 0, 0))
            doc.save(str(path))

        def answer(request):
            if _is_for_table(request):
                return _cells()
            scale = _image(_content(request, 0)[0]).width / 600
            boxes = [[round(v * scale) for v in rect] for rect in (wide, tall)]
            return _located(*(self._table(box=box) for box in boxes))

        [tables], [_located_round, reading] = _read([PageSpec("doc__page1", path, 1)], answer)

        assert [t.rows for t in tables] == [ROWS, ROWS]
        assert [r["custom_id"].rsplit("__", 2)[1:] for r in reading] == [["t0", "a"], ["t0", "b"], ["t1", "a"], ["t1", "b"]]
        page_image, _page_text, _instruction, first, _reading = _content(reading[0])
        second = _content(reading[2])[3]
        first, second = _image(first), _image(second)
        assert "stage 2" in _texts(reading[0])
        assert first.width > first.height and second.height > second.width
        # Expect each image to show its dark table, at a higher resolution than the page.
        assert first.width > wide.width * _image(page_image).width / 600
        assert first.pixel(first.width // 2, first.height // 2)[0] < 128

    def test_two_copies_are_read_from_one_image_that_includes_the_caption(self, tmp_path):
        path = tmp_path / "table.pdf"
        table, caption = pymupdf.Rect(200, 300, 400, 400), pymupdf.Rect(200, 250, 400, 270)
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.draw_rect(table, color=None, fill=(0, 0, 0))
            page.draw_rect(caption, color=None, fill=(0, 0, 0))
            doc.save(str(path))

        def answer(request):
            if _is_for_table(request):
                return _cells()
            scale = _image(_content(request, 0)[0]).width / 600
            item = self._table(box=[round(v * scale) for v in table])
            return _located({**item, "caption_page": 1, "caption_box": [round(v * scale) for v in caption]})

        _read_items, [_located_round, reading] = _read([PageSpec("doc__page1", path, 1)], answer)

        assert _content(reading[0])[:-1] == _content(reading[1])[:-1]
        image = _image(_content(reading[0])[3])
        # Expect white above the caption, and the white gap between the caption and the table.
        column = [image.pixel(image.width // 2, y)[0] < 128 for y in range(image.height)]
        assert not column[0]
        assert sum(a != b for a, b in zip(column, column[1:])) == 4

    def test_caption_on_another_page_keeps_its_page_and_is_shown_with_the_table(self, specs):
        def answer(request):
            if _is_for_table(request):
                return _cells()
            if _role(request) in "ab":
                return _located(self._table(caption=""), pages=[2])
            scale = _image(_content(request)[1]).width / 600
            caption_box = [round(v * scale) for v in (100, 700, 500, 720)]
            return _located({**self._table(), "caption_page": 2, "caption_box": caption_box})

        [[table], *_], [_located_round, _more, reading] = _read(specs[:1], answer)

        assert table.caption_page == 2
        assert table.caption_bbox == pytest.approx((100, 700, 500, 720), abs=1)
        # Expect the table alone in its image, and the caption from the other page after it.
        texts = [c["text"] for c in _content(reading[0]) if c["type"] == "text"]
        assert any("caption, on page 2" in text for text in texts)
        assert len([c for c in _content(reading[0]) if c["type"] == "image"]) == 3

    def test_model_settles_two_copies_that_differ(self, specs):
        other = [["Group", "Mean"], ["A", "0.5"]]
        answers = _by_role(
            a=_located(self._table()), b=_located(self._table()),
            table_a=_cells(), table_b=_cells(other), table_settle=_cells(notes="settled"),
        )

        read, [_located_round, _reading, settling] = _read(specs[:1], answers)

        assert _is_for_table(settling[0]) and _role(settling[0]) == "settle"
        assert "0.5" in _texts(settling[0])
        assert (read[0][0].rows, read[0][0].notes) == (ROWS, "settled")

    def test_only_the_cells_that_differ_are_settled_when_the_grids_match(self, specs):
        other = [["Group", "Mean"], ["Totals", "all"], ["A", "0.5"]]
        answers = _by_role(
            a=_located(self._table()), b=_located(self._table()),
            table_a=_cells(), table_b=_cells(other, notes="SD"),
            table_settle=json.dumps({"cells": ["none", "-0.5"], "notes": "SD.", **_requests()}),
        )

        read, [_located_round, _reading, settling] = _read(specs[:1], answers)

        text = _texts(settling[0])
        assert "Row 2, column 2" in text and "Row 3, column 2" in text and "Row 1" not in text
        # Expect no continued mark in the answer, because the copies agree on it.
        schema = settling[0]["params"]["output_config"]["format"]["schema"]
        assert {"cells", "notes"} <= set(schema["properties"]) and "continued" not in schema["properties"]
        table = read[0][0]
        assert table.rows == [["Group", "Mean"], ["Totals", "none"], ["A", "-0.5"]]
        assert (table.notes, table.continued) == ("SD.", False)

    def test_second_copy_is_kept_if_the_model_settles_another_number_of_cells(self, specs):
        other = [["Group", "Mean"], ["Totals", ""], ["A", "0.5"]]
        answers = _by_role(
            a=_located(self._table()), b=_located(self._table()),
            table_a=_cells(), table_b=_cells(other),
            table_settle=json.dumps({"cells": [], **_requests()}),
        )

        read, _ = _read(specs[:1], answers)

        assert read[0][0].rows == other

    def test_table_without_a_copy_has_no_cells(self, specs):
        located = _located(self._table())

        read, _ = _read(specs[:1], _by_role(a=located, b=located))

        assert read[0][0].rows == []

    def test_table_is_continued_if_the_model_says_so_when_it_reads_it(self, specs):
        located = _located(self._table())
        copy = _cells(continued=True)

        read, _ = _read(specs[:1], _by_role(a=located, b=located, table_a=copy, table_b=copy))

        assert read[0][0].continued

    @pytest.mark.parametrize("caption, continued, page, has_previous_page", [
        ("", False, 2, True),
        ("Table 2 (continued)", True, 2, True),
        ("Table 2. Results", False, 2, False),
        ("", False, 1, False),
    ])
    def test_previous_page_is_sent_for_a_table_that_could_continue_it(
        self, specs, caption, continued, page, has_previous_page,
    ):
        located = _located(self._table(caption, continued=continued))

        _read_items, [_located_round, reading, *_] = _read(specs[page - 1:page], _by_role(a=located, b=located))

        assert ("previous page" in _texts(reading[0])) == has_previous_page


class TestSidewaysPages:
    def test_sideways_page_is_located_again_on_a_turned_image(self, tmp_path):
        path = tmp_path / "sideways.pdf"
        mark = pymupdf.Rect(100, 300, 160, 340)
        with pymupdf.open() as doc:
            doc.new_page(width=600, height=800).draw_rect(mark, color=None, fill=(0, 0, 0))
            doc.save(str(path))

        def answer(request):
            image = _image(_content(request, 0)[0])
            if image.height > image.width:
                return _located(turn=90)
            # Answer with the box around the dark pixels of the turned image.
            dark = [
                (x, y) for x in range(0, image.width, 2) for y in range(0, image.height, 2)
                if image.pixel(x, y)[0] < 128
            ]
            xs, ys = zip(*dark)
            return _located(_item(box=(min(xs), min(ys), max(xs) + 1, max(ys) + 1)))

        [[item]], rounds = _read([PageSpec("doc__page1", path, 1)], answer)

        assert [[_role(r) for r in requests] for requests in rounds] == [["a", "b"], ["ar90", "br90"]]
        assert item.bbox == pytest.approx(tuple(mark), abs=3)

    def test_page_is_turned_again_until_the_model_reports_it_upright(self, specs):
        turns = {"a": 270, "b": 270, "ar270": 180, "br270": 180, "ar90": 0, "br90": 0}

        _read_items, rounds = _read(specs[:1], lambda request: _located(turn=turns[_role(request)]))

        assert [_role(requests[0]) for requests in rounds] == ["a", "ar270", "ar90"]

    def test_page_is_not_turned_back_to_an_image_that_the_model_has_seen(self, tmp_path):
        path = tmp_path / "sideways.pdf"
        with pymupdf.open() as doc:
            doc.new_page(width=600, height=800)
            doc.save(str(path))
        # Ask for a quarter turn on the first image, and for the turn back on the second.
        turns = {"a": 90, "b": 90, "ar90": 270, "br90": 270}

        def answer(request):
            wide = _image(_content(request, 0)[0]).width > 600 * 2
            return _located(_item(caption="Fig. 1. Wide" if wide else "Fig. 1. Tall"), turn=turns[_role(request)])

        read, rounds = _read([PageSpec("doc__page1", path, 1)], answer)

        assert [_role(requests[0]) for requests in rounds] == ["a", "ar90"]
        assert [i.caption for i in read[0]] == ["Fig. 1. Wide"]

    def test_first_answer_is_kept_if_the_turned_page_fails(self, specs):
        read, rounds = _read(specs[:1], _by_role(a=_located(turn=270), b=_located(turn=270)))

        assert len(rounds) > 1
        assert [i.caption for i in read[0]] == ["Fig. 1. A plot"]

    def test_table_of_a_turned_page_is_sent_turned(self, tmp_path):
        path = tmp_path / "sideways.pdf"
        with pymupdf.open() as doc:
            doc.new_page(width=600, height=800)
            doc.save(str(path))

        def answer(request):
            if _is_for_table(request):
                return _cells()
            upright = "r90" in _role(request)
            # Locate a table that is tall on the page and so wide on the turned image.
            return _located(_item("table", (100, 100, 700, 300), "Table 1. Wide"), turn=0 if upright else 90)

        _read_items, rounds = _read([PageSpec("doc__page1", path, 1)], answer)

        crop = _image(_content(rounds[-1][0])[3])
        assert _role(rounds[-1][0]) == "ar90"
        assert crop.width > crop.height


class TestBatches:
    def test_one_batch_holds_the_next_request_of_every_page_and_table(self, specs):
        table = _item("table", (100, 100, 500, 200), "Table 1. Results")

        def answer(request):
            page = request["custom_id"].split("__")[1]
            role = _role(request)
            if _is_for_table(request):
                return _cells()
            if page == "page1":
                # The first page is clear at once, so that its table is read in the second batch.
                return _located(table)
            if page == "page2":
                # The two answers for the second page differ, so that the model settles them.
                return _located(_item(caption={"a": "Fig. 1. One", "b": "Fig. 1. Other"}.get(role, "Fig. 1.")))
            # The third page is sideways, so that it is located again on a turned image.
            return _located(turn=0 if "r90" in role else 90)

        _read_items, rounds = _read(specs, answer)

        sent = [sorted("__".join(r["custom_id"].split("__")[1:]) for r in requests) for requests in rounds]
        assert sent == [
            ["page1__a", "page1__b", "page2__a", "page2__b", "page3__a", "page3__b"],
            ["page1__t0__a", "page1__t0__b", "page2__settle", "page3__ar90", "page3__br90"],
        ]

    def test_request_without_an_answer_is_sent_once_more_with_the_next_batch(self, specs):
        failed = []

        def answer(request):
            if request["custom_id"].endswith("page1__a") and not failed:
                failed.append(request)
                return None
            return _located()

        read, rounds = _read(specs[:2], answer)

        assert [[_role(r) for r in requests] for requests in rounds] == [["a", "b", "a", "b"], ["a"]]
        assert all(read)
