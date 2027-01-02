"""Access to the vision model: page requests, batches and cost logging."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import Generator, Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import pymupdf

from .page_vision import (
    LOCATE_SCHEMA,
    PAGE_SYSTEM,
    READ_SCHEMA,
    Answer,
    PageAnswer,
    PageItem,
    PageSpec,
    PageView,
    TableAnswer,
    load_page,
    parse_cells_response,
    parse_page_response,
    parse_table_response,
    render_caption,
    render_page,
    render_table,
    render_zoom,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CostEntry:
    """One API call's cost record."""

    timestamp: str
    session_id: str
    table_id: str
    agent_role: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    cost_usd: float


# ---------------------------------------------------------------------------
# Pricing (dollars per million tokens)
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "claude-haiku-5-5"

_HAIKU_4_5_PRICES = {"input": 1.00, "output": 5.00, "cache_write": 1.25, "cache_read": 0.10}
_PRICING: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {
        "input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01,
    },
    "claude-haiku-4-5": _HAIKU_4_5_PRICES,
    "claude-haiku-4-5-20251001": _HAIKU_4_5_PRICES,
}

# We send every request in a batch, which costs half the listed price.
_BATCH_PRICE_FACTOR = 0.5

# Leave room for thinking because Anthropic counts it towards this limit.
_MAX_TOKENS = 64000

# We give the model at most this many turns after its first answer, when it asks to see more.
_MAX_EXTRA_TURNS = 2

# Anthropic keeps a cached part of a request for five minutes, which covers the requests of one batch.
_CACHED = {"type": "ephemeral"}

# We add this many points around a table and its caption, so that text beside the box is in the image.
_TABLE_MARGIN = 48.0

# We locate at this effort because the model asks for neighbouring pages at no lower one.
_LOCATE_EFFORT = "high"

# Last line of each of the two requests that ask the same question.
_READINGS = {"a": "This is reading 1 of 2.", "b": "This is reading 2 of 2."}

_MAX_EXTRA_PAGES = 4
_MAX_ZOOMS = 8

# The Batch API accepts at most this many requests in a batch.
_MAX_BATCH_REQUESTS = 100_000


def _compute_cost(usage: object, model: str) -> float:
    """Return the USD cost of a batch response from its usage object."""
    prices = _PRICING.get(model, _PRICING[DEFAULT_MODEL])
    input_t = getattr(usage, "input_tokens", 0) or 0
    output_t = getattr(usage, "output_tokens", 0) or 0
    cache_w = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cache_r = getattr(usage, "cache_read_input_tokens", 0) or 0
    return (
        input_t * prices["input"]
        + output_t * prices["output"]
        + cache_w * prices["cache_write"]
        + cache_r * prices["cache_read"]
    ) * _BATCH_PRICE_FACTOR / 1_000_000


# ---------------------------------------------------------------------------
# Cost logging
# ---------------------------------------------------------------------------


# The Batch API rejects any custom_id outside this pattern, and rejects the
# whole batch rather than the offending request.
_CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_CUSTOM_ID_MAX = 64
_ILLEGAL_CUSTOM_ID_CHARS_RE = re.compile(r"[^a-zA-Z0-9_-]")


def build_custom_id(table_id: str, role: str) -> str:
    """Build a Batch API custom_id satisfying ^[a-zA-Z0-9_-]{1,64}$.

    Illegal characters are replaced and over-long ids are truncated with a hash
    tail so distinct table_ids never collide. Deterministic: the send side and
    the result lookup both call this.
    """
    safe = _ILLEGAL_CUSTOM_ID_CHARS_RE.sub("-", f"{table_id}__{role}")
    if len(safe) > _CUSTOM_ID_MAX:
        digest = hashlib.sha1(safe.encode("utf-8")).hexdigest()[:8]
        safe = f"{safe[: _CUSTOM_ID_MAX - 9]}-{digest}"
    return safe


def _role(role: str, page_turn: int) -> str:
    """Return the role of a request with the turn of its page image, for its ID and the cost log."""
    return role + (f"r{page_turn}" if page_turn else "")


@dataclass
class _Job:
    """Question for the model: a page on which to locate, or a table to read."""

    key: str  # Start of the IDs of its requests
    spec: PageSpec
    turn: int = 0  # Clockwise degrees by which to turn the page image
    table: PageItem | None = None  # Table to read, or None to locate on the page
    rivals: tuple[Answer, Answer] | None = None  # Two answers that differ, for the model to settle
    # Answers that asked to see more, in order, by the role of the request that they follow
    threads: dict[str, list[Answer]] = field(default_factory=dict)

    @property
    def settles_cells(self) -> bool:
        """Return True if the request settles the cells on which two copies with one grid differ."""
        return (
            self.table is not None
            and self.rivals is not None
            and self.rivals[0].disputed_cells(self.rivals[1]) is not None
        )

    @property
    def schema(self) -> dict:
        """Return the schema of the answer to the request."""
        if self.table is None:
            return LOCATE_SCHEMA
        return self.rivals[0].settling_schema(self.rivals[1]) if self.settles_cells else READ_SCHEMA

    def parse(self, text: str, views: dict[int, PageView]) -> Answer | None:
        """Convert the model's answer to the request, or return None if you cannot use it.

        For a request that settles the cells of two copies of a table, return the table that
        keeps what the two copies agree on.

        Parameters
        ----------
        text : str
            Answer of the model.
        views : dict of int to PageView
            View of each page image in the request, by page number.
        """
        view = views[self.spec.page_num]
        if self.settles_cells:
            return parse_cells_response(text, view, *self.rivals)
        if self.table is not None:
            return parse_table_response(text, view)
        return parse_page_response(text, views, self.spec.page_num)


# Generator that yields the next requests for a page or a table, as jobs with roles, and to
# which you send the answers by role.
_Flow = Generator[list[tuple[_Job, str]], dict[str, Answer], None]


def _append_cost_entries(path: Path, new_entries: list[CostEntry]) -> None:
    """Append cost entries to the JSON log file."""
    entries: list[dict] = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = []
    entries.extend(asdict(entry) for entry in new_entries)
    path.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _image_block(image: pymupdf.Pixmap) -> dict:
    """Return an image as content for a message."""
    data = base64.b64encode(image.tobytes("png")).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def _quote(value: object) -> str:
    """Return a value as JSON, so that the model sees where each text starts and ends."""
    return json.dumps(value, ensure_ascii=False)


def _settling_text(job: _Job) -> str:
    """Return the part of a request that shows the model the two answers of a job that differ."""
    first, second = job.rivals
    if job.settles_cells:
        fields = first.disputed_fields(second)
        points = [
            f"{n}. Row {r + 1}, column {c + 1}. A: {_quote(first.rows[r][c])} B: {_quote(second.rows[r][c])}"
            for n, (r, c) in enumerate(first.disputed_cells(second), 1)
        ]
        returns = []
        if "cells" in fields:
            returns.append("in cells the text of each numbered cell, in the order of the list")
        if "notes" in fields:
            points.append(f"Notes. A: {_quote(first.notes)} B: {_quote(second.notes)}")
            returns.append("in notes the footnotes as printed")
        if "continued" in fields:
            points.append(f"Continued. A: {_quote(first.continued)} B: {_quote(second.continued)}")
            returns.append("in continued the correct value")
        return (
            "Two answers to this request have the same grid. Answer A has these rows:\n"
            f"{_quote(first.rows)}\n\n"
            "The answers differ on the points below, with rows and columns counted from 1. "
            "Everything else is kept as it is.\n" + "\n".join(points) + "\n\n"
            "Check each point against the images. Return " + ", ".join(returns) + "."
        )
    return (
        "Two answers to this request differ.\n\n"
        f"Answer A:\n{first.raw_text}\n\nAnswer B:\n{second.raw_text}\n\n"
        "Either answer can be wrong, and both can be, also where they agree. Look at the "
        f"{'page image' if job.table is None else 'images'} again and give the whole correct "
        f"answer for {f'page {job.spec.page_num}' if job.table is None else 'this table'}."
    )


# ---------------------------------------------------------------------------
# VisionAPI
# ---------------------------------------------------------------------------


class VisionAPI:
    """API access layer for reading figures and tables from pages, with cost logging.

    Parameters
    ----------
    api_key:
        Anthropic API key.
    model:
        Model ID.
    cost_log_path:
        Path to persistent JSON cost log file.
    cache:
        Enable prompt caching (system prompts cached across requests).
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        cost_log_path: Path | str = Path("vision_api_costs.json"),
        cache: bool = True,
    ) -> None:
        if anthropic is None:
            raise ImportError("anthropic package required: pip install anthropic")

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._cost_log_path = Path(cost_log_path)
        self._cache = cache
        self._session_id = datetime.now(timezone.utc).isoformat()
        self._session_cost = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def session_cost(self) -> float:
        """Total USD cost accumulated this session."""
        return self._session_cost

    # ------------------------------------------------------------------
    # Generic batch infrastructure
    # ------------------------------------------------------------------

    def _create_batch(self, requests: list[dict]) -> str:
        """Submit a batch and return the batch ID (synchronous API call).

        Validates custom_ids first: the API rejects the entire batch for one bad
        id, so a local check turns an opaque 400 into a named culprit.
        """
        self._validate_custom_ids(requests)
        batch = self._client.messages.batches.create(requests=requests)
        logger.info("Submitted batch %s (%d requests)", batch.id, len(requests))
        return batch.id

    @staticmethod
    def _validate_custom_ids(requests: list[dict]) -> None:
        """Raise if any custom_id is malformed or duplicated within the batch."""
        seen: dict[str, int] = {}
        for i, req in enumerate(requests):
            cid = req.get("custom_id")
            if not isinstance(cid, str) or not _CUSTOM_ID_RE.match(cid):
                raise ValueError(
                    f"requests[{i}].custom_id {cid!r} does not match "
                    f"{_CUSTOM_ID_RE.pattern} — the Batch API would reject the "
                    f"whole batch. Build it with build_custom_id()."
                )
            if cid in seen:
                raise ValueError(
                    f"Duplicate custom_id {cid!r} at requests[{i}] and "
                    f"requests[{seen[cid]}] — results would overwrite each other."
                )
            seen[cid] = i

    def _poll_batch(
        self,
        batch_id: str,
        expected_count: int,
        poll_interval: float = 30.0,
    ) -> dict[str, str]:
        """Poll a batch until done, return {custom_id: response_text}."""
        while True:
            time.sleep(poll_interval)
            status = self._client.messages.batches.retrieve(batch_id)
            if status.processing_status == "ended":
                break
            logger.debug("Batch %s status: %s", batch_id, status.processing_status)

        results: dict[str, str] = {}
        cost_entries: list[CostEntry] = []
        for result in self._client.messages.batches.results(batch_id):
            cid = result.custom_id
            rtype = getattr(result.result, "type", "unknown")
            if rtype != "succeeded":
                logger.error(
                    "Batch result %s: type=%s (not succeeded) — "
                    "it will have no data for this stage",
                    cid, rtype,
                )
                continue
            try:
                message = result.result.message
                # Select by type because we can receive thinking before the answer.
                text = next((b.text for b in message.content if b.type == "text"), None)
                if text is None:
                    logger.error(
                        "Batch result %s has no text (stop_reason=%s)",
                        cid, message.stop_reason,
                    )
                else:
                    results[cid] = text

                usage = message.usage
                # rsplit: table_ids themselves contain "__" (doc_key__p3_t0), so
                # split() would attribute the cost to the doc key alone.
                table_id, _, role = cid.rpartition("__")
                if not table_id:
                    table_id, role = cid, "unknown"
                cost = _compute_cost(usage, self._model)
                self._session_cost += cost
                entry = CostEntry(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    session_id=self._session_id,
                    table_id=table_id,
                    agent_role=role,
                    model=self._model,
                    input_tokens=getattr(usage, "input_tokens", 0) or 0,
                    output_tokens=getattr(usage, "output_tokens", 0) or 0,
                    cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
                    cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
                    cost_usd=cost,
                )
                cost_entries.append(entry)
            except (AttributeError, IndexError) as exc:
                logger.warning("Could not parse batch result %s: %s", cid, exc)

        # Write the log once because we rewrite the whole file each time.
        _append_cost_entries(self._cost_log_path, cost_entries)

        if len(results) < expected_count:
            logger.error(
                "Batch %s: received %d/%d results — %d missing. "
                "They will have no data for this stage.",
                batch_id, len(results), expected_count,
                expected_count - len(results),
            )

        return results

    def _submit_and_poll(
        self,
        requests: Iterable[dict],
        max_batch_bytes: int = 200_000_000,  # 200MB safety margin under 256MB limit
    ) -> dict[str, str]:
        """Submit requests in one or more batches and return their answers.

        Pass a generator to build the requests one at a time, so that you hold only
        one batch of images in memory.

        Parameters
        ----------
        requests : iterable of dict
            Batch requests with unique custom IDs.
        max_batch_bytes : int
            Largest batch to submit. The Batch API accepts at most 256MB.

        Returns
        -------
        dict of str to str
            Text of each successful answer, by custom ID.
        """
        submitted: list[tuple[str, int]] = []
        batch: list[dict] = []
        batch_bytes = 0

        for request in requests:
            n_bytes = len(json.dumps(request))
            if batch and (
                batch_bytes + n_bytes > max_batch_bytes or len(batch) >= _MAX_BATCH_REQUESTS
            ):
                submitted.append((self._create_batch(batch), len(batch)))
                batch, batch_bytes = [], 0
            batch.append(request)
            batch_bytes += n_bytes
        if batch:
            submitted.append((self._create_batch(batch), len(batch)))

        # Submit every batch before we wait for one, because Anthropic runs them in parallel.
        results: dict[str, str] = {}
        for batch_id, n_requests in submitted:
            results.update(self._poll_batch(batch_id, n_requests))
        return results

    # ------------------------------------------------------------------
    # Reading figures and tables
    # ------------------------------------------------------------------

    def _build_requests(
        self, asks: list[tuple[_Job, str]], views: dict[str, dict[int, PageView]],
    ) -> Iterator[dict]:
        """Yield the batch request for each job and role.

        Parameters
        ----------
        asks : list of tuple
            Jobs with the role of each request. Put the jobs of a document together, so that
            you open it once.
        views : dict of str to dict
            Dictionary to which to add the views of the page images in each job's request, by
            job key and then by page number.

        Yields
        ------
        dict
            Batch request.
        """
        doc = None
        try:
            for job, role in asks:
                if doc is None or doc.name != str(job.spec.pdf_path):
                    if doc is not None:
                        doc.close()
                    doc = pymupdf.open(str(job.spec.pdf_path))
                try:
                    messages, views[job.key] = self._build_messages(doc, job, role)
                except Exception as exc:
                    logger.warning(
                        "Could not render page %d of %s: %s", job.spec.page_num, doc.name, exc,
                    )
                    continue
                yield {
                    "custom_id": build_custom_id(job.key, _role(role, job.turn)),
                    "params": {
                        "model": self._model,
                        "max_tokens": _MAX_TOKENS,
                        # Cache the instructions because every request starts with them.
                        "system": [{"type": "text", "text": PAGE_SYSTEM, "cache_control": _CACHED}],
                        "output_config": {
                            "format": {"type": "json_schema", "schema": job.schema},
                            **({"effort": _LOCATE_EFFORT} if job.table is None else {}),
                        },
                        "messages": messages,
                    },
                }
        finally:
            if doc is not None:
                doc.close()

    def _build_messages(
        self, doc: pymupdf.Document, job: _Job, role: str,
    ) -> tuple[list[dict], dict[int, PageView]]:
        """Return the messages of a job's request, and the view of each page image in it by page number.

        Start with the page image and its text, marked for the cache, because every request
        about the page repeats them.
        """
        spec = job.spec
        page = load_page(doc, spec.page_num)
        image, view = render_page(page, job.turn)
        views = {spec.page_num: view}
        stored = page.get_text("text").strip()
        content: list[dict] = [
            # Refuse a resized image because its coordinates would not match.
            {**_image_block(image), "transformations": {"oversized_image": "error"}},
            {
                "type": "text",
                "text": (
                    f"This is page {spec.page_num} of {len(doc)}. "
                    f"The page image is {image.width} x {image.height} pixels.\n\n"
                    + (f"Stored text of the page:\n\n{stored}" if stored
                       else "The PDF file stores no text for this page, so read everything from the image.")
                ),
                "cache_control": _CACHED,
            },
        ]

        def add(text: str, image: pymupdf.Pixmap | None = None) -> None:
            content.append({"type": "text", "text": text})
            if image is not None:
                content.append(_image_block(image))

        def add_page(number: int, label: str) -> None:
            image, views[number] = render_page(load_page(doc, number), job.turn)
            add(f"{label}, {image.width} x {image.height} pixels:", image)

        table = job.table
        if table is None:
            add("This is stage 1. Locate the figures and tables of this page.")
        else:
            # Show the previous page so that the model can tell whether the table continues one there.
            if spec.page_num > 1 and (not table.caption or table.continued):
                add_page(spec.page_num - 1, f"Page {spec.page_num - 1}, the previous page")
            add(
                f"This is stage 2. Read the table at {view.to_pixels(table.bbox)} of the page "
                f"image, with the caption {table.caption!r}. The table, enlarged:",
                render_table(page, table, job.turn, _TABLE_MARGIN),
            )
            if table.caption_bbox is not None and table.caption_page != spec.page_num:
                add(
                    f"Its caption, on page {table.caption_page}, enlarged:",
                    render_caption(load_page(doc, table.caption_page), table, job.turn, _TABLE_MARGIN),
                )
        def others(answers: Iterable[Answer]) -> list[int]:
            numbers = dict.fromkeys(number for answer in answers for number in answer.pages)
            return [n for n in numbers if 1 <= n <= len(doc) and n not in views][:_MAX_EXTRA_PAGES]

        first_role = role.split("more")[0]
        if first_role == "settle":
            # Show the pages that the two answers saw, so that the model can check what they took from them.
            for number in others(a for key in _READINGS for a in job.threads.get(key, [])):
                add_page(number, f"Page {number}")
            add(_settling_text(job))
        messages = [{"role": "user", "content": content}]
        for n, answer in enumerate(job.threads.get(first_role, []), 1):
            content = []
            for number in others([answer]):
                add_page(number, f"Page {number}")
            for zoom in answer.zooms[:_MAX_ZOOMS]:
                add(f"The area {zoom.pixel_box} of the page image, enlarged:", render_zoom(page, zoom))
            about = "" if table is not None else (
                f" Your answer is about page {spec.page_num}: return the figures and tables of "
                f"page {spec.page_num}, and give box in pixels of the image of page {spec.page_num}."
            )
            add(
                "These are the images you asked for. Give your whole answer again, corrected "
                "where you need to." + about
                + (" This is your last turn, so ask for nothing more." if n == _MAX_EXTRA_TURNS else "")
            )
            messages += [
                {"role": "assistant", "content": answer.raw_text},
                {"role": "user", "content": content},
            ]
        # Cache the whole request because the other answer and any later turn repeat it.
        messages[-1]["content"][-1]["cache_control"] = _CACHED
        if first_role in _READINGS:
            # Give each of the two requests its own last line, after the cached part, because
            # identical requests in one batch often return the same answer.
            messages[-1]["content"].append({"type": "text", "text": _READINGS[first_role]})
        return messages, views

    def _ask(self, asks: list[tuple[_Job, str]]) -> dict[tuple[str, str], Answer]:
        """Send one batch with the request of each job and role.

        Parameters
        ----------
        asks : list of tuple
            Jobs with the role of each request.

        Returns
        -------
        dict of (str, str) to Answer
            Usable answers by job key and role.
        """
        # Keep the requests of a document, of a page and of a job together, to open each
        # document once and to send requests that share a cached start one after the other.
        asks = sorted(asks, key=lambda ask: (str(ask[0].spec.pdf_path), ask[0].spec.page_num, ask[0].key, ask[1]))
        views: dict[str, dict[int, PageView]] = {}
        raw = self._submit_and_poll(self._build_requests(asks, views))
        answers: dict[tuple[str, str], Answer] = {}
        for job, role in asks:
            text = raw.get(build_custom_id(job.key, _role(role, job.turn)))
            if text is None or job.key not in views:
                continue
            answer = job.parse(text, views[job.key])
            if answer is not None:
                answers[job.key, role] = answer
        return answers

    def _run(self, flows: list[_Flow]) -> None:
        """Run flows to their end, sending one batch for the requests that they all need next.

        Take from each flow the jobs and roles that it yields, and send it the usable answers
        by role. Send a request without a usable answer once more, in the next batch.

        Parameters
        ----------
        flows : list of generator
            Flows to run. Flows added to this list during the run are run too.
        """
        waiting: dict[int, tuple[_Flow, list[tuple[_Job, str]], dict[str, Answer], bool]] = {}
        started = 0
        while True:
            for flow in flows[started:]:
                try:
                    waiting[id(flow)] = flow, next(flow), {}, False
                except StopIteration:
                    pass
            started = len(flows)
            if not waiting:
                break
            answers = self._ask([ask for _, asks, _, _ in waiting.values() for ask in asks])
            for key, (flow, asks, got, is_retry) in list(waiting.items()):
                got.update({role: answers[job.key, role] for job, role in asks if (job.key, role) in answers})
                missing = [(job, role) for job, role in asks if role not in got]
                if missing and not is_retry:
                    waiting[key] = flow, missing, got, True
                    continue
                try:
                    waiting[key] = flow, flow.send(got), {}, False
                except StopIteration:
                    del waiting[key]

    @staticmethod
    def _show_more(
        job: _Job, answers: dict[str, Answer | None],
    ) -> Generator[list[tuple[_Job, str]], dict[str, Answer], None]:
        """Yield the requests that show each answer what it asked to see, and update the answers in place.

        Give the model another turn for each answer that asks to see other pages or an enlarged
        area, up to ``_MAX_EXTRA_TURNS`` turns.

        Parameters
        ----------
        job : _Job
            Job of the answers.
        answers : dict of str to (Answer or None)
            Answers by the role of their first request.
        """
        for n in range(1, _MAX_EXTRA_TURNS + 1):
            asking = [role for role, answer in answers.items() if answer is not None and answer.needs_more]
            if not asking:
                return
            for role in asking:
                job.threads.setdefault(role, []).append(answers[role])
            got = yield [(job, f"{role}more{n}") for role in asking]
            for role in asking:
                # Keep the answer before the request, without the request, if this turn fails.
                answers[role] = got.get(f"{role}more{n}") or replace(answers[role], pages=[], zooms=[])

    def _settle(self, job: _Job) -> Generator[list[tuple[_Job, str]], dict[str, Answer], Answer | None]:
        """Yield the requests that settle one answer for a job, and return that answer.

        Ask twice, and show each answer what it asks to see. If the two answers then differ,
        show them to the model, take its answer, and show that answer what it asks to see.

        Returns
        -------
        Answer or None
            Settled answer, or None if the model gave no usable answer.
        """
        got = yield [(job, "a"), (job, "b")]
        answers = {role: got.get(role) for role in _READINGS}
        yield from self._show_more(job, answers)
        first, second = answers["a"], answers["b"]
        if first is None or second is None or first.agrees_with(second):
            return second or first
        job.rivals = (first, second)
        settled = {"settle": (yield [(job, "settle")]).get("settle")}
        if settled["settle"] is None:
            # Return the second answer because we have no settled one.
            job.rivals = None
            return second
        yield from self._show_more(job, settled)
        return settled["settle"]

    def _read_page(
        self, spec: PageSpec, located: dict[str, list[PageItem]], flows: list[_Flow],
    ) -> _Flow:
        """Yield the requests that locate the figures and tables of a page.

        Locate again, with the page turned, each time the model asks for a turn that it has
        not seen. Then add a flow that reads each table.

        Parameters
        ----------
        spec : PageSpec
            Page to read.
        located : dict of str to list of PageItem
            Dictionary to which to add the items of the page, by page ID.
        flows : list of generator
            List to which to add the flows that read the tables.
        """
        answer, answered_turn = None, 0
        turn, shown = 0, {0}  # Turns of the images that the model has seen of the page
        while True:
            new = yield from self._settle(_Job(spec.page_id, spec, turn))
            if new is None:
                break
            answer, answered_turn = new, turn
            # The model gives the turn from the image it saw, so we add it to the turn of that image.
            turn = (turn + answer.turn) % 360
            if turn in shown:
                break
            shown.add(turn)
        if answer is None:
            return
        located[spec.page_id] = answer.items
        tables = [item for item in answer.items if item.kind == "table"]
        for position, table in enumerate(tables):
            job = _Job(f"{spec.page_id}__t{position}", spec, answered_turn, table)
            flows.append(self._read_table(job))

    def _read_table(self, job: _Job) -> _Flow:
        """Yield the requests that copy the cells of a table, and store the cells in the table."""
        answer = yield from self._settle(job)
        if answer is not None:
            job.table.rows, job.table.notes, job.table.continued = (
                answer.rows, answer.notes, answer.continued,
            )

    def read_pages_batch(self, specs: list[PageSpec]) -> list[list[PageItem] | None]:
        """Read the figures and tables on pages, in two stages.

        In the first stage, locate the figures and tables of every page. In the second stage,
        copy the cells of each table from an enlarged image of it. Ask twice for every page
        and every table, and let the model settle each difference between the two answers.
        Put the next request of every page and table in one batch, whatever its stage.

        Parameters
        ----------
        specs : list of PageSpec
            Pages to read.

        Returns
        -------
        list of (list of PageItem or None)
            Figures and tables on each page, in the order of ``specs``, or None for a page
            without a usable answer. A table that the model could not read has no rows.
        """
        located: dict[str, list[PageItem]] = {}
        flows: list[_Flow] = []
        flows.extend(self._read_page(spec, located, flows) for spec in specs)
        self._run(flows)
        return [located.get(spec.page_id) for spec in specs]
