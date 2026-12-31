"""Access to the vision model: page requests, batches and cost logging."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import Iterable, Iterator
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
    parse_page_response,
    parse_table_response,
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

_MAX_EXTRA_PAGES = 4
_MAX_ZOOMS = 8
_MAX_TABLES = 12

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
    thread: list[Answer] = field(default_factory=list)  # Answers that asked to see more, in order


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
        self, asks: list[tuple[_Job, str]], views: dict[str, PageView],
    ) -> Iterator[dict]:
        """Yield the batch request for each job and role.

        Parameters
        ----------
        asks : list of tuple
            Jobs with the role of each request. Put the roles of a job next to each other, and
            the jobs of a document together, so that you render each page once.
        views : dict of str to PageView
            Dictionary to which to add the view of each job's page image, by job key.

        Yields
        ------
        dict
            Batch request.
        """
        doc = None
        built: tuple[_Job, dict] | None = None
        try:
            for job, role in asks:
                if built is None or built[0] is not job:
                    if doc is None or doc.name != str(job.spec.pdf_path):
                        if doc is not None:
                            doc.close()
                        doc = pymupdf.open(str(job.spec.pdf_path))
                    try:
                        messages, views[job.key] = self._build_messages(doc, job)
                    except Exception as exc:
                        logger.warning(
                            "Could not render page %d of %s: %s", job.spec.page_num, doc.name, exc,
                        )
                        built = None
                        continue
                    schema = LOCATE_SCHEMA if job.table is None else READ_SCHEMA
                    built = job, {
                        "model": self._model,
                        "max_tokens": _MAX_TOKENS,
                        # Cache the instructions because every request starts with them.
                        "system": [{"type": "text", "text": PAGE_SYSTEM, "cache_control": _CACHED}],
                        "output_config": {"format": {"type": "json_schema", "schema": schema}},
                        "messages": messages,
                    }
                yield {"custom_id": build_custom_id(job.key, _role(role, job.turn)), "params": built[1]}
        finally:
            if doc is not None:
                doc.close()

    def _build_messages(self, doc: pymupdf.Document, job: _Job) -> tuple[list[dict], PageView]:
        """Return the messages of a job's request, and the view of its page image.

        Start with the page image and its text, marked for the cache, because every request
        about the page repeats them.
        """
        spec = job.spec
        page = load_page(doc, spec.page_num)
        image, view = render_page(page, job.turn)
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
                       else "The PDF file stores no text for this page.")
                ),
                "cache_control": _CACHED,
            },
        ]

        def add(text: str, image: pymupdf.Pixmap | None = None) -> None:
            content.append({"type": "text", "text": text})
            if image is not None:
                content.append(_image_block(image))

        table = job.table
        if table is None:
            add("This is stage 1. Locate the figures and tables of this page.")
        else:
            # Show the previous page so that the model can tell whether the table continues one there.
            if spec.page_num > 1 and (not table.caption or table.continued):
                add(
                    f"Page {spec.page_num - 1}, the previous page:",
                    render_page(load_page(doc, spec.page_num - 1), job.turn)[0],
                )
            add(
                f"This is stage 2. Read the table at {view.to_pixels(table.bbox)} of the page "
                f"image, with the caption {table.caption!r}. The table, enlarged:",
                render_table(page, table, job.turn),
            )
        if job.rivals is not None:
            first, second = job.rivals
            add(
                "Two answers to this request differ.\n\n"
                f"Answer A:\n{first.raw_text}\n\nAnswer B:\n{second.raw_text}\n\n"
                "Settle the difference: check each point on which they differ against the "
                "images, and give the correct answer."
            )
        messages = [{"role": "user", "content": content}]
        for n, answer in enumerate(job.thread, 1):
            content = []
            others = [
                number for number in dict.fromkeys(answer.pages)
                if 1 <= number <= len(doc) and number != spec.page_num
            ]
            for number in others[:_MAX_EXTRA_PAGES]:
                add(f"Page {number}:", render_page(load_page(doc, number), job.turn)[0])
            for zoom in answer.zooms[:_MAX_ZOOMS]:
                add(f"The area {zoom.pixel_box} of the page image, enlarged:", render_zoom(page, zoom))
            add(
                "These are the images you asked for. Give your whole answer again, corrected "
                "where you need to."
                + (" This is your last turn, so ask for nothing more." if n == _MAX_EXTRA_TURNS else "")
            )
            messages += [
                {"role": "assistant", "content": answer.raw_text},
                {"role": "user", "content": content},
            ]
        # Cache the whole request because the other answer and any later turn repeat it.
        messages[-1]["content"][-1]["cache_control"] = _CACHED
        return messages, view

    def _ask(self, jobs: list[_Job], roles: tuple[str, ...]) -> dict[str, dict[str, Answer]]:
        """Return the usable answers for some jobs, by job key and role.

        Send each job once for each role, and send a request without a usable answer once more.
        """
        answers: dict[str, dict[str, Answer]] = {job.key: {} for job in jobs}
        for _attempt in range(2):
            asks = [(job, role) for job in jobs for role in roles if role not in answers[job.key]]
            if not asks:
                break
            views: dict[str, PageView] = {}
            raw = self._submit_and_poll(self._build_requests(asks, views))
            for job, role in asks:
                text = raw.get(build_custom_id(job.key, _role(role, job.turn)))
                if text is None or job.key not in views:
                    continue
                parse = parse_page_response if job.table is None else parse_table_response
                answer = parse(text, views[job.key])
                if answer is not None:
                    answers[job.key][role] = answer
        return answers

    def _settle(self, jobs: list[_Job]) -> dict[str, Answer]:
        """Return one answer for each job that the model answered, by job key.

        Ask twice for every job. Where the two answers differ, show both to the model and
        take the answer that it settles on. Then give the model another turn each time it
        asks to see other pages or an enlarged area, up to ``_MAX_EXTRA_TURNS`` turns.

        Parameters
        ----------
        jobs : list of _Job
            Jobs of one stage, with the jobs of a document together.

        Returns
        -------
        dict of str to Answer
            Settled answers. A job without any usable answer is left out.
        """
        settled: dict[str, Answer] = {}
        differing: list[_Job] = []
        for job, answers in zip(jobs, self._ask(jobs, ("a", "b")).values(), strict=True):
            first, second = answers.get("a"), answers.get("b")
            if first is not None and second is not None and not first.agrees_with(second):
                job.rivals = (first, second)
                differing.append(job)
            elif first is not None or second is not None:
                settled[job.key] = first or second
        if differing:
            logger.info("Vision: the two answers differ for %d of %d requests", len(differing), len(jobs))
            for job, answers in zip(differing, self._ask(differing, ("settle",)).values(), strict=True):
                if "settle" in answers:
                    settled[job.key] = answers["settle"]
                else:
                    # Continue from the first answer because we have no settled one.
                    settled[job.key], job.rivals = job.rivals[0], None

        for n in range(1, _MAX_EXTRA_TURNS + 1):
            asking = [job for job in jobs if job.key in settled and settled[job.key].needs_more]
            if not asking:
                break
            logger.info("Vision: the model asked to see more for %d requests", len(asking))
            for job in asking:
                job.thread.append(settled[job.key])
            role = f"more{n}"
            for job, answers in zip(asking, self._ask(asking, (role,)).values(), strict=True):
                # Keep the answer before the request, without the request, if this turn fails.
                settled[job.key] = answers.get(role) or replace(settled[job.key], pages=[], zooms=[])
        return settled

    def read_pages_batch(self, specs: list[PageSpec]) -> list[list[PageItem] | None]:
        """Read the figures and tables on pages, in two stages.

        In the first stage, locate the figures and tables of every page. Locate them again,
        with the page turned, each time the model asks for a turn that it has not seen. In the second
        stage, copy the cells of each table from an enlarged image of it. Ask twice for every
        page and every table, and let the model settle each difference between the two answers.

        Parameters
        ----------
        specs : list of PageSpec
            Pages to read, with the pages of a document together.

        Returns
        -------
        list of (list of PageItem or None)
            Figures and tables on each page, in the order of ``specs``, or None for a page
            without a usable answer. A table that the model could not read has no rows.
        """
        jobs = {spec.page_id: _Job(spec.page_id, spec) for spec in specs}
        located: dict[str, PageAnswer] = self._settle(list(jobs.values()))
        shown = {key: {0} for key in jobs}  # Turns of the images that the model has seen of each page
        while True:
            # The model gives the turn from the image it saw, so we add it to the turn of that image.
            wanted = {
                key: (jobs[key].turn + answer.turn) % 360 for key, answer in located.items() if answer.turn
            }
            for key, turn in wanted.items():
                if turn in shown[key]:
                    # Keep the answer for this image because the model asks for one it has seen.
                    located[key] = replace(located[key], turn=0)
                shown[key].add(turn)
            sideways = [_Job(key, jobs[key].spec, turn) for key, turn in wanted.items() if located[key].turn]
            if not sideways:
                break
            logger.info("Vision: %d pages are sent again, turned", len(sideways))
            turned = self._settle(sideways)
            for job in sideways:
                if job.key in turned:
                    jobs[job.key], located[job.key] = job, turned[job.key]
                else:
                    # Keep the last answer and its turn for a page that has no answer for the new turn.
                    located[job.key] = replace(located[job.key], turn=0)

        table_jobs = [
            _Job(f"{key}__t{position}", jobs[key].spec, jobs[key].turn, table)
            for key, answer in located.items()
            for position, table in enumerate(
                [item for item in answer.items if item.kind == "table"][:_MAX_TABLES]
            )
        ]
        logger.info("Vision: reading %d tables", len(table_jobs))
        read: dict[str, TableAnswer] = self._settle(table_jobs)
        for job in table_jobs:
            if job.key in read:
                answer = read[job.key]
                job.table.rows, job.table.notes, job.table.continued = (
                    answer.rows, answer.notes, answer.continued,
                )
        return [located[s.page_id].items if s.page_id in located else None for s in specs]
