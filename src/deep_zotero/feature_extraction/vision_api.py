"""Access to the vision model: page requests, batches and cost logging."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import pymupdf

from .page_vision import (
    LOCATE_SCHEMA,
    PAGE_SYSTEM,
    READ_SCHEMA,
    PageAnswer,
    PageItem,
    PageSpec,
    PageView,
    load_page,
    parse_page_response,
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

# We give the model at most this many turns for a page. It locates in the first and reads in the rest.
_MAX_TURNS = 4

# We send at most this many other pages and zoomed areas in a turn, to limit its cost.
# We turn a page again at most this many times, when the model still reports it as sideways.
_MAX_PAGE_TURNS = 3

# We take a table to be one that the model saw before when their boxes share this much area.
_MIN_SAME_TABLE_OVERLAP = 0.5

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


def _role(turn: int, page_turn: int) -> str:
    """Return the role of a page request, for its ID and for the cost log."""
    return f"turn{turn}" + (f"r{page_turn}" if page_turn else "")


def _is_same_table(a: PageItem, b: PageItem) -> bool:
    """Return True if two tables of a page have nearly the same box."""
    first, second = pymupdf.Rect(a.bbox), pymupdf.Rect(b.bbox)
    shared = abs(first & second)
    return shared >= _MIN_SAME_TABLE_OVERLAP * (abs(first) + abs(second) - shared)


def _drop_cells_not_read_enlarged(answer: PageAnswer, earlier: PageAnswer) -> None:
    """Empty, in place, each table that the model copied without an enlarged image.

    Parameters
    ----------
    answer : PageAnswer
        New answer for a page.
    earlier : PageAnswer
        Answer before it. The model saw its tables without cells enlarged, and its tables
        with cells in an earlier turn.
    """
    seen = [item for item in earlier.items if item.kind == "table"]
    for item in answer.items:
        if item.kind == "table" and not any(_is_same_table(item, other) for other in seen):
            item.rows, item.notes = [], ""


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

    def _build_page_requests(
        self,
        specs: list[PageSpec],
        views: dict[str, PageView],
        earlier: dict[str, list[PageAnswer]],
        turns: dict[str, int],
    ) -> Iterator[dict]:
        """Yield the batch request for each page.

        Parameters
        ----------
        specs : list of PageSpec
            Pages to send, with the pages of a document together.
        views : dict of str to PageView
            Dictionary to which to add the view of each page's image, by page ID.
        earlier : dict of str to list of PageAnswer
            Earlier answers for each page, by page ID. Each one is sent back with the
            images that the model asked for in it.
        turns : dict of str to int
            Clockwise degrees by which to turn the image of a page, by page ID.

        Yields
        ------
        dict
            Batch request.
        """
        doc = None
        try:
            for spec in specs:
                if doc is None or doc.name != str(spec.pdf_path):
                    if doc is not None:
                        doc.close()
                    doc = pymupdf.open(str(spec.pdf_path))
                answers = earlier.get(spec.page_id, [])
                try:
                    page = load_page(doc, spec.page_num)
                    image, view = render_page(page, turns.get(spec.page_id, 0))
                    text = page.get_text("text").strip()
                    content = [
                        # Refuse a resized image because its coordinates would not match.
                        {**_image_block(image), "transformations": {"oversized_image": "error"}},
                        {
                            "type": "text",
                            "text": (
                                f"This is page {spec.page_num} of {len(doc)}. "
                                f"The page image is {image.width} x {image.height} pixels.\n\n"
                                + (f"Stored text of the page:\n\n{text}" if text
                                   else "The PDF file stores no text for this page.")
                            ),
                        },
                    ]
                    messages = [{"role": "user", "content": content}]
                    for turn, answer in enumerate(answers, 2):
                        messages += [
                            {"role": "assistant", "content": answer.raw_text},
                            {"role": "user", "content": self._build_extra_images(
                                doc, spec, answer, view.turn,
                                is_first=turn == 2, is_last=turn == _MAX_TURNS,
                            )},
                        ]
                except Exception as exc:
                    logger.warning("Could not render page %d of %s: %s", spec.page_num, doc.name, exc)
                    continue
                views[spec.page_id] = view
                yield {
                    "custom_id": build_custom_id(spec.page_id, _role(len(answers) + 1, view.turn)),
                    "params": {
                        "model": self._model,
                        "max_tokens": _MAX_TOKENS,
                        # Cache the instructions because every request of a batch starts with them.
                        "system": [{
                            "type": "text", "text": PAGE_SYSTEM, "cache_control": {"type": "ephemeral"},
                        }],
                        "output_config": {"format": {
                            "type": "json_schema", "schema": READ_SCHEMA if answers else LOCATE_SCHEMA,
                        }},
                        "messages": messages,
                    },
                }
        finally:
            if doc is not None:
                doc.close()

    @staticmethod
    def _build_extra_images(
        doc: pymupdf.Document,
        spec: PageSpec,
        answer: PageAnswer,
        page_turn: int,
        is_first: bool,
        is_last: bool,
    ) -> list[dict]:
        """Return the images to send after an answer, each after a line of description.

        Parameters
        ----------
        doc : pymupdf.Document
            Open document.
        spec : PageSpec
            Page that the answer is for.
        answer : PageAnswer
            Answer with the tables and the requests of the model.
        page_turn : int
            Clockwise degrees by which the page image is turned.
        is_first : bool
            True if the answer is the one that locates the figures and tables.
        is_last : bool
            True if the model gets no turn after the next one.

        Returns
        -------
        list of dict
            Content for a user message.
        """
        content: list[dict] = []

        def add(text: str, image: pymupdf.Pixmap) -> None:
            content.extend([{"type": "text", "text": text}, _image_block(image)])

        tables = answer.unread_tables[:_MAX_TABLES]
        # Show the previous page so that the model can tell whether a table continues one there.
        if spec.page_num > 1 and any(not table.caption or table.continued for table in tables):
            add(
                f"Page {spec.page_num - 1}, the previous page:",
                render_page(load_page(doc, spec.page_num - 1), page_turn)[0],
            )
        for table in tables:
            add(
                f"The table {table.caption[:60]!r} of your answer, enlarged:",
                render_table(load_page(doc, spec.page_num), table, page_turn),
            )

        others = [n for n in dict.fromkeys(answer.pages) if 1 <= n <= len(doc) and n != spec.page_num]
        for page_num in others[:_MAX_EXTRA_PAGES]:
            add(f"Page {page_num}:", render_page(load_page(doc, page_num))[0])
        for zoom in answer.zooms[:_MAX_ZOOMS]:
            add(
                f"The area {zoom.pixel_box} of the page image, enlarged:",
                render_zoom(load_page(doc, spec.page_num), zoom),
            )
        content.append({
            "type": "text",
            "text": (
                ("This is stage 2. Look at the page once more and correct your first answer. "
                 if is_first else "")
                + ("Copy the cells of each table above from its enlarged image. " if tables else "")
                + f"Return your whole answer for page {spec.page_num}, with its boxes in pixels "
                "of the first page image."
                + (" This is your last turn, so ask for nothing more." if is_last else "")
            ),
        })
        return content

    def _ask_about_pages(
        self, specs: list[PageSpec], earlier: dict[str, list[PageAnswer]], turns: dict[str, int],
    ) -> dict[str, PageAnswer]:
        """Return the usable answers for some pages, by page ID, with one retry for a failed page."""
        usable: dict[str, PageAnswer] = {}
        for _attempt in range(2):
            missing = [spec for spec in specs if spec.page_id not in usable]
            if not missing:
                break
            views: dict[str, PageView] = {}
            raw = self._submit_and_poll(self._build_page_requests(missing, views, earlier, turns))
            for spec in missing:
                if spec.page_id not in views:
                    continue
                view = views[spec.page_id]
                role = _role(len(earlier.get(spec.page_id, [])) + 1, view.turn)
                text = raw.get(build_custom_id(spec.page_id, role))
                answer = parse_page_response(text, view) if text is not None else None
                if answer is not None:
                    usable[spec.page_id] = answer
        return usable

    def read_pages_batch(self, specs: list[PageSpec]) -> list[list[PageItem] | None]:
        """Read the figures and tables on pages.

        Locate the figures and tables in the first turn, and ask again, with the page
        turned, each time the model reports a page as sideways. In the second turn the
        model looks at every page again and copies the cells of each table from an enlarged
        image. Give the model another turn while a table has no cells, or each time it asks
        to see other pages or an enlarged area, up to ``_MAX_TURNS`` turns.

        Parameters
        ----------
        specs : list of PageSpec
            Pages to read, with the pages of a document together.

        Returns
        -------
        list of (list of PageItem or None)
            Figures and tables on each page, in the order of ``specs``, or None for a page
            without a usable answer.
        """
        new = self._ask_about_pages(specs, {}, {})
        turns: dict[str, int] = {}
        for _attempt in range(_MAX_PAGE_TURNS):
            # The model gives the turn from the image it saw, so we add it to the turn of that image.
            wanted = {
                page_id: (turns.get(page_id, 0) + answer.turn) % 360
                for page_id, answer in new.items() if answer.turn
            }
            sideways = [s for s in specs if s.page_id in wanted]
            if not sideways:
                break
            logger.info("Vision: %d pages are sent again, turned", len(sideways))
            turned = self._ask_about_pages(sideways, {}, {**turns, **wanted})
            # Keep the last answer and its turn for a page that has no answer for the new turn.
            for page_id, answer in turned.items():
                turns[page_id] = wanted[page_id]
            for spec in sideways:
                new[spec.page_id] = turned.get(spec.page_id) or replace(new[spec.page_id], turn=0)

        answers: dict[str, list[PageAnswer]] = {}
        asking = specs
        for turn in range(1, _MAX_TURNS + 1):
            if turn > 1:
                logger.info("Vision: %d pages get turn %d", len(asking), turn)
                new = self._ask_about_pages(asking, answers, turns)
            for page_id, answer in new.items():
                if page_id in answers:
                    _drop_cells_not_read_enlarged(answer, answers[page_id][-1])
                answers.setdefault(page_id, []).append(answer)
            # Keep the last answer of a page that has no new one.
            asking = [
                s for s in asking
                if s.page_id in new
                and (turn == 1 or new[s.page_id].needs_more or new[s.page_id].unread_tables)
            ]
            if not asking:
                break
        return [answers[s.page_id][-1].items if s.page_id in answers else None for s in specs]
