"""Access to the vision model: page and table requests, batches and cost logging."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import pymupdf

from .page_vision import (
    PAGE_SCHEMA,
    PAGE_SYSTEM,
    PageAnswer,
    PageItem,
    PageSpec,
    parse_page_response,
    render_page,
    render_zoom,
)
from .vision_extract import (
    AgentResponse,
    build_common_ctx,
    parse_agent_response,
    render_table_region,
    VISION_FIRST_SYSTEM,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TableVisionSpec:
    """Input spec for one table to extract via vision."""

    table_id: str
    pdf_path: Path
    page_num: int
    bbox: tuple[float, float, float, float]
    raw_text: str
    caption: str | None = None
    garbled: bool = False
    rotation: int = 0  # clockwise degrees by which to turn the crop, a multiple of 90
    from_ocr: bool = False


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

# We send at most this many zoomed areas of a page, because of the limit on images in a request.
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


def build_custom_id(table_id: str, role: str = "transcriber") -> str:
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
    """API access layer for vision table extraction with cost logging.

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
    # Locating figures and tables
    # ------------------------------------------------------------------

    def _build_page_requests(
        self,
        specs: list[PageSpec],
        points_per_pixel: dict[str, float],
        answers: dict[str, PageAnswer] | None = None,
    ) -> Iterator[dict]:
        """Yield the batch request for each page.

        Parameters
        ----------
        specs : list of PageSpec
            Pages to send, with the pages of a document together.
        points_per_pixel : dict of str to float
            Dictionary to which to add the scale of each page's image, by page ID.
        answers : dict of str to PageAnswer, optional
            First answers by page ID. Pass them to send the images that the model asked for.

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
                try:
                    image, scale = render_page(doc[spec.page_num - 1])
                    content = [
                        # Refuse a resized image because its coordinates would not match.
                        {**_image_block(image), "transformations": {"oversized_image": "error"}},
                        {
                            "type": "text",
                            "text": f"The page image is {image.width} x {image.height} pixels.",
                        },
                    ]
                    messages = [{"role": "user", "content": content}]
                    if answers is not None:
                        answer = answers[spec.page_id]
                        messages += [
                            {"role": "assistant", "content": answer.raw_text},
                            {"role": "user", "content": self._build_extra_images(doc, spec, answer, scale)},
                        ]
                except Exception as exc:
                    logger.warning("Could not render page %d of %s: %s", spec.page_num, doc.name, exc)
                    continue
                points_per_pixel[spec.page_id] = scale
                yield {
                    "custom_id": build_custom_id(spec.page_id, "locator" if answers is None else "closer"),
                    "params": {
                        "model": self._model,
                        "max_tokens": _MAX_TOKENS,
                        "system": PAGE_SYSTEM,
                        "output_config": {"format": {"type": "json_schema", "schema": PAGE_SCHEMA}},
                        "messages": messages,
                    },
                }
        finally:
            if doc is not None:
                doc.close()

    @staticmethod
    def _build_extra_images(
        doc: pymupdf.Document, spec: PageSpec, answer: PageAnswer, points_per_pixel: float
    ) -> list[dict]:
        """Return the images that the model asked for, each after a line of description."""
        content: list[dict] = []

        def add(text: str, image: pymupdf.Pixmap) -> None:
            content.extend([{"type": "text", "text": text}, _image_block(image)])

        if answer.see_neighbours:
            for name, page_num in (("previous", spec.page_num - 1), ("next", spec.page_num + 1)):
                if 1 <= page_num <= len(doc):
                    add(f"The {name} page:", render_page(doc[page_num - 1])[0])
        for bbox in answer.zoom_bboxes[:_MAX_ZOOMS]:
            box = [round(v / points_per_pixel) for v in bbox]
            add(f"The area {box} of the page image, enlarged:", render_zoom(doc[spec.page_num - 1], bbox))
        content.append({
            "type": "text",
            "text": (
                "These are the images you asked for. Correct your answer for the page image where "
                "you need to, and return all of its figures and tables."
            ),
        })
        return content

    def _ask_about_pages(
        self, specs: list[PageSpec], answers: dict[str, PageAnswer] | None = None
    ) -> dict[str, PageAnswer]:
        """Return the usable answers for some pages, by page ID, with one retry for a failed page."""
        role = "locator" if answers is None else "closer"
        usable: dict[str, PageAnswer] = {}
        for _attempt in range(2):
            missing = [spec for spec in specs if spec.page_id not in usable]
            if not missing:
                break
            scales: dict[str, float] = {}
            raw = self._submit_and_poll(self._build_page_requests(missing, scales, answers))
            for spec in missing:
                text = raw.get(build_custom_id(spec.page_id, role))
                answer = parse_page_response(text, scales[spec.page_id]) if text is not None else None
                if answer is not None:
                    usable[spec.page_id] = answer
        return usable

    def locate_items_batch(self, specs: list[PageSpec]) -> list[list[PageItem] | None]:
        """Locate the figures and tables on pages.

        Give the model a second turn for each page on which it asks to see the
        neighbouring pages or an enlarged area.

        Parameters
        ----------
        specs : list of PageSpec
            Pages to search, with the pages of a document together.

        Returns
        -------
        list of (list of PageItem or None)
            Figures and tables on each page, in the order of ``specs``, or None for a page
            without a usable answer.
        """
        answers = self._ask_about_pages(specs)
        unsure = [s for s in specs if s.page_id in answers and answers[s.page_id].needs_more]
        if unsure:
            logger.info("Vision: %d pages need a closer look", len(unsure))
            answers.update(self._ask_about_pages(unsure, answers))
        return [answers[s.page_id].items if s.page_id in answers else None for s in specs]

    # ------------------------------------------------------------------
    # Table rendering
    # ------------------------------------------------------------------

    def _prepare_table(
        self, spec: TableVisionSpec,
    ) -> list[tuple[str, str]]:
        """Render PNG(s) for a table spec.

        Opens the PDF, renders the crop region (possibly as multiple
        overlapping strips for tall tables), and base64-encodes each image.

        Returns list of (base64_string, media_type) pairs.
        """
        doc = pymupdf.open(str(spec.pdf_path))
        try:
            page = doc[spec.page_num - 1]
            strips = render_table_region(page, spec.bbox, rotation=spec.rotation)
            return [
                (base64.b64encode(png_bytes).decode("ascii"), media_type)
                for png_bytes, media_type in strips
            ]
        finally:
            doc.close()

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------

    def _build_request(
        self,
        spec: TableVisionSpec,
        images: list[tuple[str, str]],
    ) -> dict:
        """Build one Anthropic batch request dict.

        Args:
            spec: Table vision spec (provides raw_text, caption, garbled, table_id).
            images: Pre-rendered images as (base64_string, media_type) pairs.

        Returns:
            Batch request dict with custom_id, params (model, max_tokens,
            system, messages).
        """
        ctx = build_common_ctx(spec.raw_text, spec.caption, spec.garbled, spec.from_ocr)

        user_content: list[dict] = [{"type": "text", "text": ctx}]
        for b64, media_type in images:
            user_content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64,
                },
            })

        system_blocks: list[dict] = [
            {"type": "text", "text": VISION_FIRST_SYSTEM},
        ]
        if self._cache:
            system_blocks[0]["cache_control"] = {"type": "ephemeral"}

        return {
            "custom_id": build_custom_id(spec.table_id, "transcriber"),
            "params": {
                "model": self._model,
                "max_tokens": _MAX_TOKENS,
                "system": system_blocks,
                "messages": [{"role": "user", "content": user_content}],
            },
        }

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def extract_tables_batch(
        self,
        specs: list[TableVisionSpec],
    ) -> list[AgentResponse]:
        """Extract tables via the Anthropic Batch API.

        Renders each table as PNG(s), builds batch requests with
        VISION_FIRST_SYSTEM prompt, submits a single batch, polls
        until complete, and parses responses.

        Re-crop is NOT handled here. If any response has
        recrop_needed=True, the caller should compute a new crop
        and call this method again with updated specs.

        Args:
            specs: Table vision specs to extract.

        Returns:
            AgentResponse per spec, in the same order as input.
            Failed/missing batch results return AgentResponse with
            parse_success=False.
        """
        if not specs:
            return []

        requests: list[dict] = []
        for spec in specs:
            images = self._prepare_table(spec)
            requests.append(self._build_request(spec, images))

        results = self._submit_and_poll(requests)

        responses: list[AgentResponse] = []
        for spec in specs:
            raw_text = results.get(build_custom_id(spec.table_id, "transcriber"))
            if raw_text is not None:
                responses.append(parse_agent_response(raw_text, "transcriber"))
            else:
                responses.append(AgentResponse(
                    headers=[], rows=[], footnotes="",
                    table_label=None, caption="",
                    is_incomplete=False, incomplete_reason="",
                    raw_shape=(0, 0), parse_success=False,
                    raw_response="",
                    recrop_needed=False, recrop_bbox_pct=None,
                ))
        return responses
