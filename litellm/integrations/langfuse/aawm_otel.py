"""Adapt fitted LiteLLM events to Langfuse's OTLP/HTTP JSON endpoint."""

from __future__ import annotations

import atexit
import gzip
import hashlib
import json
import logging
import os
import re
import threading
import time
import zlib
from collections import deque
from datetime import datetime, timezone
from typing import Any, NamedTuple

import httpx

_log = logging.getLogger("langfuse")
_receipt_log = logging.getLogger("litellm.proxy.aawm_route_rollup_observation")
_OBS = "langfuse.observation."
_TRACE = "langfuse.trace."
_MAX_PENDING_BYTES = 32 * 1024 * 1024
_MAX_BATCH_BYTES = 4 * 1024 * 1024
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_CIRCULAR = "[circular reference]"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def otlp_trace_id(original: str) -> str:
    """Retain valid nonzero trace IDs and canonicalize UUIDs, including historical IDs."""
    candidate = original.replace("-", "") if _UUID.fullmatch(original) else original
    if re.fullmatch(r"[0-9a-fA-F]{32}", candidate) and int(candidate, 16):
        return candidate.lower()
    return _digest("litellm-trace:" + original)[:32]


def otlp_span_id(trace_id: str, original: str) -> str:
    if re.fullmatch(r"[0-9a-fA-F]{16}", original) and int(original, 16):
        return original.lower()
    return _digest("litellm-span:" + otlp_trace_id(trace_id) + ":" + original)[:16]


def _json(value: Any) -> str:
    return json.dumps(
        _normalize_json(value, ()),
        default=str,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _normalize_json(value: Any, path: tuple[int, ...]) -> Any:
    if isinstance(value, dict):
        if id(value) in path:
            return _CIRCULAR
        path += (id(value),)
        result = {}
        for key, nested in value.items():
            # JSON accepts str/int/float/bool/None keys only. Nested attempt
            # metadata can carry tuple keys; keep the keys JSON already accepts.
            if not isinstance(key, (str, int, float, bool)) and key is not None:
                key = str(key)
            result[key] = _normalize_json(nested, path)
        return result
    if isinstance(value, (list, tuple)):
        if id(value) in path:
            return _CIRCULAR
        path += (id(value),)
        return [_normalize_json(nested, path) for nested in value]
    return value


def _value(value: Any) -> dict:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    return {"stringValue": value if isinstance(value, str) else _json(value)}


def _attributes(values: dict) -> list[dict]:
    result = []
    for key, value in values.items():
        if value is None:
            continue
        if key == _TRACE + "tags":
            typed = {"arrayValue": {"values": [_value(str(tag)) for tag in value]}}
        else:
            typed = _value(value)
        result.append({"key": key, "value": typed})
    return result


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _nano(value: datetime) -> str:
    utc = _utc(value)
    return str(int(utc.timestamp()) * 1_000_000_000 + utc.microsecond * 1000)


class _Trace:
    """Collect diagnostics until the logger supplies the fitted generation."""

    def __init__(self, exporter: OtlpLangfuse, params: dict):
        self.exporter = exporter
        self.params = params
        if not params.get("id"):
            from uuid import uuid4

            params["id"] = str(uuid4())
        self.trace_id = str(params["id"])
        self.children: list[dict] = []

    def span(self, **params: Any) -> _Trace:
        from litellm.integrations.langfuse.langfuse import _fit_and_audit_langfuse_event_params

        fitted, _ = _fit_and_audit_langfuse_event_params(params, trace_id=self.trace_id, call_type="diagnostic.span")
        self.children.append(fitted)
        return self

    def end(self) -> None:
        # The existing helpers already pass both timestamps to span().
        pass

    def generation(self, **generation: Any) -> _Trace:
        trace = self.params
        trace_id = otlp_trace_id(self.trace_id)
        start = generation.get("start_time") or generation.get("end_time") or datetime.now(timezone.utc)
        end = generation.get("end_time") or start
        meta = dict(generation.get("metadata") or {})
        if generation.get("level") == "ERROR" and isinstance(generation.get("output"), str):
            from litellm.integrations.aawm_agent_identity.provider_errors import _redact_upstream_error_raw

            generation["output"] = _redact_upstream_error_raw(generation["output"])
            generation["status_message"] = generation["output"]
        original = str(generation.get("id") or f"{meta.get('litellm_call_id') or self.trace_id}:{_nano(start)}")
        generation_id = otlp_span_id(trace_id, original)
        parent = generation.get("parent_observation_id")
        meta.update(aawm_original_trace_id=self.trace_id, aawm_original_generation_id=original)
        if parent:
            meta["aawm_original_parent_id"] = str(parent)
        common = {
            _TRACE + "name": trace.get("name"),
            _TRACE + "tags": trace.get("tags"),
            "session.id": trace.get("session_id"),
            "user.id": trace.get("user_id"),
            "langfuse.environment": self.exporter.environment,
            "langfuse.release": self.exporter.release,
        }
        completion = generation.get("completion_start_time")
        prompt = generation.get("prompt")
        attrs = {
            **common,
            _TRACE + "metadata": trace.get("metadata"),
            _TRACE + "public": trace.get("public"),
            "langfuse.version": generation.get("version") or trace.get("version"),
            "langfuse.internal.is_app_root": not parent,
            _OBS + "type": "generation",
            _OBS + "model.name": generation.get("model"),
            _OBS + "model.parameters": generation.get("model_parameters"),
            _OBS + "usage_details": generation.get("usage_details"),
            _OBS + "cost_details": generation.get("cost_details"),
            _OBS + "metadata": meta,
            _OBS + "level": generation.get("level"),
            _OBS + "status_message": generation.get("status_message"),
            _OBS + "completion_start_time": _utc(completion).isoformat()
            if isinstance(completion, datetime)
            else completion,
            _OBS + "prompt.name": getattr(prompt, "name", None),
            _OBS + "prompt.version": getattr(prompt, "version", None),
        }
        for field in ("input", "output"):
            attrs[_OBS + field] = generation.get(field)
            # Langfuse falls back to observation I/O for the root trace.
            if trace.get(field) != generation.get(field):
                attrs[_TRACE + field] = trace.get(field)
        root = {
            "traceId": trace_id,
            "spanId": generation_id,
            "name": generation["name"],
            "startTimeUnixNano": _nano(start),
            "endTimeUnixNano": _nano(end),
            "attributes": _attributes(attrs),
            "status": {"code": 2 if generation.get("level") == "ERROR" else 1},
        }
        if parent:
            root["parentSpanId"] = otlp_span_id(trace_id, str(parent))
        spans = [root]
        for index, child in enumerate(self.children):
            child_start = child.get("start_time") or start
            child_meta = dict(child.get("metadata") or {})
            child_meta.update(aawm_original_trace_id=self.trace_id, aawm_original_parent_id=original)
            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": otlp_span_id(trace_id, f"diagnostic:{generation_id}:{index}:{child['name']}"),
                    "parentSpanId": generation_id,
                    "name": child["name"],
                    "startTimeUnixNano": _nano(child_start),
                    "endTimeUnixNano": _nano(child.get("end_time") or child_start),
                    "attributes": _attributes(
                        {
                            **common,
                            _OBS + "type": "span",
                            _OBS + "metadata": child_meta,
                            _OBS + "input": child.get("input"),
                            _OBS + "output": child.get("output"),
                        }
                    ),
                }
            )
        # Only an implicit failure ID binds the call and attempt start time.
        # Keep groups with different diagnostics independent.
        failure_key = None
        if root["status"]["code"] == 2 and not generation.get("id") and meta.get("litellm_call_id"):
            failure_key = (trace_id, generation_id, _digest(_json(spans[1:])))
        self.exporter.enqueue(spans, failure_key=failure_key)
        return self


class _Pending(NamedTuple):
    digest: str
    spans: int
    payload: bytes
    raw_size: int
    failure_key: tuple[str, str, str] | None

    def unpack(self) -> bytes:
        return self.payload if self.raw_size == len(self.payload) else zlib.decompress(self.payload)


def _batch_evidence(batch: list[_Pending]) -> dict:
    return {
        "langfuse_upload_batch_size": len(batch),
        "langfuse_upload_batch_id": _digest("".join(item.digest for item in batch)),
        "langfuse_upload_trace_digests": [item.digest for item in batch],
    }


def _receipt(batch: list[_Pending], outcome: str) -> None:
    # The rollup observation channel is INFO in console and JSON modes and
    # formats the message verbatim, so digests stay visible in Docker logs.
    _receipt_log.info(
        "%s",
        _json(
            {
                "event": "langfuse_otlp_batch_receipt",
                "langfuse_upload_outcome": outcome,
                "langfuse_upload_trace_digests": [item.digest for item in batch],
            }
        ),
    )


def _failure(reason: str, batch: list[_Pending], status: int = 0) -> None:
    _log.error(
        "Langfuse OTLP delivery failed (%s, HTTP %d, %d spans)",
        reason,
        status,
        sum(item.spans for item in batch),
        extra={
            **_batch_evidence(batch),
            "langfuse_upload_outcome": "terminal_sdk_error",
            "langfuse_upload_exception_type": reason,
            "langfuse_upload_statuses": [status] if status else [],
        },
    )


class OtlpLangfuse:
    """Keep SDK project and prompt lookups, replacing only trace ingestion."""

    def __init__(
        self,
        sdk: Any,
        *,
        host: str,
        public_key: str,
        secret_key: str,
        httpx_client: httpx.Client,
        flush_interval: float,
        release: str | None = None,
    ):
        if not public_key or not secret_key:
            raise ValueError("Langfuse OTLP requires configured project credentials")
        self._sdk = sdk
        self._http = httpx_client
        self._url = host.rstrip("/") + "/api/public/otel/v1/traces"
        self._observations_url = host.rstrip("/") + "/api/public/v2/observations"
        self._auth = httpx.BasicAuth(public_key, secret_key)
        self._timeout = float(os.environ.get("LANGFUSE_TIMEOUT", "20"))
        self.environment = os.getenv("LITELLM_LANGFUSE_TRACE_ENVIRONMENT") or os.getenv("LANGFUSE_TRACING_ENVIRONMENT")
        self.release = release
        self._interval = flush_interval
        self._limit = max(1, min(int(os.getenv("LANGFUSE_FLUSH_AT", "15")), 100))
        self._queue: deque[_Pending] = deque()
        self._pending_bytes = 0
        self._condition = threading.Condition()
        self._closing = self._busy = self._flushing = False
        self._thread = threading.Thread(target=self._consume, daemon=True, name="langfuse-otlp")
        self._thread.start()
        atexit.register(self.shutdown)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sdk, name)

    def trace(self, **params: Any) -> _Trace:
        return _Trace(self, params)

    def enqueue(self, spans: list[dict], *, failure_key: tuple[str, str, str] | None = None) -> None:
        digest = _digest(spans[0]["traceId"])
        payload = _json(spans).encode()[1:-1]
        raw_size = len(payload)
        # Keep compression off the normal request path and outside the queue lock.
        with self._condition:
            backlog = self._pending_bytes >= _MAX_BATCH_BYTES
        if backlog:
            packed = zlib.compress(payload, level=1)
            if len(packed) < raw_size:
                payload = packed
        item = _Pending(digest, len(spans), payload, raw_size, failure_key)
        with self._condition:
            if failure_key and not self._closing:
                for index, prior in enumerate(self._queue):
                    if prior.failure_key == failure_key:
                        size = self._pending_bytes - len(prior.payload) + len(payload)
                        if size > _MAX_PENDING_BYTES:
                            _failure("queue_full", [item])
                            return
                        self._queue[index] = item
                        self._pending_bytes = size
                        self._condition.notify_all()
                        return
            if self._closing or len(self._queue) >= 1024 or self._pending_bytes + len(payload) > _MAX_PENDING_BYTES:
                _failure("shutdown" if self._closing else "queue_full", [item])
                return
            self._queue.append(item)
            self._pending_bytes += len(payload)
            self._condition.notify_all()

    def _consume(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._queue or self._closing)
                if not self._queue:
                    return
                self._condition.wait_for(
                    lambda: (
                        self._closing
                        or self._flushing
                        or len(self._queue) >= self._limit
                        or self._pending_bytes >= _MAX_BATCH_BYTES
                    ),
                    timeout=self._interval,
                )
                batch = []
                size = 0
                while self._queue and len(batch) < self._limit:
                    length = self._queue[0].raw_size
                    if batch and size + length > _MAX_BATCH_BYTES:
                        break
                    size += length
                    batch.append(self._queue.popleft())
                self._pending_bytes -= sum(len(item.payload) for item in batch)
                self._busy = True
            try:
                self._send(batch)
            except Exception as exc:  # noqa: BLE001 - isolate exporter failures from the consumer loop
                # Never include HTTP error text, upstream messages or request bodies.
                _failure(type(exc).__name__, batch)
            finally:
                with self._condition:
                    self._busy = False
                    self._condition.notify_all()

    def _check_timeout(self, body: bytes) -> str:
        # A stalled POST can finish after its client times out. Allow for the
        # worker flush interval, then match the exact span IDs before replay.
        spans = json.loads(gzip.decompress(body))["resourceSpans"][0]["scopeSpans"][0]["spans"]
        wanted = {(s["traceId"], s["spanId"]) for s in spans}
        ids = sorted({trace for trace, _ in wanted})
        condition = {"type": "stringOptions", "column": "traceId", "operator": "any of", "value": ids}
        params = {"fields": "core", "limit": 500, "filter": _json([condition])}
        absent = 0
        for delay in (3, 5, 8, 8, 8, 8, 8, 8):
            if self._closing:
                return "timeout_unconfirmed"
            time.sleep(delay)
            try:
                response = self._http.get(
                    self._observations_url, auth=self._auth, params=params, timeout=4, follow_redirects=False
                )
                response.raise_for_status()
                page = response.json()
                seen = {(s["traceId"], s["id"]) for s in page["data"]}
                if wanted <= seen:
                    return "delivered"
                if page["meta"].get("cursor"):
                    return "timeout_unconfirmed"
                if wanted & seen:
                    return "partial_delivery"
                absent += 1
                if absent == 2:
                    return "absent"
            except (httpx.TimeoutException, httpx.NetworkError):
                continue
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                    break
        return "timeout_unconfirmed"

    def _send(self, batch: list[_Pending]) -> None:
        body = gzip.compress(
            b'{"resourceSpans":[{"scopeSpans":[{"scope":{"name":"litellm.aawm"},"spans":['
            + b",".join(item.unpack() for item in batch)
            + b"]}]}]}",
            compresslevel=1,
        )
        # A web recreation can leave the endpoint unbound for tens of seconds.
        # Extend backoff only when no request reached the server.
        deadline = time.monotonic() + 65
        for attempt in range(13):
            try:
                response = self._http.post(
                    self._url,
                    auth=self._auth,
                    content=body,
                    timeout=self._timeout,
                    follow_redirects=False,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Encoding": "gzip",
                        "x-langfuse-ingestion-version": "4",
                    },
                )
            except httpx.ReadTimeout:
                outcome = self._check_timeout(body)
                if outcome == "delivered":
                    _receipt(batch, "observation_confirmed_after_timeout")
                    return
                if outcome != "absent" or attempt >= 2:
                    _failure("ReadTimeout" if outcome == "absent" else outcome, batch)
                    return
            except httpx.TransportError as exc:
                if attempt >= 2 and (
                    not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))
                    or self._closing
                    or attempt == 12
                    or time.monotonic() >= deadline
                ):
                    raise
            else:
                status = response.status_code
                if status == 200:
                    result = response.json() if response.content else {}
                    partial = result.get("partialSuccess") or result.get("partial_success") or {}
                    rejected = partial.get("rejectedSpans", partial.get("rejected_spans", 0))
                    if (
                        int(rejected)
                        or partial.get("errorMessage")
                        or partial.get("error_message")
                        or result.get("errors")
                        or result.get("error")
                    ):
                        _failure("partial_rejection", batch, status)
                    else:
                        _receipt(batch, "http_accepted")
                    return
                if status not in {408, 429, 500, 502, 503, 504} or attempt >= 2:
                    _failure("http_failure", batch, status)
                    return
            time.sleep(min(0.25 * (2**attempt), 8))

    def flush(self) -> None:
        with self._condition:
            self._flushing = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._queue and not self._busy)
            self._flushing = False
        self._sdk.flush()

    def shutdown(self) -> None:
        with self._condition:
            if self._closing:
                return
            self._closing = True
            self._condition.notify_all()
        atexit.unregister(self.shutdown)
        self._thread.join()
        self._sdk.shutdown()
