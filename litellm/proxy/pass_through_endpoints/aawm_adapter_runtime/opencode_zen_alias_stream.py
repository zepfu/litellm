"""OpenCode Zen alias first-event peek (OC-009).

Alias streams commit session ownership only after one bounded valid
Responses SSE event. A pre-first exception or a first ``response.failed``
event closes the candidate stream, stays fallback-eligible, and does not
set deferred promotion. The shared aiohttp session is never closed.

``peek_streaming_response`` buffers one chunk, then reads one more. That
second read is stopped after the first event so a later failure stays on
the returned body. The buffered event is replayed once from the helper's
buffer; the original iterator resumes unread.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Optional

from fastapi.responses import StreamingResponse

from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    streaming as _aawm_alias_streaming,
)

_OPENCODE_ZEN_ALIAS_PEEK_MAX_CHUNKS = 1
_OPENCODE_ZEN_ALIAS_PEEK_MAX_BYTES = 65536
_FAILED_EVENT_TYPE = "response.failed"
_TERMINAL_EVENT_TYPES = frozenset(
    {"response.completed", "response.failed", "response.incomplete"}
)
_DONE_MARKER = "data: [DONE]"


class OpenCodeZenAliasStreamTracker:
    """Exact alias-stream counters tests can read. Does not close sessions."""

    def __init__(self) -> None:
        self.cancellation_count = 0
        self.close_count = 0
        self.replay_count = 0
        self.terminal_event_count = 0
        self.done_count = 0
        self._closed = False

    def note_replay(self, chunk: Any) -> None:
        self.replay_count += 1
        self._note_chunk(chunk)

    def note_chunk(self, chunk: Any) -> None:
        self._note_chunk(chunk)

    def note_cancellation(self) -> None:
        self.cancellation_count += 1

    def note_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.close_count += 1

    def _note_chunk(self, chunk: Any) -> None:
        text = _chunk_text(chunk)
        if _DONE_MARKER in text:
            self.done_count += 1
        event_type = _responses_event_type_from_chunk(chunk)
        if event_type in _TERMINAL_EVENT_TYPES:
            self.terminal_event_count += 1


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, (bytes, bytearray, memoryview)):
        return bytes(chunk).decode("utf-8", errors="replace")
    return str(chunk)


def _responses_event_type_from_chunk(chunk: Any) -> Optional[str]:
    """Read the Responses event type from one SSE chunk. Never the body text."""
    text = _chunk_text(chunk)
    event_name: Optional[str] = None
    data_payload: Optional[str] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip() or None
        elif line.startswith("data:"):
            data_payload = line[len("data:") :].strip()
    if data_payload and data_payload != "[DONE]":
        try:
            payload = json.loads(data_payload)
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            payload_type = payload.get("type")
            if isinstance(payload_type, str) and payload_type:
                return payload_type
    return event_name


def zen_alias_first_event_failed(chunk: Any) -> bool:
    return _responses_event_type_from_chunk(chunk) == _FAILED_EVENT_TYPE


async def close_opencode_zen_candidate_stream(resource: Any) -> None:
    """Close one candidate stream. Never close a shared aiohttp session."""
    if resource is None:
        return
    close = getattr(resource, "aclose", None)
    if not callable(close):
        close = getattr(resource, "close", None)
    if not callable(close):
        return
    result = close()
    if hasattr(result, "__await__"):
        await result


def _iter_with_tracker(
    body: Any,
    tracker: OpenCodeZenAliasStreamTracker,
    *,
    skip_chunks: int = 0,
) -> AsyncIterator[Any]:
    async def _tracked() -> AsyncIterator[Any]:
        iterator = body.__aiter__()
        skipped = 0
        try:
            async for chunk in iterator:
                if skipped < skip_chunks:
                    skipped += 1
                    yield chunk
                    continue
                tracker.note_chunk(chunk)
                yield chunk
        except BaseException:
            tracker.note_cancellation()
            raise
        finally:
            tracker.note_close()

    return _tracked()


def _raise_alias_first_event_failure(exc: BaseException) -> None:
    """Attach alias ZenFailure and raise into the candidate loop.

    A bare exception has no upstream status. The SSE iterator classifies it
    before this helper runs, and that cache is terminal/502 with fallback
    off. Stamp 503 first, drop the stale cache, then classify again so the
    shared policy records a transient alias failure that can fall back.
    """
    if not isinstance(exc, Exception):
        raise exc
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_candidate_calls import (
        _opencode_zen_alias_stream_error,
    )

    if not isinstance(getattr(exc, "status_code", None), int):
        try:
            exc.status_code = 503
        except (AttributeError, TypeError):
            setattr(exc, "status_code", 503)
        # The pre-first SSE hook already cached a terminal/502 ZenFailure.
        # That cache ignores a later status stamp, so drop it and classify
        # the stamped 503.
        try:
            delattr(exc, "_aawm_zen_failure")
        except (AttributeError, TypeError):
            pass
    _opencode_zen_alias_stream_error(exc)
    raise exc


class _StopAfterFirst:
    """Tell the shared peek helper the stream paused after one event.

    ``peek_streaming_response`` always reads one chunk past the buffer, and
    it closes the iterator when that read ends. Closing this wrapper must
    not close the real upstream iterator; the reconstructed body resumes it.
    """

    def __init__(self, source: Any) -> None:
        self._source = source.__aiter__()
        self._yielded = False

    def __aiter__(self) -> "_StopAfterFirst":
        return self

    async def __anext__(self) -> Any:
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return await self._source.__anext__()

    async def aclose(self) -> None:
        return None


async def _peek_one_event(
    stream_response: StreamingResponse,
    *,
    max_chunks: int,
    max_bytes: int,
) -> Any:
    """Peek one event through the shared helper, then resume the real iterator."""
    source = stream_response.body_iterator.__aiter__()
    stream_response.body_iterator = _StopAfterFirst(source)
    try:
        peek = await _aawm_alias_streaming.peek_streaming_response(
            stream_response,
            max_chunks=max_chunks,
            max_bytes=max_bytes,
        )
    except BaseException:
        await _close_quietly(source)
        raise
    if not peek.buffered_chunks:
        await _close_quietly(source)
        return peek

    # The helper's reconstructed body is the async generator it is still
    # driving. Copy the one buffered event out and resume the original
    # iterator, which was not closed.
    replayed = list(peek.buffered_chunks)

    async def _resume() -> AsyncIterator[Any]:
        for chunk in replayed:
            yield chunk
        async for chunk in source:
            yield chunk

    peek.response.body_iterator = _resume()
    return peek


async def _close_quietly(resource: Any) -> None:
    close = getattr(resource, "aclose", None)
    if not callable(close):
        return
    try:
        result = close()
        if hasattr(result, "__await__"):
            await result
    except BaseException:
        return


async def commit_opencode_zen_alias_stream_after_first_event(
    stream_response: StreamingResponse,
    *,
    completion_response: Any,
    shared_session: Any = None,
    max_chunks: int = _OPENCODE_ZEN_ALIAS_PEEK_MAX_CHUNKS,
    max_bytes: int = _OPENCODE_ZEN_ALIAS_PEEK_MAX_BYTES,
    tracker: Optional[OpenCodeZenAliasStreamTracker] = None,
) -> StreamingResponse:
    """Peek one event. Commit only when that event is a valid Responses event.

    ``shared_session`` is accepted so callers can prove it is not closed.
    Pre-first failure closes ``completion_response`` only.
    """
    _ = shared_session
    tracker = tracker or OpenCodeZenAliasStreamTracker()
    setattr(stream_response, "_aawm_opencode_zen_alias_stream_tracker", tracker)
    try:
        peek = await _peek_one_event(
            stream_response,
            max_chunks=max_chunks,
            max_bytes=max_bytes,
        )
    except BaseException as exc:
        await close_opencode_zen_candidate_stream(completion_response)
        tracker.note_close()
        _raise_alias_first_event_failure(exc)

    first_event = peek.buffered_chunks[0] if peek.buffered_chunks else None
    if first_event is None or zen_alias_first_event_failed(first_event):
        await close_opencode_zen_candidate_stream(completion_response)
        tracker.note_close()
        failure = RuntimeError(
            "OpenCode Zen alias stream failed before commit"
            if first_event is not None
            else "OpenCode Zen alias stream produced no first event"
        )
        setattr(failure, "status_code", 503)
        setattr(failure, "_aawm_provider_returned", True)
        setattr(failure, "attempted_provider_call", True)
        _raise_alias_first_event_failure(failure)

    tracker.note_replay(first_event)
    peeked = peek.response
    peeked.body_iterator = _iter_with_tracker(
        peeked.body_iterator,
        tracker,
        skip_chunks=1,
    )
    setattr(peeked, "_aawm_opencode_zen_alias_stream_tracker", tracker)
    setattr(peeked, "_aawm_session_owner_promotion_deferred", True)
    return peeked
