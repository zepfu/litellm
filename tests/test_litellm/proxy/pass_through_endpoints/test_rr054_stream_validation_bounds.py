"""RR-054 #14 stream-validation bounds / replay / TTFB regression tests.

Tests-only coverage for:
- chunk and byte overflow bounds on responses stream validation
- non-truncating replay when under bounds
- terminal event preservation on replay
- OpenRouter validator parity with the main bounds contract
- first-byte ordering / TTFB contract for validated streams

No production edits. Failures here document remaining RR-054 #14 gaps.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from typing import Any, AsyncIterator, Optional
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from starlette.responses import Response as StarletteResponse, StreamingResponse

from litellm.proxy._types import ProxyException
from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_candidate_calls as ccc,
    payload_validation as pv,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _completed_response_body(
    *,
    response_id: str = "resp_rr054_bounds",
    model: str = "test-model",
    text: str = "hello",
) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": model,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 3,
            "output_tokens": 5,
            "total_tokens": 8,
        },
    }


def _sse_event(event_type: str, payload: dict[str, Any]) -> bytes:
    return (
        f"event: {event_type}\n"
        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    ).encode("utf-8")


def _minimal_valid_stream_chunks(
    *,
    response_id: str = "resp_rr054_bounds",
    model: str = "test-model",
    text: str = "hello",
) -> list[bytes]:
    body = _completed_response_body(
        response_id=response_id,
        model=model,
        text=text,
    )
    return [
        _sse_event(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "output": [],
                },
            },
        ),
        _sse_event(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "delta": text,
            },
        ),
        _sse_event(
            "response.completed",
            {
                "type": "response.completed",
                "response": body,
            },
        ),
        b"data: [DONE]\n\n",
    ]


def _decode_chunk(chunk: Any) -> str:
    if isinstance(chunk, (bytes, bytearray)):
        return bytes(chunk).decode("utf-8", errors="replace")
    return str(chunk)


async def _drain_stream(response: StreamingResponse) -> list[Any]:
    chunks: list[Any] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    return chunks


def _rendered(chunks: list[Any]) -> str:
    return "".join(_decode_chunk(c) for c in chunks)


def _chunk_size(raw_chunk: Any) -> int:
    if isinstance(raw_chunk, (bytes, bytearray)):
        return len(raw_chunk)
    return len(str(raw_chunk).encode("utf-8", errors="replace"))


async def _upstream_from_chunks(
    chunks: list[Any],
    *,
    delay_s: float = 0.0,
    first_chunk_ready: Optional[asyncio.Event] = None,
) -> StreamingResponse:
    async def _gen() -> AsyncIterator[Any]:
        for index, chunk in enumerate(chunks):
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            if index == 0 and first_chunk_ready is not None:
                first_chunk_ready.set()
            yield chunk

    return StreamingResponse(_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Constants / ownership of bounds
# ---------------------------------------------------------------------------


def test_rr054_stream_validation_bounds_constants_are_positive() -> None:
    assert lpe._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS >= 1
    assert lpe._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES >= 1
    # Document the reviewed operational defaults so silent regressions fail loudly.
    assert lpe._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS == 5000
    assert lpe._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES == 8 * 1024 * 1024


def test_rr054_stream_validation_openrouter_source_declares_bound_helpers() -> None:
    """OpenRouter stream validator should share the same bound contract as main path.

    RR-054 #14 / OpenRouter parity: unbounded double-buffer is the residual gap.
    """
    source = inspect.getsource(ccc._validate_codex_auto_agent_openrouter_responses_stream)
    assert "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS" in source
    assert "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES" in source
    assert "peek.exhausted" in source


def test_rr054_stream_validation_main_path_source_enforces_bounds() -> None:
    source = inspect.getsource(pv._validate_codex_auto_agent_responses_payload)
    assert "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS" in source
    assert "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES" in source
    assert "peek.exhausted" in source
    assert '"peek limit (reason=%s chunks=%s bytes=%s max_chunks=%s "' in source
    assert 'peek.stop_reason == "pending_stream"' in source
    assert "complete upstream " in source
    assert "stream" in source


# ---------------------------------------------------------------------------
# Non-truncating replay + terminal preservation (under bounds)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rr054_stream_validation_under_bounds_replays_all_chunks_in_order() -> None:
    original = _minimal_valid_stream_chunks(text="under-bounds")
    upstream = await _upstream_from_chunks(original)

    response = await pv._validate_codex_auto_agent_responses_payload(
        upstream,
        adapter_model="test-model",
        adapter="codex_auto_agent_openai_responses",
        adapter_label="OpenAI Responses",
    )

    replayed = await _drain_stream(response)
    assert len(replayed) == len(original)
    assert [_decode_chunk(c) for c in replayed] == [
        _decode_chunk(c) for c in original
    ]
    rendered = _rendered(replayed)
    assert "response.completed" in rendered
    assert "under-bounds" in rendered
    assert "data: [DONE]" in rendered


@pytest.mark.asyncio
async def test_rr054_stream_validation_preserves_terminal_completed_event() -> None:
    original = _minimal_valid_stream_chunks(
        response_id="resp_terminal_keep",
        text="terminal-keep",
    )
    upstream = await _upstream_from_chunks(original)

    response = await pv._validate_codex_auto_agent_responses_payload(
        upstream,
        adapter_model="test-model",
        adapter="codex_auto_agent_openai_responses",
        adapter_label="OpenAI Responses",
    )
    rendered = _rendered(await _drain_stream(response))

    assert "event: response.completed" in rendered
    completed_line = next(
        line
        for line in rendered.splitlines()
        if line.startswith("data: ")
        and '"type": "response.completed"' in line.replace(" ", "")
        or (
            line.startswith("data: ")
            and '"type":"response.completed"' in line.replace(" ", "")
        )
    )
    # Tolerate both compact and spaced JSON encodings.
    payload = json.loads(completed_line.removeprefix("data: ").strip())
    assert payload["type"] == "response.completed"
    assert payload["response"]["id"] == "resp_terminal_keep"
    assert payload["response"]["status"] == "completed"
    assert "terminal-keep" in rendered


# ---------------------------------------------------------------------------
# Chunk / byte overflow
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rr054_stream_validation_chunk_overflow_replays_losslessly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Tiny cap so a valid multi-event stream overflows after the first few chunks.
    monkeypatch.setattr(lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 2)
    monkeypatch.setattr(
        lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES", 8 * 1024 * 1024
    )

    original = _minimal_valid_stream_chunks(text="chunk-overflow")
    assert len(original) > 2
    upstream = await _upstream_from_chunks(original)

    with patch.object(
        lpe, "_should_log_aawm_alias_routing_event", return_value=True
    ), patch.object(lpe.verbose_proxy_logger, "warning") as warning_mock:
        response = await pv._validate_codex_auto_agent_responses_payload(
            upstream,
            adapter_model="test-model",
            adapter="codex_auto_agent_openai_responses",
            adapter_label="OpenAI Responses",
            intake_context={
                "model_alias": "aawm-test",
                "session_id": "session-test",
                "litellm_call_id": "call-test",
                "trace_id": "trace-test",
            },
        )

    warning_mock.assert_called_once()
    warning_args = warning_mock.call_args.args
    assert "peek limit" in warning_args[0]
    assert warning_args[1] == "chunk_limit"
    assert warning_args[-5:] == (
        "test-model",
        "aawm-test",
        "session-test",
        "call-test",
        "trace-test",
    )
    replayed = await _drain_stream(response)
    assert [_decode_chunk(c) for c in replayed] == [
        _decode_chunk(c) for c in original
    ]
    assert "response.completed" in _rendered(replayed)


@pytest.mark.asyncio
async def test_rr054_stream_validation_byte_overflow_replays_losslessly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _minimal_valid_stream_chunks(text="byte-overflow")
    first_size = _chunk_size(original[0])
    # Allow only the first chunk by bytes; second chunk must trip overflow.
    monkeypatch.setattr(
        lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES", first_size
    )
    monkeypatch.setattr(
        lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 5000
    )

    upstream = await _upstream_from_chunks(original)
    with patch.object(
        lpe, "_should_log_aawm_alias_routing_event", return_value=True
    ), patch.object(lpe.verbose_proxy_logger, "warning") as warning_mock:
        response = await pv._validate_codex_auto_agent_responses_payload(
            upstream,
            adapter_model="test-model",
            adapter="codex_auto_agent_openai_responses",
            adapter_label="OpenAI Responses",
        )

    warning_mock.assert_called_once()
    assert warning_mock.call_args.args[1] == "byte_limit"
    replayed = await _drain_stream(response)
    assert [_decode_chunk(c) for c in replayed] == [
        _decode_chunk(c) for c in original
    ]
    assert "response.completed" in _rendered(replayed)


@pytest.mark.asyncio
async def test_rr054_stream_validation_pending_stream_is_not_logged_as_overflow() -> None:
    first_chunk_ready = asyncio.Event()
    release_second_chunk = asyncio.Event()
    chunks = _minimal_valid_stream_chunks(text="pending-stream")

    async def _pending_upstream() -> AsyncIterator[bytes]:
        first_chunk_ready.set()
        yield chunks[0]
        await release_second_chunk.wait()
        for chunk in chunks[1:]:
            yield chunk

    upstream = StreamingResponse(
        _pending_upstream(),
        media_type="text/event-stream",
    )
    with patch.object(lpe.verbose_proxy_logger, "warning") as warning_mock, patch.object(
        lpe.verbose_proxy_logger, "debug"
    ) as debug_mock:
        response = await pv._validate_codex_auto_agent_responses_payload(
            upstream,
            adapter_model="kimi_code/k3-max",
            adapter="codex_kimi_chat_completions_adapter",
            adapter_label="Kimi Code",
            intake_context={
                "model_alias": "sota-moonshot",
                "session_id": "session-pending",
                "litellm_call_id": "call-pending",
                "trace_id": "trace-pending",
            },
        )
        await first_chunk_ready.wait()
        release_second_chunk.set()
        replayed = await _drain_stream(response)

    warning_mock.assert_not_called()
    debug_mock.assert_called_once()
    debug_args = debug_mock.call_args.args
    assert debug_args[1] == "pending_stream"
    assert debug_args[-5:] == (
        "kimi_code/k3-max",
        "sota-moonshot",
        "session-pending",
        "call-pending",
        "trace-pending",
    )
    assert [_decode_chunk(c) for c in replayed] == [
        _decode_chunk(c) for c in chunks
    ]


@pytest.mark.asyncio
async def test_rr054_stream_validation_overflow_bypasses_validation_without_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overflow still validates and rejects a failed terminal response."""
    monkeypatch.setattr(lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 1)

    failed_body = {
        "id": "resp_failed",
        "object": "response",
        "status": "failed",
        "model": "test-model",
        "output": [],
        "error": {"type": "upstream_error", "message": "boom"},
    }
    chunks = [
        _sse_event(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_failed",
                    "status": "in_progress",
                    "model": "test-model",
                    "output": [],
                },
            },
        ),
        _sse_event(
            "response.failed",
            {"type": "response.failed", "response": failed_body},
        ),
        b"data: [DONE]\n\n",
    ]
    upstream = await _upstream_from_chunks(chunks)

    response = await pv._validate_codex_auto_agent_responses_payload(
        upstream,
        adapter_model="test-model",
        adapter="codex_auto_agent_openai_responses",
        adapter_label="OpenAI Responses",
    )
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException):
        await _drain_stream(response)


@pytest.mark.asyncio
async def test_rr054_kimi_stream_overflow_restores_parallel_collaboration_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        lpe,
        "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES",
        64 * 1024,
    )
    monkeypatch.setattr(
        lpe,
        "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS",
        5000,
    )

    function_calls = [
        {
            "type": "function_call",
            "id": f"fc_spawn_{index}",
            "call_id": f"call_spawn_{index}",
            "name": "spawn_agent",
            "arguments": json.dumps(
                {
                    "task_name": f"child_{index}",
                    "message": "inspect the assigned scope",
                }
            ),
        }
        for index in range(2)
    ]
    response_body = {
        "id": "resp_kimi_parallel_spawn",
        "object": "response",
        "status": "completed",
        "model": "kimi_code/k3-max",
        "output": function_calls,
    }
    chunks = [
        _sse_event(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": response_body["id"],
                    "object": "response",
                    "status": "in_progress",
                    "model": response_body["model"],
                    "output": [],
                },
            },
        ),
        _sse_event(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_large",
                "output_index": 0,
                "delta": "x" * (70 * 1024),
            },
        ),
        *[
            event
            for output_index, function_call in enumerate(function_calls, start=1)
            for event in (
                _sse_event(
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": output_index,
                        "item": function_call,
                    },
                ),
                _sse_event(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": output_index,
                        "item": function_call,
                    },
                ),
            )
        ],
        _sse_event(
            "response.completed",
            {
                "type": "response.completed",
                "response": response_body,
            },
        ),
        b"data: [DONE]\n\n",
    ]
    upstream = await _upstream_from_chunks(chunks)

    response = await pv._validate_codex_auto_agent_responses_payload(
        upstream,
        adapter_model="kimi_code/k3-max",
        adapter="codex_kimi_chat_completions_adapter",
        adapter_label="Kimi Code",
        request_body={
            "model": "kimi_code/k3-max",
            "tools": [
                {
                    "type": "namespace",
                    "name": "collaboration",
                    "tools": [
                        {
                            "type": "function",
                            "name": "spawn_agent",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                            },
                        }
                    ],
                }
            ],
        },
    )

    rendered = _rendered(await _drain_stream(response))
    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in rendered.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    item_payloads = [
        payload
        for payload in payloads
        if payload.get("type")
        in {"response.output_item.added", "response.output_item.done"}
    ]
    assert len(item_payloads) == 4
    assert {
        payload["item"]["call_id"] for payload in item_payloads
    } == {"call_spawn_0", "call_spawn_1"}
    assert all(
        payload["item"]["namespace"] == "collaboration"
        for payload in item_payloads
    )

    completed_payload = next(
        payload
        for payload in payloads
        if payload.get("type") == "response.completed"
    )
    assert [
        item["namespace"] for item in completed_payload["response"]["output"]
    ] == ["collaboration", "collaboration"]
    assert "x" * 1024 in rendered
    assert rendered.endswith("data: [DONE]\n\n")


# ---------------------------------------------------------------------------
# OpenRouter parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rr054_stream_validation_openrouter_under_bounds_non_truncating_replay() -> None:
    original = _minimal_valid_stream_chunks(
        response_id="resp_or_under",
        model="openrouter/test",
        text="openrouter-under",
    )
    upstream = await _upstream_from_chunks(original)

    response = await ccc._validate_codex_auto_agent_openrouter_responses_stream(
        upstream,
        adapter_model="openrouter/test",
    )
    replayed = await _drain_stream(response)
    assert [_decode_chunk(c) for c in replayed] == [
        _decode_chunk(c) for c in original
    ]
    assert "response.completed" in _rendered(replayed)
    assert "openrouter-under" in _rendered(replayed)


@pytest.mark.asyncio
async def test_rr054_stream_validation_openrouter_chunk_overflow_matches_main_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 2)
    monkeypatch.setattr(
        lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES", 8 * 1024 * 1024
    )

    original = _minimal_valid_stream_chunks(
        response_id="resp_or_overflow",
        model="openrouter/test",
        text="openrouter-overflow",
    )
    assert len(original) > 2
    upstream = await _upstream_from_chunks(original)

    response = await ccc._validate_codex_auto_agent_openrouter_responses_stream(
        upstream,
        adapter_model="openrouter/test",
    )
    replayed = await _drain_stream(response)

    assert [_decode_chunk(c) for c in replayed] == [
        _decode_chunk(c) for c in original
    ]


@pytest.mark.asyncio
async def test_rr054_stream_validation_openrouter_byte_overflow_matches_main_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _minimal_valid_stream_chunks(
        response_id="resp_or_byte",
        model="openrouter/test",
        text="openrouter-byte",
    )
    first_size = _chunk_size(original[0])
    monkeypatch.setattr(
        lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES", first_size
    )
    monkeypatch.setattr(
        lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 5000
    )

    upstream = await _upstream_from_chunks(original)
    response = await ccc._validate_codex_auto_agent_openrouter_responses_stream(
        upstream,
        adapter_model="openrouter/test",
    )
    replayed = await _drain_stream(response)
    assert [_decode_chunk(c) for c in replayed] == [
        _decode_chunk(c) for c in original
    ]


# ---------------------------------------------------------------------------
# First-byte ordering / TTFB contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rr054_stream_validation_replay_preserves_first_chunk_identity() -> None:
    original = _minimal_valid_stream_chunks(text="first-byte-order")
    upstream = await _upstream_from_chunks(original)

    response = await pv._validate_codex_auto_agent_responses_payload(
        upstream,
        adapter_model="test-model",
        adapter="codex_auto_agent_openai_responses",
        adapter_label="OpenAI Responses",
    )
    replayed = await _drain_stream(response)

    assert _decode_chunk(replayed[0]) == _decode_chunk(original[0])
    assert "response.created" in _decode_chunk(replayed[0])
    # Ordering contract: completed is never before the first delta/created chunks.
    created_idx = next(
        i for i, c in enumerate(replayed) if "response.created" in _decode_chunk(c)
    )
    completed_idx = next(
        i for i, c in enumerate(replayed) if "response.completed" in _decode_chunk(c)
    )
    assert created_idx < completed_idx


@pytest.mark.asyncio
async def test_rr054_stream_validation_ttfb_does_not_wait_for_full_upstream_completion() -> None:
    """Validated streams must not collapse TTFB to full upstream completion time.

    RR-054 #14: buffering the entire SSE before replaying destroys streaming
    TTFB. Client-visible first byte should become available before the upstream
    iterator finishes producing later chunks.
    """
    chunks = _minimal_valid_stream_chunks(text="ttfb-contract")
    # Slow tail after the first event so full-drain validation is distinguishable.
    slow_tail_delay_s = 0.15

    async def _slow_upstream() -> AsyncIterator[bytes]:
        yield chunks[0]
        for chunk in chunks[1:]:
            await asyncio.sleep(slow_tail_delay_s)
            yield chunk

    upstream = StreamingResponse(_slow_upstream(), media_type="text/event-stream")

    validated = await pv._validate_codex_auto_agent_responses_payload(
        upstream,
        adapter_model="test-model",
        adapter="codex_auto_agent_openai_responses",
        adapter_label="OpenAI Responses",
    )

    # Desired contract: body_iterator is usable and first byte arrives without
    # waiting for the whole upstream completion budget.
    # For a full-buffer-then-replay implementation this fails because
    # `_validate_*` only returns after the upstream is fully drained.
    started = time.monotonic()
    # The await above already waited for full validation in the current design.
    # Measure residual latency to first client chunk from return of validate().
    first = await validated.body_iterator.__anext__()
    to_first_after_return = time.monotonic() - started
    await validated.body_iterator.aclose()

    assert "response.created" in _decode_chunk(first)
    # Residual replay of an already-buffered stream should be near-instant.
    assert to_first_after_return < 0.05

    # Stronger TTFB contract: validation itself must not serialize behind the
    # full slow tail. Approximate by comparing against (n-1)*delay budget.
    # We re-run with a probe that records when first upstream chunk was ready
    # vs when the client can first read.
    first_ready = asyncio.Event()
    client_first_at: dict[str, float] = {}
    upstream_first_at: dict[str, float] = {}

    async def _instrumented() -> AsyncIterator[bytes]:
        upstream_first_at["t"] = time.monotonic()
        first_ready.set()
        yield chunks[0]
        for chunk in chunks[1:]:
            await asyncio.sleep(slow_tail_delay_s)
            yield chunk

    upstream2 = StreamingResponse(_instrumented(), media_type="text/event-stream")

    async def _validate_and_read_first() -> None:
        validated2 = await pv._validate_codex_auto_agent_responses_payload(
            upstream2,
            adapter_model="test-model",
            adapter="codex_auto_agent_openai_responses",
            adapter_label="OpenAI Responses",
        )
        first_chunk = await validated2.body_iterator.__anext__()
        client_first_at["t"] = time.monotonic()
        assert "response.created" in _decode_chunk(first_chunk)
        await validated2.body_iterator.aclose()

    validation_task = asyncio.create_task(_validate_and_read_first())
    # Validation must start before the upstream generator can publish first_ready.
    await asyncio.wait_for(first_ready.wait(), timeout=1.0)
    await asyncio.wait_for(validation_task, timeout=1.0)

    assert "t" in upstream_first_at and "t" in client_first_at
    lag = client_first_at["t"] - upstream_first_at["t"]
    full_tail_budget = slow_tail_delay_s * (len(chunks) - 1)
    # Client first-byte lag must be materially less than waiting for full drain.
    assert lag < full_tail_budget * 0.5, (
        f"TTFB collapsed to full upstream completion: lag={lag:.3f}s "
        f"full_tail_budget={full_tail_budget:.3f}s"
    )


@pytest.mark.asyncio
async def test_rr054_stream_validation_openrouter_ttfb_parity_with_main_contract() -> None:
    chunks = _minimal_valid_stream_chunks(
        response_id="resp_or_ttfb",
        model="openrouter/test",
        text="openrouter-ttfb",
    )
    slow_tail_delay_s = 0.15
    upstream_first_at: dict[str, float] = {}
    client_first_at: dict[str, float] = {}

    async def _instrumented() -> AsyncIterator[bytes]:
        upstream_first_at["t"] = time.monotonic()
        yield chunks[0]
        for chunk in chunks[1:]:
            await asyncio.sleep(slow_tail_delay_s)
            yield chunk

    upstream = StreamingResponse(_instrumented(), media_type="text/event-stream")
    validated = await ccc._validate_codex_auto_agent_openrouter_responses_stream(
        upstream,
        adapter_model="openrouter/test",
    )
    first = await validated.body_iterator.__anext__()
    client_first_at["t"] = time.monotonic()
    assert "response.created" in _decode_chunk(first)
    await validated.body_iterator.aclose()

    lag = client_first_at["t"] - upstream_first_at["t"]
    full_tail_budget = slow_tail_delay_s * (len(chunks) - 1)
    assert lag < full_tail_budget * 0.5, (
        f"OpenRouter TTFB collapsed to full upstream completion: lag={lag:.3f}s "
        f"full_tail_budget={full_tail_budget:.3f}s"
    )

# ---------------------------------------------------------------------------
# D1-813 output-limit terminal classification
# ---------------------------------------------------------------------------


_ZAI_MANAGED = (
    "codex_zai_coding_plan_chat_completions_adapter",
    "zai_coding_plan/glm-5.4",
    "Z.AI Coding Plan",
)
_ALIBABA_MANAGED = (
    "codex_alibaba_token_plan_chat_completions_adapter",
    "alibaba_token_plan/glm-5.4",
    "Alibaba Token Plan",
)


def _capped_response_body(
    model: str,
    *,
    reasoning_only: bool = False,
    status: str = "incomplete",
    incomplete_reason: str = "max_output_tokens",
) -> dict[str, Any]:
    if reasoning_only:
        output = [
            {
                "type": "reasoning",
                "id": "rs_capped",
                "status": "incomplete",
                "summary": [{"type": "summary_text", "text": "synthetic summary"}],
                "content": [{"type": "reasoning_text", "text": "synthetic reasoning"}],
            }
        ]
    else:
        output = [
            {
                "type": "message",
                "id": "msg_capped",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "synthetic output"}],
            }
        ]
    return {
        "id": "resp_capped",
        "object": "response",
        "created_at": 1,
        "status": status,
        "incomplete_details": {"reason": incomplete_reason},
        "model": model,
        "output": output,
    }


def _terminal_stream(body: dict[str, Any], event_type: str) -> list[bytes]:
    return [
        _sse_event(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": body["id"],
                    "object": "response",
                    "status": "in_progress",
                    "model": body["model"],
                    "output": [],
                },
            },
        ),
        _sse_event(event_type, {"type": event_type, "response": body}),
        b"data: [DONE]\n\n",
    ]


@pytest.mark.parametrize(
    "exit_kind,managed,event_type,reasoning_only",
    [
        ("json", _ZAI_MANAGED, None, True),
        ("json", _ALIBABA_MANAGED, None, False),
        ("incremental", _ZAI_MANAGED, "response.completed", False),
        ("incremental", _ALIBABA_MANAGED, "response.completed", True),
        ("buffered", _ZAI_MANAGED, "response.completed", True),
        ("buffered", _ALIBABA_MANAGED, "response.completed", False),
        ("incremental", _ZAI_MANAGED, "response.incomplete", True),
        ("buffered", _ALIBABA_MANAGED, "response.incomplete", True),
    ],
    ids=lambda value: value[0] if isinstance(value, tuple) else str(value),
)
@pytest.mark.asyncio
async def test_d1_813_managed_output_limit_accepted_through_public_validator(
    exit_kind: str,
    managed: tuple[str, str, str],
    event_type: Optional[str],
    reasoning_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, model, label = managed
    body = _capped_response_body(model, reasoning_only=reasoning_only)
    if exit_kind == "json":
        response = StarletteResponse(
            content=json.dumps(body), media_type="application/json"
        )
        validated = await pv._validate_codex_auto_agent_responses_payload(
            response,
            adapter_model=model,
            adapter=adapter,
            adapter_label=label,
        )
        assert validated is response
        assert json.loads(validated.body) == body
        return

    assert event_type is not None
    original = _terminal_stream(body, event_type)
    monkeypatch.setattr(
        lpe,
        "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS",
        5000 if exit_kind == "buffered" else 1,
    )
    real_collector = lpe._collect_responses_response_from_stream
    collector_calls: list[dict[str, Any]] = []

    async def collector_spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = await real_collector(*args, **kwargs)
        collector_calls.append(kwargs)
        return result

    monkeypatch.setattr(lpe, "_collect_responses_response_from_stream", collector_spy)
    validated = await pv._validate_codex_auto_agent_responses_payload(
        await _upstream_from_chunks(original),
        adapter_model=model,
        adapter=adapter,
        adapter_label=label,
    )
    state = validated._aawm_responses_validation_state
    if exit_kind == "incremental":
        assert state["complete"] is False
    replayed = await _drain_stream(validated)
    assert [_decode_chunk(chunk) for chunk in replayed] == [
        _decode_chunk(chunk) for chunk in original
    ]
    assert state["complete"] is True
    assert state["valid"] is True
    assert state["terminal_status"] == "incomplete"
    if exit_kind == "buffered":
        assert len(collector_calls) == 1
        assert collector_calls[0]["terminal_metadata"] == {"event_type": event_type}
    else:
        assert collector_calls == []
    if reasoning_only:
        terminal = json.loads(_decode_chunk(replayed[-2]).split("data: ", 1)[1])
        assert terminal["response"]["output"] == body["output"]


@pytest.mark.parametrize(
    "body_error", [False, True], ids=["other-reason", "body-error"]
)
@pytest.mark.asyncio
async def test_d1_813_nonstream_rejection_boundary(body_error: bool) -> None:
    adapter, model, label = _ZAI_MANAGED
    body = _capped_response_body(
        model,
        incomplete_reason="max_output_tokens" if body_error else "content_filter",
    )
    if body_error:
        body["error"] = {"code": "server_error", "message": "synthetic failure"}
    response = StarletteResponse(
        content=json.dumps(body), media_type="application/json"
    )
    with pytest.raises((HTTPException, ProxyException)) as exc_info:
        await pv._validate_codex_auto_agent_responses_payload(
            response,
            adapter_model=model,
            adapter=adapter,
            adapter_label=label,
        )
    exc = exc_info.value
    error_code = vars(exc).get("status_code") or vars(exc).get("code")
    assert int(error_code) == 502


@pytest.mark.parametrize(
    "event_type,status,buffered,malformed_output",
    [
        ("response.failed", "incomplete", True, False),
        ("response.incomplete", "completed", False, False),
        ("response.completed", "incomplete", True, True),
    ],
    ids=["failed-cap", "incomplete-completed", "malformed-cap"],
)
@pytest.mark.asyncio
async def test_d1_813_stream_failure_and_shape_precedence(
    event_type: str,
    status: str,
    buffered: bool,
    malformed_output: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, model, label = _ALIBABA_MANAGED
    body = _capped_response_body(model, status=status)
    if malformed_output:
        body["output"] = [{"type": "message", "id": "msg_bad"}]
    original = _terminal_stream(body, event_type)
    monkeypatch.setattr(
        lpe,
        "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS",
        5000 if buffered else 1,
    )
    with pytest.raises((HTTPException, ProxyException)) as exc_info:
        validated = await pv._validate_codex_auto_agent_responses_payload(
            await _upstream_from_chunks(original),
            adapter_model=model,
            adapter=adapter,
            adapter_label=label,
        )
        await _drain_stream(validated)
    exc = exc_info.value
    error_code = vars(exc).get("status_code") or vars(exc).get("code")
    assert int(error_code) == 502


@pytest.mark.asyncio
async def test_d1_813_collector_metadata_matches_selected_terminal_body() -> None:
    body = _capped_response_body(_ZAI_MANAGED[1], reasoning_only=True)
    original = [
        *[
            _sse_event(
                "response.reasoning_summary_text.delta",
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": "rs_capped",
                    "output_index": 0,
                    "delta": "x",
                },
            )
            for _ in range(51)
        ],
        _sse_event(
            "response.completed", {"type": "response.completed", "response": body}
        ),
        _sse_event("response.failed", {"type": "response.failed"}),
    ]
    summaries: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}
    collected = await lpe._collect_responses_response_from_stream(
        await _upstream_from_chunks(original),
        event_summaries=summaries,
        terminal_metadata=metadata,
    )
    assert len(summaries) == 50
    assert metadata == {"event_type": "response.completed"}
    assert collected["id"] == body["id"]
    assert collected["status"] == "incomplete"
    assert collected["output"][0] == body["output"][0]
    assert "terminal_metadata" not in collected


@pytest.mark.asyncio
async def test_d1_813_incremental_cap_preserves_first_byte_and_replay() -> None:
    adapter, model, label = _ZAI_MANAGED
    original = _terminal_stream(_capped_response_body(model), "response.completed")
    tail_started = asyncio.Event()
    release_tail = asyncio.Event()

    async def delayed_upstream() -> AsyncIterator[bytes]:
        yield original[0]
        tail_started.set()
        await release_tail.wait()
        for chunk in original[1:]:
            yield chunk

    validation = asyncio.create_task(
        pv._validate_codex_auto_agent_responses_payload(
            StreamingResponse(delayed_upstream(), media_type="text/event-stream"),
            adapter_model=model,
            adapter=adapter,
            adapter_label=label,
        )
    )
    await asyncio.wait_for(tail_started.wait(), timeout=1)
    validated = await asyncio.wait_for(validation, timeout=1)
    first = await asyncio.wait_for(validated.body_iterator.__anext__(), timeout=1)
    assert _decode_chunk(first) == _decode_chunk(original[0])
    release_tail.set()
    replayed = [first, *await _drain_stream(validated)]
    assert [_decode_chunk(chunk) for chunk in replayed] == [
        _decode_chunk(chunk) for chunk in original
    ]
