"""D1-634: recover Responses streams that fail before the first client byte."""

from __future__ import annotations

import asyncio
import copy
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
import pytest
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import Response

from litellm.proxy._types import ProxyException
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.error_signals import (
    _RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES,
    _is_openai_alpha_capacity_retry_enabled,
    plan_responses_pre_commit_retry,
)
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    _classify_codex_auto_agent_retryable_exhaustion,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    OpenAIResponsesWireTrace,
    _build_native_responses_wrapper_failure_body,
    _classify_passthrough_raw_http_error,
    _execute_passthrough_pre_first_byte_with_hidden_retries,
    _is_openai_alpha_capacity_retry_target,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    PassThroughStreamingHandler,
    ResponsesStreamPreCommitFailure,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_events import (
    ParsedResponsesEvent,
    ResponsesBoundFailure,
    ResponsesEventPipeline,
    responses_emissions_from_chunk,
    responses_events_from_chunk,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.capacity_recovery import (
    CapacityRecoveryObservation,
    get_or_create_capacity_recovery_owner,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType


def _configure_precommit_overload_client(
    mock_client_obj,
    upstream_response,
    mock_logging_obj,
    custom_body,
    stream_request,
):
    mock_client_obj.client = MagicMock()
    mock_client_obj.client.send = AsyncMock(return_value=upstream_response)
    if stream_request:
        # Retain the committed live handoff used to exercise wrapper failure.
        mock_client_obj.client.build_request.side_effect = (
            lambda **kwargs: httpx.Request(
                kwargs.get("method", "POST"),
                kwargs["url"],
                headers=kwargs["headers"],
                json=kwargs.get("json"),
            )
        )
    else:
        mock_client_obj.client.build_request.side_effect = httpx.Request
    mock_logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
    mock_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)


def _successful_peek_native_sse_chunks() -> list[bytes]:
    item_id = "msg_peeked"

    def delta(value: str) -> bytes:
        return _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": value,
            },
        )

    return [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_peeked",
                    "object": "response",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                },
            },
        ),
        delta("prefix-delta-0"),
        *(delta(f"delta-{index}") for index in range(200)),
        _sse(
            "response.completed",
            {
                "type": "response.completed",
                "response": {"id": "resp_peeked", "status": "completed"},
            },
        ),
        b"data: [DONE]\n\n",
    ]


def _sse(event_type: str, payload: dict[str, Any], *, ensure_ascii: bool = True) -> bytes:
    return (
        f"event: {event_type}\ndata: "
        + json.dumps(payload, separators=(",", ":"), ensure_ascii=ensure_ascii)
        + "\n\n"
    ).encode("utf-8")


def test_responses_event_pipeline_preserves_unicode_line_separators_in_json_strings():
    delta = "before\u2028middle\u2029after"
    pipeline = ResponsesEventPipeline()

    events = pipeline.feed(
        _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_unicode",
                "delta": delta,
            },
            ensure_ascii=False,
        )
    )

    assert len(events) == 1
    assert events[0].event_type == "response.output_text.delta"
    assert events[0].is_malformed is False
    assert events[0].payload["delta"] == delta


def _failed_lifecycle_stream(
    *,
    code: str = "server_overloaded",
    message: str = "The server is currently overloaded. Please try again later.",
) -> list[bytes]:
    return [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_failed",
                    "object": "response",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "response.in_progress",
            {
                "type": "response.in_progress",
                "response": {
                    "id": "resp_failed",
                    "object": "response",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "error",
            {
                "type": "error",
                "error": {
                    "type": "server_error",
                    "code": code,
                    "message": message,
                },
            },
        ),
        _sse(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    "id": "resp_failed",
                    "object": "response",
                    "status": "failed",
                    "model": "gpt-5.4",
                    "output": [],
                    "error": {
                        "type": "server_error",
                        "code": code,
                        "message": message,
                    },
                },
            },
        ),
    ]


class _FakeUpstreamStream:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.aiter_calls = 0
        self.yielded_chunks = 0
        self.close_calls = 0
        self.status_code = 200
        self.headers = httpx.Headers({"content-type": "text/event-stream"})
        self.request = httpx.Request(
            "POST",
            "https://chatgpt.com/backend-api/codex/responses",
        )

    async def aiter_bytes(self):
        self.aiter_calls += 1
        for chunk in self._chunks:
            self.yielded_chunks += 1
            yield chunk

    async def aclose(self) -> None:
        self.close_calls += 1


class _ClosableAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.close_calls = 0

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.close_calls += 1


def _route_kwargs() -> dict[str, Any]:
    return {
        "litellm_params": {
            "metadata": {
                "aawm_route_rollup_context": {
                    "group_header_label": "litellm#Codex[0.141.0]",
                    "incoming_endpoint": "/openai_passthrough/responses",
                    "outgoing_target": "chatgpt.com/backend-api/codex/responses",
                    "model_label": "gpt-5.4",
                    "reasoning_effort": "high",
                }
            }
        },
        "standard_logging_object": {"metadata": {}, "request_tags": []},
    }


def _responses_request(body: dict[str, Any]) -> Request:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/v1/responses",
            "raw_path": b"/openai_passthrough/v1/responses",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )
    request.scope["parsed_body"] = (tuple(body.keys()), body)
    return request


def _direct_codex_selection() -> dict[str, Any]:
    candidate = {
        "provider": "openai",
        "model": "gpt-5.4",
        "route_family": "codex_responses",
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
    }
    return {
        "candidate": candidate,
        "lane_key": candidate["codex_oauth_lane_key"],
        "cooldown_key": "openai:gpt-5.4:codex-oauth:account1:hash-account-1",
        "request_mode": "ordinary_continuation",
        "canonical_session_identity": "session-1",
        "session_owner_identity": "session-1",
    }


async def _run_direct_responses_runtime_case(
    body: dict[str, Any],
    base_handler: Any,
    *,
    redispatch_side_effect: Any = None,
) -> tuple[list[dict[str, Any]], AsyncMock, Any, BaseException | None]:
    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as lpe,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        codex_oauth,
        session_affinity,
    )

    request = _responses_request(body)
    seen_bodies: list[dict[str, Any]] = []

    async def _get_body(current_request: Request) -> dict[str, Any]:
        _keys, current_body = current_request.scope["parsed_body"]
        body_copy = dict(current_body)
        if isinstance(current_body.get("input"), list):
            body_copy["input"] = list(current_body["input"])
        seen_bodies.append(body_copy)
        return current_body

    selected_auth = SimpleNamespace(
        headers={
            "Authorization": "Bearer server-token-account1",
            "ChatGPT-Account-Id": "server-account1",
        }
    )
    selection = _direct_codex_selection()
    mock_bind = AsyncMock(return_value=(selected_auth, selection, body))

    with patch.object(lpe, "get_request_body", new=_get_body), patch.object(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        return_value=None,
    ), patch.object(
        lpe, "_is_oa_xai_request_body", return_value=False
    ), patch.object(
        lpe, "_is_grok_native_oauth_request_body", return_value=False
    ), patch.object(
        lpe, "_should_use_direct_codex_oauth_inventory", return_value=True
    ), patch.object(
        codex_oauth,
        "select_and_bind_direct_codex_oauth_inventory",
        new=mock_bind,
    ), patch.object(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        new=base_handler,
    ), patch.object(
        session_affinity,
        "raise_session_owner_redispatch_required",
        side_effect=redispatch_side_effect,
    ) as mock_redispatch:
        try:
            response = await lpe.openai_proxy_route(
                endpoint="v1/responses",
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=object(),  # type: ignore[arg-type]
            )
        except BaseException as exc:
            return seen_bodies, mock_redispatch, None, exc

    return seen_bodies, mock_redispatch, response, None


@pytest.mark.asyncio
async def test_early_response_failed_skips_success_callbacks_and_normal_turn():
    chunks = _failed_lifecycle_stream()
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj._update_completion_start_time = MagicMock()
    failure_called = asyncio.Event()

    async def _capture_failure(**kwargs):
        failure_called.set()

    logging_obj.async_success_handler = AsyncMock()
    logging_obj.async_failure_handler = AsyncMock(side_effect=_capture_failure)
    logging_obj._should_run_sync_callbacks_for_async_calls.return_value = False
    success_handler_kwargs = _route_kwargs()
    response = _FakeUpstreamStream(chunks)

    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup_turn"
    ) as record_turn, patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ) as emit_status, patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ) as record_rollup:
        emitted = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "gpt-5.4"},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.OPENAI,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(spec=PassThroughEndpointLogging),
            url_route="https://chatgpt.com/backend-api/codex/responses",
            custom_llm_provider="openai",
            success_handler_kwargs=success_handler_kwargs,
        ):
            emitted.append(chunk)
        await asyncio.wait_for(failure_called.wait(), timeout=1)

    logging_obj.async_success_handler.assert_not_awaited()
    logging_obj.async_failure_handler.assert_awaited()
    record_turn.assert_not_called()
    emit_status.assert_called()
    assert emit_status.call_args.kwargs["status"] == "Failed"
    record_rollup.assert_called()
    assert record_rollup.call_args.kwargs["status"] == "Failed"
    assert record_rollup.call_args.kwargs["turns"] == 0
    rendered = b"".join(emitted).decode("utf-8")
    assert "response.failed" in rendered
    metadata = success_handler_kwargs["litellm_params"]["metadata"]
    assert metadata["aawm_route_rollup_turn_suppressed"] is True
    assert metadata["aawm_responses_stream_failed"] is True
    assert metadata["aawm_responses_stream_failure_class"] == "server_overloaded"


@pytest.mark.asyncio
async def test_peek_holds_lifecycle_until_failed_without_downstream_commit():
    response = _FakeUpstreamStream(_failed_lifecycle_stream())
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response
    )
    assert failure is not None
    assert failure.error_class == "server_overloaded"
    assert failure.retryable is True
    assert failure.classification == "transient_capacity"
    assert isinstance(peeked, object)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "error_code",
        "error_message",
        "expected_error_class",
        "expected_status_code",
        "fragmented",
    ),
    [
        (
            "token_invalidated",
            "The access token has been invalidated.",
            "token_invalidated",
            401,
            False,
        ),
        (
            "token_invalidated",
            "The access token has been invalidated.",
            "token_invalidated",
            401,
            True,
        ),
        (
            "invalid_request_error",
            (
                "Item with id 'rs_abc123' not found. "
                "Items are not persisted when store is set to false. "
                "Try again with store set to true."
            ),
            "openai_responses_unpersisted_item_not_found",
            400,
            False,
        ),
        (
            "invalid_request_error",
            (
                "Item with id 'rs_abc123' not found. "
                "Items are not persisted when store is set to false. "
                "Try again with store set to true."
            ),
            "openai_responses_unpersisted_item_not_found",
            400,
            True,
        ),
    ],
    ids=[
        "token-invalidated",
        "token-invalidated-fragmented",
        "unpersisted-rs-item",
        "unpersisted-rs-item-fragmented",
    ],
)
async def test_peek_classifies_native_codex_recovery_errors_before_commit(
    error_code: str,
    error_message: str,
    expected_error_class: str,
    expected_status_code: int,
    fragmented: bool,
) -> None:
    error_chunk = _sse(
        "error",
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": error_code,
                "message": error_message,
            },
        },
    )
    if fragmented:
        split_at = error_chunk.index(b'"message"') + len(b'"message"')
        error_chunks = [error_chunk[:split_at], error_chunk[split_at:]]
        partial_decision, _, _, _ = (
            PassThroughStreamingHandler._inspect_responses_pre_commit_chunks(
                [error_chunks[0]]
            )
        )
        assert partial_decision != "failed"
    else:
        error_chunks = [error_chunk]

    chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_recovery",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        *error_chunks,
    ]

    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        _FakeUpstreamStream(chunks)
    )

    assert failure is not None
    assert failure.error_class == expected_error_class
    assert failure.status_code == expected_status_code
    assert failure.provider_returned is True
    http_exc = failure.as_http_exception()
    assert http_exc.status_code == expected_status_code
    assert getattr(http_exc, "_aawm_provider_returned", False) is True
    assert getattr(http_exc, "error_payload", None) == failure.error_payload
    assert [chunk async for chunk in peeked.aiter_bytes()] == chunks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "error_code",
        "error_message",
        "expected_error_class",
        "raw_error_marker",
        "fragmented",
    ),
    [
        (
            "token_invalidated",
            "The access token has been invalidated.",
            "token_invalidated",
            "The access token has been invalidated.",
            False,
        ),
        (
            "token_invalidated",
            "The access token has been invalidated.",
            "token_invalidated",
            "The access token has been invalidated.",
            True,
        ),
        (
            "invalid_request_error",
            (
                "Item with id 'rs_abc123' not found. "
                "Items are not persisted when store is set to false. "
                "Try again with store set to true."
            ),
            "openai_responses_unpersisted_item_not_found",
            "Items are not persisted when store is set to false.",
            False,
        ),
        (
            "invalid_request_error",
            (
                "Item with id 'rs_abc123' not found. "
                "Items are not persisted when store is set to false. "
                "Try again with store set to true."
            ),
            "openai_responses_unpersisted_item_not_found",
            "Items are not persisted when store is set to false.",
            True,
        ),
    ],
    ids=[
        "token-invalidated",
        "token-invalidated-fragmented",
        "unpersisted-rs-item",
        "unpersisted-rs-item-fragmented",
    ],
)
async def test_chunk_processor_terminalizes_native_recovery_once_after_commit(
    error_code: str,
    error_message: str,
    expected_error_class: str,
    raw_error_marker: str,
    fragmented: bool,
) -> None:
    error_chunk = _sse(
        "error",
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": error_code,
                "message": error_message,
            },
        },
    )
    if fragmented:
        marker_end = error_chunk.index(raw_error_marker.encode()) + len(
            raw_error_marker
        )
        second_split = marker_end + max(1, (len(error_chunk) - marker_end) // 2)
        error_chunks = [
            error_chunk[:marker_end],
            error_chunk[marker_end:second_split],
            error_chunk[second_split:],
        ]
    else:
        error_chunks = [error_chunk]

    response_chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_recovery",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "delta": "hello",
            },
        ),
    ]
    response_chunks.extend(error_chunks)
    response = _FakeUpstreamStream(response_chunks)
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    success_handler_kwargs = _route_kwargs()
    success_handler_kwargs["litellm_params"]["metadata"].update(
        {
            "codex_auto_agent_selected_provider": "openai",
            "codex_auto_agent_selected_model": "gpt-5.4",
            "codex_auto_agent_selected_account_label": "account1",
            "codex_auto_agent_selected_account_hash": "hash-account-1",
            "codex_auto_agent_selected_account_lane": (
                "codex-oauth:account1:hash-account-1"
            ),
            "model_alias_label": "codex-auto-review",
            "canonical_session_identity": "session-1",
        }
    )
    finalize = AsyncMock()

    with patch.object(
        PassThroughStreamingHandler,
        "_route_streaming_logging_to_handler",
        new=finalize,
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ):
        emitted = [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body={
                    "model": "gpt-5.4",
                    "previous_response_id": "resp-previous",
                    "stream": True,
                },
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.OPENAI,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(
                    spec=PassThroughEndpointLogging
                ),
                url_route="https://chatgpt.com/backend-api/codex/responses",
                custom_llm_provider="openai",
                success_handler_kwargs=success_handler_kwargs,
            )
        ]
        await asyncio.sleep(0)

    rendered = b"".join(emitted).decode("utf-8")
    assert rendered.count("event: response.failed") == 1
    assert rendered.count("data: [DONE]") == 1
    assert rendered.count('"delta":"hello"') == 1
    assert raw_error_marker not in rendered
    assert error_message not in rendered
    metadata = success_handler_kwargs["litellm_params"]["metadata"]
    assert metadata["error_class"] == expected_error_class
    assert metadata["stream_hidden_retry_safe"] is False
    assert response.aiter_calls == 1
    finalize.assert_awaited_once()


@pytest.mark.asyncio
async def test_peek_replays_substantive_prefix_then_remainder():
    chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_ok",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "delta": "hello",
            },
        ),
        _sse(
            "response.completed",
            {
                "type": "response.completed",
                "response": {"id": "resp_ok", "status": "completed", "output": []},
            },
        ),
    ]
    response = _FakeUpstreamStream(chunks)
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response
    )
    assert failure is None
    replayed = [chunk async for chunk in peeked.aiter_bytes()]
    assert replayed == chunks


@pytest.mark.asyncio
async def test_peek_replays_accepted_prefix_before_oversized_coalesced_suffix():
    accepted = _sse(
        "response.output_text.delta",
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "delta": "accepted-prefix",
        },
    )
    rejected = _sse(
        "response.output_text.delta",
        {
            "type": "response.output_text.delta",
            "item_id": "msg_2",
            "delta": "rejected-suffix-" + ("x" * 2048),
        },
    )
    pipeline = ResponsesEventPipeline(
        max_event_bytes=len(accepted),
        max_stream_bytes=len(accepted) + len(rejected),
        max_stream_events=10,
        retain_events=True,
    )
    response = _FakeUpstreamStream([accepted + rejected])

    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        event_pipeline=pipeline,
    )

    assert failure is None
    emitted: list[bytes] = []
    with pytest.raises(ResponsesBoundFailure):
        async for chunk in peeked.aiter_bytes():
            emitted.append(bytes(chunk))

    rendered = b"".join(emitted)
    assert rendered.count(b'"delta":"accepted-prefix"') == 1
    assert b"rejected-suffix-" not in rendered
    assert rendered == accepted


@pytest.mark.asyncio
async def test_peek_does_not_replay_rejected_bytes_after_prior_transport_chunk():
    accepted_prior_chunk = b"".join(
        _sse(
            "response.in_progress",
            {
                "type": "response.in_progress",
                "response": {
                    "id": "resp_typed_hold",
                    "object": "response",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        )
        for _ in range(3)
    )
    accepted_current_chunk = _sse(
        "response.in_progress",
        {
            "type": "response.in_progress",
            "response": {
                "id": "resp_typed_hold",
                "object": "response",
                "status": "in_progress",
                "model": "gpt-5.4",
                "output": [],
            },
        },
    )
    rejected = _sse(
        "response.completed",
        {
            "type": "response.completed",
            "response": {
                "id": "resp_typed_hold",
                "status": "completed",
                "output": [
                    {"type": "opaque", "value": "rejected-suffix-" + ("x" * 4096)}
                ],
            },
        },
    )
    pipeline = ResponsesEventPipeline(
        max_event_bytes=6000,
        max_stream_bytes=20000,
        max_stream_events=10,
        max_held_bytes=5000,
        retain_events=True,
    )
    response = _FakeUpstreamStream(
        [accepted_prior_chunk, accepted_current_chunk + rejected]
    )

    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        event_pipeline=pipeline,
    )

    assert failure is None
    emitted: list[bytes] = []
    with pytest.raises(ResponsesBoundFailure):
        async for chunk in peeked.aiter_bytes():
            emitted.append(bytes(chunk))

    rendered = b"".join(emitted)
    assert rendered == accepted_prior_chunk + accepted_current_chunk
    assert b"rejected-suffix-" not in rendered


@pytest.mark.asyncio
async def test_peek_preserves_storage_bound_failure_after_accepted_prefix_without_live_read():
    """A rejected coalesced suffix keeps its typed terminal after replay."""
    accepted = _sse(
        "response.output_text.delta",
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "delta": "accepted-prefix",
        },
    )
    rejected = b"x"
    pipeline = ResponsesEventPipeline(
        max_event_bytes=len(accepted),
        max_stream_bytes=len(accepted),
        max_stream_events=10,
        retain_events=True,
    )
    response = _FakeUpstreamStream([accepted + rejected, b"later-live-read"])

    peeked, failure = (
        await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
            response,
            event_pipeline=pipeline,
        )
    )

    assert failure is None
    emitted: list[Any] = []
    with pytest.raises(ResponsesBoundFailure):
        async for chunk in peeked.aiter_bytes():
            emitted.append(chunk)

    assert response.yielded_chunks == 1
    assert b"".join(bytes(chunk) for chunk in emitted) == accepted
    replayed = responses_events_from_chunk(emitted[0])
    assert replayed is not None
    assert replayed[0].event_type == "response.output_text.delta"


@pytest.mark.asyncio
async def test_peek_replays_complete_cr_eof_without_partial_substitution():
    """A CR-only event completed at EOF uses the normal replay association."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        ProviderCallReplayBlocked,
        ensure_openai_wire_replay_allowed,
    )

    request = Request(
        {"type": "http", "method": "POST", "path": "/v1/responses", "headers": []}
    )
    ensure_openai_wire_replay_allowed(request)
    accepted = _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_cr",
                "status": "in_progress",
                "model": "gpt-5.4",
                "output": [],
            },
        },
    )
    completed = (
        b"event: response.completed\r\n"
        b'data: {"type":"response.completed","response":{"id":"resp_cr"}}\r\r'
    )
    pipeline = ResponsesEventPipeline(retain_events=True)
    response = _FakeUpstreamStream([accepted + completed])

    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        event_pipeline=pipeline,
        request=request,
        provider_bound_body={"model": "gpt-5.4", "tools": []},
    )

    assert failure is None
    with pytest.raises(ProviderCallReplayBlocked):
        ensure_openai_wire_replay_allowed(request)
    replayed = [chunk async for chunk in peeked.aiter_bytes()]
    assert b"".join(replayed) == accepted + completed

    associated = [
        event
        for chunk in replayed
        for event in (responses_events_from_chunk(chunk) or [])
    ]
    event = next(event for event in associated if event.event_type == "response.completed")
    assert event.event_type == "response.completed"
    assert event.is_malformed is False
    assert event.separator == b"\r\r"
    assert pipeline.finish() == []


@pytest.mark.asyncio
async def test_peek_delivers_live_complete_cr_eof_with_shared_event():
    """Post-handoff CR-only EOF completion reaches the native live processor."""
    accepted = _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_cr_live",
                "status": "in_progress",
                "model": "gpt-5.4",
                "output": [],
            },
        },
    )
    substantive = _sse(
        "response.output_text.delta",
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "delta": "visible",
        },
    )
    completed = (
        b"event: response.completed\r\n"
        b'data: {"type":"response.completed","response":{"id":"resp_cr_live"}}\r\r'
    )
    pipeline = ResponsesEventPipeline(retain_events=True)
    response = _FakeUpstreamStream([accepted, substantive, completed])

    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        event_pipeline=pipeline,
    )

    assert failure is None
    assert response.yielded_chunks == 2
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    success_handler_kwargs = _route_kwargs()
    finalized = AsyncMock()
    with patch.object(
        PassThroughStreamingHandler,
        "_route_streaming_logging_to_handler",
        new=finalized,
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ):
        emitted = [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=peeked,
                request_body={"model": "gpt-5.4", "stream": True},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.OPENAI,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(
                    spec=PassThroughEndpointLogging
                ),
                url_route="https://chatgpt.com/backend-api/codex/responses",
                custom_llm_provider="openai",
                success_handler_kwargs=success_handler_kwargs,
                responses_event_pipeline=pipeline,
            )
        ]

    associated = [
        event
        for chunk in emitted
        for event in (responses_events_from_chunk(chunk) or [])
    ]
    event = next(
        event for event in associated if event.event_type == "response.completed"
    )
    assert event.event_type == "response.completed"
    assert event.is_malformed is False
    assert event.separator == b"\r\r"
    assert event.payload["type"] == "response.completed"
    assert event.payload["response"]["id"] == "resp_cr_live"
    rendered = b"".join(bytes(chunk) for chunk in emitted)
    assert accepted in rendered
    assert substantive in rendered
    assert b"event: response.completed" in rendered
    assert b'"delta":"visible"' in rendered
    assert b'"type":"response.completed"' in rendered
    assert b'"type":"response.incomplete"' not in rendered
    assert pipeline.finish() == []
    assert response.yielded_chunks == 3
    assert response.close_calls == 1
    finalized.assert_called_once()


@pytest.mark.asyncio
async def test_chunk_processor_delivers_unpeeked_cr_terminal_at_eof():
    accepted = _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_cr_unpeeked",
                "status": "in_progress",
                "model": "gpt-5.4",
                "output": [],
            },
        },
    )
    substantive = _sse(
        "response.output_text.delta",
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "delta": "visible",
        },
    )
    completed = (
        b"event: response.completed\r\n"
        b'data: {"type":"response.completed","response":{"id":"resp_cr_unpeeked"}}\r\r'
    )
    pipeline = ResponsesEventPipeline(retain_events=True)
    response = _FakeUpstreamStream([accepted, substantive, completed])
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    finalized = AsyncMock()

    with patch.object(
        PassThroughStreamingHandler,
        "_route_streaming_logging_to_handler",
        new=finalized,
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ):
        emitted = [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body={"model": "gpt-5.4", "stream": True},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.OPENAI,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(
                    spec=PassThroughEndpointLogging
                ),
                url_route="https://chatgpt.com/backend-api/codex/responses",
                custom_llm_provider="openai",
                success_handler_kwargs=_route_kwargs(),
                responses_event_pipeline=pipeline,
            )
        ]

    rendered = b"".join(bytes(chunk) for chunk in emitted)
    terminal_events = [
        event
        for chunk in emitted
        for event in (responses_events_from_chunk(chunk) or [])
        if event.event_type == "response.completed"
    ]
    assert len(terminal_events) == 1
    assert terminal_events[0].separator == b"\r\r"
    assert terminal_events[0].forward_event == completed
    assert terminal_events[0].payload["response"]["id"] == "resp_cr_unpeeked"
    terminal_emissions = [
        emission
        for chunk in emitted
        for emission in (responses_emissions_from_chunk(chunk) or [])
        if emission.source_event.event_type == "response.completed"
    ]
    assert len(terminal_emissions) == 1
    assert terminal_emissions[0].wire_bytes in rendered
    assert rendered == accepted + substantive + terminal_emissions[0].wire_bytes
    assert terminal_emissions[0].source_event is terminal_events[0]
    assert pipeline.finish() == []
    finalized.assert_called_once()


@pytest.mark.asyncio
async def test_chunk_processor_orders_done_after_late_terminal():
    created = _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_done_order",
                "status": "in_progress",
                "model": "gpt-5.4",
                "output": [],
            },
        },
    )
    done = b"data: [DONE]\n\n"
    completed = _sse(
        "response.completed",
        {
            "type": "response.completed",
            "response": {
                "id": "resp_done_order",
                "status": "completed",
                "output": [],
            },
        },
    )
    response = _FakeUpstreamStream([created, done, completed])
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    finalized = AsyncMock()

    with patch.object(
        PassThroughStreamingHandler,
        "_route_streaming_logging_to_handler",
        new=finalized,
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ):
        emitted = [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body={"model": "gpt-5.4", "stream": True},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.OPENAI,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(
                    spec=PassThroughEndpointLogging
                ),
                url_route="https://chatgpt.com/backend-api/codex/responses",
                custom_llm_provider="openai",
                success_handler_kwargs=_route_kwargs(),
            )
        ]

    rendered = b"".join(bytes(chunk) for chunk in emitted)
    terminal_emissions = [
        emission
        for chunk in emitted
        for emission in (responses_emissions_from_chunk(chunk) or [])
        if emission.source_event.event_type == "response.completed"
    ]
    assert len(terminal_emissions) == 1
    assert rendered == created + terminal_emissions[0].wire_bytes + done
    assert rendered.count(b"data: [DONE]") == 1
    assert rendered.index(b"event: response.completed") < rendered.index(done)
    finalized.assert_called_once()


@pytest.mark.asyncio
async def test_openai_responses_summary_overflow_delivers_failure_associations_once(
    monkeypatch,
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv("AAWM_RESPONSES_MAX_OUTPUT_ITEMS", "1")
    created = _response_event(
        "response.created",
        1,
        response_id="resp_summary_overflow",
        status="in_progress",
    )
    accepted_item = _responses_event(
        "response.output_item.added",
        2,
        output_index=0,
        item={
            "id": "msg_summary_0",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        },
    )
    overflowing_item = _responses_event(
        "response.output_item.added",
        3,
        output_index=1,
        item={
            "id": "msg_summary_1",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        },
    )
    downstream_chunks = []
    original_chunk_processor = PassThroughStreamingHandler.chunk_processor

    async def observe_downstream_chunks(*args, **kwargs):
        async for chunk in original_chunk_processor(*args, **kwargs):
            downstream_chunks.append(chunk)
            yield chunk

    monkeypatch.setattr(
        PassThroughStreamingHandler,
        "chunk_processor",
        staticmethod(observe_downstream_chunks),
    )
    result, client, sent_requests, upstream_streams = (
        await _start_openai_responses_stream(
            monkeypatch,
            [_ClosableAsyncByteStream([created, accepted_item, overflowing_item])],
        )
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        rendered = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()

    payloads = _responses_sse_payloads(rendered)
    failed_payloads = [
        payload for payload in payloads if payload.get("type") == "response.failed"
    ]
    assert len(failed_payloads) == 1
    assert (
        failed_payloads[0]["response"]["error"]["code"]
        == "openai_responses_stream_retention_too_large"
    )
    assert rendered.count(b"data: [DONE]\n\n") == 1
    assert rendered.count(b"event: response.failed\n") == 1

    associated_events = [
        event
        for chunk in downstream_chunks
        for event in (responses_events_from_chunk(chunk) or [])
    ]
    terminal_events = [
        event for event in associated_events if event.event_type == "response.failed"
    ]
    assert len(terminal_events) == 1

    associated_emissions = [
        emission
        for chunk in downstream_chunks
        for emission in (responses_emissions_from_chunk(chunk) or [])
    ]
    terminal_emissions = [
        emission
        for emission in associated_emissions
        if emission.source_event.event_type == "response.failed"
    ]
    assert len(terminal_emissions) == 1
    assert terminal_emissions[0].source_event is terminal_events[0]
    assert [payload.get("type") for payload in payloads] == [
        "response.created",
        "response.output_item.added",
        "response.failed",
    ]
    assert payloads[0]["response"]["id"] == "resp_summary_overflow"
    assert payloads[1]["item"]["id"] == "msg_summary_0"


@pytest.mark.asyncio
@pytest.mark.parametrize("line_ending", [b"\n", b"\r"])
async def test_chunk_processor_propagates_first_capacity_error_before_output(
    line_ending: bytes,
):
    upstream_error = _sse(
        "error",
        {
            "type": "error",
            "error": {
                "type": "server_error",
                "code": "server_overloaded",
                "message": "capacity exhausted",
            },
        },
    ).replace(b"\n", line_ending)
    response = _FakeUpstreamStream([upstream_error])
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    success_handler_kwargs = _route_kwargs()
    wire_trace = OpenAIResponsesWireTrace()
    emitted = []

    with pytest.raises(ResponsesStreamPreCommitFailure) as failure:
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body={"model": "gpt-5.4", "stream": True},
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.OPENAI,
            start_time=datetime.now(),
            passthrough_success_handler_obj=MagicMock(
                spec=PassThroughEndpointLogging
            ),
            url_route="https://chatgpt.com/backend-api/codex/responses",
            custom_llm_provider="openai",
            success_handler_kwargs=success_handler_kwargs,
            openai_wire_trace=wire_trace,
        ):
            emitted.append(chunk)

    assert emitted == []
    assert failure.value.error_class == "server_overloaded"
    assert failure.value.classification == "transient_capacity"
    assert failure.value.retryable is True

    body, status_code, headers = _build_native_responses_wrapper_failure_body(
        wire_trace=wire_trace,
        wrapper_setup_failure=failure.value,
    )
    terminal = json.loads(body.split(b"data: ", 1)[1].split(b"\n\n", 1)[0])
    assert status_code == 503
    assert headers.get("Retry-After")
    assert terminal["response"]["error"]["code"] == "server_overloaded"
    assert terminal["response"]["metadata"]["stream_failure_stage"] == (
        "stream_interrupted_before_emit"
    )
    assert wire_trace.metadata["aawm_stream_failure_stage"] == (
        "stream_interrupted_before_emit"
    )


@pytest.mark.asyncio
async def test_chunk_processor_terminalizes_committed_capacity_error_once():
    created = _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_capacity",
                "status": "in_progress",
                "model": "gpt-5.4",
                "output": [],
            },
        },
    )
    substantive = _sse(
        "response.output_text.delta",
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "delta": "visible",
        },
    )
    upstream_error = (
        b"event: error\r\n"
        b'data: {"type":"error","error":{"type":"server_error",'
        b'"code":"server_overloaded","message":"capacity exhausted"}}\r\r'
    )
    response = _FakeUpstreamStream([created, substantive, upstream_error])
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    success_handler_kwargs = _route_kwargs()
    finalized = AsyncMock()

    with patch.object(
        PassThroughStreamingHandler,
        "_route_streaming_logging_to_handler",
        new=finalized,
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ):
        emitted = [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body={"model": "gpt-5.4", "stream": True},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.OPENAI,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(
                    spec=PassThroughEndpointLogging
                ),
                url_route="https://chatgpt.com/backend-api/codex/responses",
                custom_llm_provider="openai",
                success_handler_kwargs=success_handler_kwargs,
            )
        ]

    rendered = b"".join(bytes(chunk) for chunk in emitted)
    assert rendered.count(b"event: response.failed") == 1
    assert rendered.count(b"event: error") == 0
    assert rendered.count(b"event: response.incomplete") == 0
    assert rendered.count(b"data: [DONE]") == 1
    assert rendered.index(b"event: response.failed") < rendered.index(
        b"data: [DONE]"
    )
    assert b'"code":"server_overloaded"' in rendered
    assert b'"delta":"visible"' in rendered
    assert success_handler_kwargs["litellm_params"]["metadata"]["error_class"] == ("server_overloaded")
    finalized.assert_called_once()


@pytest.mark.asyncio
async def test_chunk_processor_sanitizes_and_deduplicates_started_codex_quota_terminal():
    reset_at = int(time.time()) + 1800
    response = _FakeUpstreamStream(
        [
            _sse(
                "response.created",
                {
                    "type": "response.created",
                    "response": {
                        "id": "resp_quota",
                        "status": "in_progress",
                        "model": "gpt-5.4",
                        "output": [],
                    },
                },
            ),
            _sse(
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "item_id": "msg_quota",
                    "delta": "already visible",
                },
            ),
            _sse(
                "response.failed",
                {
                    "type": "response.failed",
                    "response": {
                        "id": "resp_quota",
                        "status": "failed",
                        "error": {
                            "type": "rate_limit_error",
                            "code": "usage_limit_reached",
                            "message": "sensitive upstream account response",
                            "resets_at": reset_at,
                        },
                    },
                },
            )
            + _sse(
                "error",
                {
                    "type": "error",
                    "error": {
                        "type": "server_error",
                        "code": "server_overloaded",
                        "message": "sensitive trailing provider details",
                    },
                },
            ),
        ]
    )
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    success_handler_kwargs = _route_kwargs()
    finalize = AsyncMock()

    with patch.object(
        PassThroughStreamingHandler,
        "_route_streaming_logging_to_handler",
        new=finalize,
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ):
        emitted = [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body={"model": "gpt-5.4", "stream": True},
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.OPENAI,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(
                    spec=PassThroughEndpointLogging
                ),
                url_route="https://chatgpt.com/backend-api/codex/responses",
                custom_llm_provider="openai",
                success_handler_kwargs=success_handler_kwargs,
            )
        ]

    rendered = b"".join(bytes(chunk) for chunk in emitted)
    assert rendered.count(b"event: response.failed") == 1
    assert rendered.count(b"data: [DONE]") == 1
    assert b"sensitive upstream account response" not in rendered
    assert b"sensitive trailing provider details" not in rendered
    assert b'"type":"insufficient_quota"' in rendered
    assert b'"code":"insufficient_quota"' in rendered
    assert f'"resets_at":{reset_at}'.encode() in rendered
    assert b"quota window resets at" in rendered
    assert b"already visible" in rendered
    assert b'"code":"server_overloaded"' not in rendered
    finalize.assert_called_once()


def test_no_replay_after_substantive_output():
    chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_ok",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "delta": "hello",
            },
        ),
        _sse(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    "id": "resp_ok",
                    "status": "failed",
                    "error": {"code": "server_overloaded", "message": "overloaded"},
                },
            },
        ),
    ]
    decision, error_payload, event_type, _ = (
        PassThroughStreamingHandler._inspect_responses_pre_commit_chunks(chunks)
    )
    assert decision == "substantive"
    assert error_payload is None
    assert event_type == "response.output_text.delta"


def test_plan_retries_same_account_for_transient_capacity():
    first = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert first["action"] == "retry_same_account"
    assert first["retry_same_account"] is True
    assert first["apply_account_exhaustion_cooldown"] is False
    # Progressive schedule: attempt 0 -> 15s
    assert first["wait_seconds"] == 15.0
    assert first["http_status"] == 503
    assert first["retryable"] is True


def test_plan_rotates_account_for_usage_limit():
    plan = plan_responses_pre_commit_retry(
        error_class="usage_limit_reached",
        same_account_transient_attempts=1,
    )
    assert plan["action"] == "rotate_account"
    assert plan["retry_same_account"] is False
    assert plan["apply_account_exhaustion_cooldown"] is True
    assert plan["wait_seconds"] == 0.0


def test_plan_returns_pre_stream_503_after_two_transient_failures():
    """Deadline exhaustion replaces the old fixed-2-attempt-then-503 model."""
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        elapsed_seconds=7195.0,
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=7200.0),
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "deadline_exhausted"
    assert plan["retry_same_account"] is False
    assert plan["apply_account_exhaustion_cooldown"] is False
    assert plan["http_status"] == 503
    assert plan["retryable"] is True
    assert plan["wait_seconds"] == 0.0


def _opencode_go_empty_success_proxy_exception() -> ProxyException:
    """Match production `_raise_codex_auto_agent_empty_success_response`."""
    exc = ProxyException(
        message=(
            "Codex auto-agent OpenCode Go candidate returned an empty successful "
            "Responses payload."
        ),
        type="upstream_error",
        param="model",
        code=502,
    )
    setattr(
        exc,
        "detail",
        {
            "error": {
                "message": exc.message,
                "code": "aawm_codex_auto_agent_empty_success",
                "status": "EMPTY_SUCCESS_RESPONSE",
                "type": "upstream_error",
            }
        },
    )
    return exc


def test_empty_success_502_is_not_pre_commit_transient():
    """Live Ohmypi stream=true `basic` 503s empty OpenCode Go success.

    `_raise_codex_auto_agent_empty_success_response` fail-closes with HTTP 502
    `aawm_codex_auto_agent_empty_success`. Mapping that 502 through
    `_CODEX_AUTO_AGENT_TRANSIENT_UPSTREAM_STATUS_CODES` makes
    `plan_responses_pre_commit_retry` treat emptiness as same-account
    pre-commit capacity and 503 the whole alias after two attempts.
    Empty success must leave the candidate loop instead.
    """
    exc = _opencode_go_empty_success_proxy_exception()

    classified = _classify_codex_auto_agent_retryable_exhaustion(exc)
    assert classified != "upstream_transient_internal"
    assert classified is not None
    assert classified not in _RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES

    plan = plan_responses_pre_commit_retry(
        error_class=classified,
        same_account_transient_attempts=2,
    )
    assert plan["action"] not in {
        "pre_stream_unavailable",
        "retry_same_account",
    }


def test_pre_commit_failure_http_exception_is_503_with_retry_after():
    exc = ResponsesStreamPreCommitFailure(
        error_class="server_overloaded",
        classification="transient_capacity",
        retryable=True,
        pre_commit_retry_exhausted=True,
        message="server_overloaded",
    )
    http_exc = exc.as_http_exception()
    assert isinstance(http_exc, HTTPException)
    assert http_exc.status_code == 503
    assert http_exc.headers["Retry-After"] == "10"
    assert http_exc.detail["error"]["retryable"] is True
    assert http_exc.detail["error"]["type"] == "server_overloaded"


def test_provider_quota_pre_commit_http_exception_is_failover_bound():
    reset_at = int(time.time()) + 900
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_oauth import (
        is_direct_codex_usage_limit_error,
    )

    failure = PassThroughStreamingHandler._build_responses_pre_commit_failure(
        error_payload={
            "error": {
                "type": "rate_limit_error",
                "code": "insufficient_quota",
                "message": "sensitive upstream quota details",
            },
            "quota": {"resets_at": reset_at},
        },
        event_type="error",
        codex_managed_route=True,
    )

    assert failure.error_code == "usage_limit_reached"
    assert failure.error_type == "usage_limit_reached"
    assert failure.message == "The managed Codex account usage limit has been reached."

    http_exc = failure.as_http_exception()

    assert http_exc.status_code == 429
    assert http_exc.detail["error"]["code"] == "usage_limit_reached"
    assert http_exc.detail["terminal_reset"]["resets_at"] == reset_at
    assert 1 <= int(http_exc.headers["Retry-After"]) <= 900
    assert "sensitive upstream quota details" not in str(http_exc.detail)
    assert is_direct_codex_usage_limit_error(http_exc) is True


def test_provider_quota_pre_commit_failure_without_reset_has_no_reset_header():
    failure = ResponsesStreamPreCommitFailure(
        error_class="usage_limit_reached",
        classification="usage_limit_reached",
        retryable=False,
        error_code="usage_limit_reached",
        error_type="usage_limit_reached",
        status_code=429,
        provider_returned=True,
    )

    http_exc = failure.as_http_exception()

    assert http_exc.status_code == 429
    assert http_exc.detail["failover_disposition"] == "usage_limit_reached"
    assert http_exc.headers is None


@pytest.mark.asyncio
async def test_precommit_quota_reset_survives_proxy_exception_wrapper(monkeypatch):
    import sys
    from types import ModuleType

    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    reset_at = int(time.time()) + 900
    failure = PassThroughStreamingHandler._build_responses_pre_commit_failure(
        error_payload={
            "error": {
                "type": "rate_limit_error",
                "code": "insufficient_quota",
                "message": "private provider quota text",
            },
            "quota": {"resets_at": reset_at},
        },
        event_type="error",
        codex_managed_route=True,
    )
    http_exception = failure.as_http_exception()
    body = {"model": "gpt-5.4", "input": "hello"}
    request = _responses_request(body)
    request.is_disconnected = AsyncMock(return_value=False)
    logging_obj = MagicMock()
    logging_obj.pre_call_hook = AsyncMock(return_value=body)
    logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_server_module = ModuleType("litellm.proxy.proxy_server")
    proxy_server_module.proxy_logging_obj = logging_obj
    proxy_server_module.general_settings = {}
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy_server_module)

    async def raise_precommit_failure(**_kwargs):
        raise http_exception

    monkeypatch.setattr(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        raise_precommit_failure,
    )
    monkeypatch.setattr(
        pte,
        "_read_request_body",
        AsyncMock(return_value=body),
    )
    monkeypatch.setattr(pte, "_aawm_session_owner_pre_send_guard", AsyncMock())
    _stub_session_owner_lease(monkeypatch, sa)
    monkeypatch.setattr(
        pte,
        "get_async_httpx_client",
        lambda *_args, **_kwargs: SimpleNamespace(client=MagicMock()),
    )
    monkeypatch.setattr(
        pte.ProxyBaseLLMRequestProcessing,
        "get_custom_headers",
        lambda *_args, **_kwargs: {},
    )

    with pytest.raises(ProxyException) as raised:
        await pass_through_request(
            request=request,
            target="https://chatgpt.com/backend-api/codex/responses",
            custom_headers={},
            user_api_key_dict=MagicMock(),
            custom_body=body,
            custom_llm_provider="openai",
            stream=False,
        )

    assert raised.value.detail["terminal_reset"]["resets_at"] == reset_at
    assert raised.value.detail["error"]["message"] == (
        "The managed Codex account usage limit has been reached."
    )
    assert "private provider quota text" not in str(raised.value.detail)
    assert raised.value.upstream_headers["Retry-After"] in {"899", "900"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("codex_managed_route", "expected_error_class"),
    [
        (False, "provider_terminal_error"),
        (True, "usage_limit_reached"),
    ],
    ids=["generic-openai", "managed-codex"],
)
async def test_precommit_quota_classification_requires_managed_codex_route(
    codex_managed_route, expected_error_class
):
    reset_at = int(time.time()) + 900
    quota_event = _sse(
        "response.failed",
        {
            "type": "response.failed",
            "response": {
                "id": "resp_quota_route",
                "status": "failed",
                "output": [],
                "error": {
                    "type": "rate_limit_error",
                    "code": "insufficient_quota",
                    "message": "private provider quota text",
                    "quota": {"resets_at": reset_at},
                },
            },
        },
    )
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream([quota_event]),
    )

    peeked_response, failure = (
        await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
            response,
            codex_managed_route=codex_managed_route,
        )
    )

    assert failure is not None
    assert failure.error_class == expected_error_class
    if codex_managed_route:
        http_exc = failure.as_http_exception()
        assert http_exc.status_code == 429
        assert http_exc.detail["terminal_reset"]["resets_at"] == reset_at
    else:
        http_exc = failure.as_http_exception()
        assert http_exc.status_code == 502
        assert "failover_disposition" not in http_exc.detail
    if codex_managed_route:
        assert "private provider quota text" not in str(failure.detail)
    assert b"".join(
        [chunk async for chunk in peeked_response.aiter_bytes()]
    ) == quota_event
    await peeked_response.aclose()


@pytest.mark.asyncio
async def test_hidden_retry_retries_same_account_then_returns_503():
    attempts: list[int] = []

    async def operation():
        attempts.append(1)
        raise ResponsesStreamPreCommitFailure(
            error_class="server_overloaded",
            classification="transient_capacity",
            retryable=True,
            message="server_overloaded",
        )

    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    kwargs: dict[str, Any] = {}
    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._passthrough_hidden_retry_sleep",
        new=fake_sleep,
    ):
        with pytest.raises(ResponsesStreamPreCommitFailure) as raised:
            await _execute_passthrough_pre_first_byte_with_hidden_retries(
                kwargs=kwargs,
                operation_name="stream_pre_first_byte",
                operation=operation,
                caller_managed_hidden_retry=False,
            )

    assert len(attempts) == 2
    assert sleep_calls == [10.0]
    assert raised.value.pre_commit_retry_exhausted is True
    http_exc = raised.value.as_http_exception()
    assert http_exc.status_code == 503
    assert http_exc.headers["Retry-After"] == "10"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_code", [None, "error"])
async def test_response_protection_sse_uses_only_ordinary_retries(
    provider_code: Optional[str],
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_or_create_openai_provider_call_ledger,
    )

    request = MagicMock(spec=Request)
    request.state = SimpleNamespace()
    request.is_disconnected = AsyncMock(return_value=False)
    target = "https://chatgpt.com/backend-api/codex/responses"
    ledger = get_or_create_openai_provider_call_ledger(
        request, custom_llm_provider="openai", target=target
    )
    assert ledger is not None
    # The native provider returns HTTP 200 with this error event and a null code.
    chunk = _sse(
        "error",
        {
            "type": "error",
            "error": {
                "message": "response protection is unavailable",
                "type": "internal_error",
                "param": None,
                "code": provider_code,
            },
        },
    )
    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.within_deadline.return_value = True
    coordinator.sleep_with_wakeup = AsyncMock()
    sends = 0

    async def operation():
        nonlocal sends
        sends += 1
        assert sends <= 2, "protection failure received extended capacity retries"
        ledger.reserve(
            target=target,
            candidate_context={"provider": "openai", "model": "gpt-6-luna"},
            prior_response_closed=True,
        )
        response, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
            _FakeUpstreamStream([chunk]),
            openai_alpha_capacity_retry_enabled=True,
        )
        await response.aclose()
        assert failure is not None
        raise failure

    sleep = AsyncMock()
    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._passthrough_hidden_retry_sleep",
        sleep,
    ):
        with pytest.raises(ResponsesStreamPreCommitFailure) as raised:
            await _execute_passthrough_pre_first_byte_with_hidden_retries(
                kwargs={},
                operation_name="stream_pre_first_byte",
                operation=operation,
                caller_managed_hidden_retry=False,
                openai_capacity_coordinator=coordinator,
                request=request,
            )

    assert sends == 2
    sleep.assert_awaited_once_with(10.0)
    coordinator.sleep_with_wakeup.assert_not_awaited()
    coordinator.record_retry.assert_not_called()
    assert raised.value.error_class == "openai_response_protection_unavailable"
    normalized = raised.value.as_http_exception()
    assert normalized.status_code == 503
    assert normalized.detail["error"]["message"] == "response protection is unavailable"
    assert normalized.detail["error"]["type"] == "internal_error"
    assert getattr(normalized, "_aawm_provider_returned") is True


@pytest.mark.asyncio
async def test_hidden_retry_does_not_retry_usage_limit():
    async def operation():
        raise ResponsesStreamPreCommitFailure(
            error_class="usage_limit_reached",
            classification="usage_limit_reached",
            retryable=False,
            message="usage_limit_reached",
        )

    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._passthrough_hidden_retry_sleep",
        new=AsyncMock(),
    ) as mock_sleep:
        with pytest.raises(ResponsesStreamPreCommitFailure):
            await _execute_passthrough_pre_first_byte_with_hidden_retries(
                kwargs={},
                operation_name="stream_pre_first_byte",
                operation=operation,
                caller_managed_hidden_retry=False,
            )

    mock_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_completed_stream_still_dispatches_success():
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_success_handler = AsyncMock()
    logging_obj._should_run_sync_callbacks_for_async_calls.return_value = False
    success_handler_kwargs = _route_kwargs()
    completed_event = {
        "type": "response.completed",
        "response": {"status": "completed", "output": []},
    }
    precomputed_lines = [
        'data: {"type":"response.output_text.delta","delta":"ok"}',
        f"data: {json.dumps(completed_event)}",
    ]

    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.OpenAIPassthroughLoggingHandler._handle_logging_openai_collected_chunks",
        return_value={"result": {"response": "ok"}, "kwargs": {}},
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup_turn"
    ) as record_turn:
        await PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(spec=PassThroughEndpointLogging),
            response=httpx.Response(
                200,
                request=httpx.Request(
                    "POST",
                    "https://chatgpt.com/backend-api/codex/responses",
                ),
            ),
            url_route="https://chatgpt.com/backend-api/codex/responses",
            request_body={"model": "gpt-5.4"},
            endpoint_type=EndpointType.OPENAI,
            start_time=datetime.now() - timedelta(milliseconds=10),
            raw_bytes=[],
            precomputed_lines=precomputed_lines,
            end_time=datetime.now(),
            custom_llm_provider="openai",
            success_handler_kwargs=success_handler_kwargs,
        )

    logging_obj.async_success_handler.assert_awaited_once()
    record_turn.assert_called_once()


def test_reconcile_error_and_response_failed_without_duplicate_payload():
    chunks = [
        'event: error',
        'data: {"type":"error","error":{"code":"server_overloaded","message":"overloaded"}}',
        'event: response.failed',
        'data: {"type":"response.failed","response":{"status":"failed","error":{"code":"server_overloaded","message":"overloaded"}}}',
    ]
    payload = PassThroughStreamingHandler._reconcile_responses_stream_error_payload(
        all_chunks=chunks,
        terminal_payload={
            "status": "failed",
            "error": {"code": "server_overloaded", "message": "overloaded"},
        },
    )
    assert payload is not None
    assert payload.get("code") == "server_overloaded"
    error_class, classification, retryable = (
        PassThroughStreamingHandler._classify_responses_pre_commit_error(payload)
    )
    assert error_class == "server_overloaded"
    assert classification == "transient_capacity"
    assert retryable is True


def test_response_failed_capacity_without_output_is_replay_safe():
    """A pre-generation overload may omit the response output snapshot."""
    payload = {
        "type": "response.failed",
        "sequence_number": 1,
        "response": {
            "id": "resp_overloaded",
            "object": "response",
            "status": "failed",
            "error": {
                "type": "service_unavailable_error",
                "code": "server_is_overloaded",
                "message": "Try again.",
            },
        },
    }
    rejection: dict[str, str] = {}
    event = ParsedResponsesEvent(
        sequence_number=1,
        event_type="response.failed",
        payload=payload,
        is_done_marker=False,
        is_malformed=False,
        byte_count=0,
        observed_at=datetime.now(timezone.utc),
    )

    decision = PassThroughStreamingHandler._inspect_responses_events(
        event, rejection
    )

    assert decision[0] == "failed"
    assert decision[3] is None
    assert rejection == {}
    assert PassThroughStreamingHandler._is_no_effect_capacity_failure_payload(
        payload
    )


def test_response_failed_capacity_ignores_provider_additive_fields():
    """Provider metadata must not turn a no-output overload into a terminal."""
    payload = {
        "type": "response.failed",
        "sequence_number": 1,
        "provider_metadata": {"request_id": "req_123", "retry_after": "1"},
        "response": {
            "id": "resp_overloaded_metadata",
            "object": "response",
            "status": "failed",
            "provider_details": {"region": "alpha"},
            "error": {
                "type": "service_unavailable_error",
                "code": "server_is_overloaded",
                "message": "Try again.",
                "request_id": "req_123",
            },
        },
    }
    rejection: dict[str, str] = {}
    event = ParsedResponsesEvent(
        sequence_number=1,
        event_type="response.failed",
        payload=payload,
        is_done_marker=False,
        is_malformed=False,
        byte_count=0,
        observed_at=datetime.now(timezone.utc),
    )

    decision = PassThroughStreamingHandler._inspect_responses_events(
        event, rejection
    )

    assert decision[0] == "failed"
    assert decision[3] is None
    assert rejection == {}


def test_error_capacity_ignores_provider_additive_fields():
    """The generic Responses error event may carry provider diagnostics."""
    payload = {
        "type": "error",
        "sequence_number": 1,
        "request_id": "req_456",
        "error": {
            "type": "service_unavailable_error",
            "code": "server_is_overloaded",
            "message": "Try again.",
            "retry_after": "1",
        },
    }
    rejection: dict[str, str] = {}
    event = ParsedResponsesEvent(
        sequence_number=1,
        event_type="error",
        payload=payload,
        is_done_marker=False,
        is_malformed=False,
        byte_count=0,
        observed_at=datetime.now(timezone.utc),
    )

    decision = PassThroughStreamingHandler._inspect_responses_events(
        event, rejection
    )

    assert decision[0] == "failed"
    assert decision[3] is None
    assert rejection == {}


def test_response_failed_without_output_unknown_error_remains_terminal():
    payload = {
        "type": "response.failed",
        "sequence_number": 1,
        "response": {
            "id": "resp_unknown",
            "object": "response",
            "status": "failed",
            "error": {
                "type": "server_error",
                "code": "unknown_failure",
                "message": "The upstream failed.",
            },
        },
    }
    rejection: dict[str, str] = {}
    event = ParsedResponsesEvent(
        sequence_number=1,
        event_type="response.failed",
        payload=payload,
        is_done_marker=False,
        is_malformed=False,
        byte_count=0,
        observed_at=datetime.now(timezone.utc),
    )

    decision = PassThroughStreamingHandler._inspect_responses_events(
        event, rejection
    )

    assert decision[0] == "failed"
    assert decision[3] == "unknown_semantics"
    assert rejection == {"path": "$", "reason": "unsafe_event_shape"}
    assert not PassThroughStreamingHandler._is_no_effect_capacity_failure_payload(
        payload
    )


def test_inspect_pre_commit_chunks_does_not_raise_on_truncated_utf8_tail():
    """T-4: inspect/peek must treat mid-codepoint SSE tails as incomplete text,
    not dump UnicodeDecodeError from _chunk_lines/finish()."""
    complete = _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": "resp_ok",
                "status": "in_progress",
                "model": "gpt-5.4",
                "output": [],
            },
        },
    )
    chunks = [complete + b"\xe2\x82"]
    decision, error_payload, event_type, _ = (
        PassThroughStreamingHandler._inspect_responses_pre_commit_chunks(chunks)
    )
    assert decision == "lifecycle"
    assert error_payload is None
    assert event_type is None


def test_inspect_pre_commit_chunks_still_classifies_valid_utf8_sse():
    chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_ok",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "delta": "hello",
            },
        ),
    ]
    decision, error_payload, event_type, _ = (
        PassThroughStreamingHandler._inspect_responses_pre_commit_chunks(chunks)
    )
    assert decision == "substantive"
    assert error_payload is None
    assert event_type == "response.output_text.delta"


@pytest.mark.asyncio
async def test_peek_does_not_raise_on_truncated_utf8_at_end_of_stream():
    """T-4: a lone truncated multi-byte sequence as the last peeked chunk must
    not raise UnicodeDecodeError from peek_responses_pre_commit_stream."""
    chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_ok",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        b"\xc3",
    ]
    response = _FakeUpstreamStream(chunks)
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response
    )
    assert failure is None
    replayed = [chunk async for chunk in peeked.aiter_bytes()]
    assert replayed == chunks


# ---------------------------------------------------------------------------
# OPENAI-054: progressive capacity retry schedule and deadline
# ---------------------------------------------------------------------------

from litellm.proxy.pass_through_endpoints.aawm_alias_routing.retry import (
    OpenAIAlphaCapacityRetryBudget,
    openai_alpha_capacity_retry_wait_seconds,
    openai_alpha_capacity_retry_within_deadline,
)


def test_progressive_schedule_returns_15_30_60_120_240_then_repeats():
    assert openai_alpha_capacity_retry_wait_seconds(0) == 15.0
    assert openai_alpha_capacity_retry_wait_seconds(1) == 30.0
    assert openai_alpha_capacity_retry_wait_seconds(2) == 60.0
    assert openai_alpha_capacity_retry_wait_seconds(3) == 120.0
    assert openai_alpha_capacity_retry_wait_seconds(4) == 240.0
    assert openai_alpha_capacity_retry_wait_seconds(5) == 240.0
    assert openai_alpha_capacity_retry_wait_seconds(6) == 240.0
    assert openai_alpha_capacity_retry_wait_seconds(10) == 240.0
    assert openai_alpha_capacity_retry_wait_seconds(100) == 240.0


def test_negative_attempt_number_clamped_to_zero():
    assert openai_alpha_capacity_retry_wait_seconds(-1) == 15.0
    assert openai_alpha_capacity_retry_wait_seconds(-100) == 15.0


def test_deadline_allows_retry_when_within_budget():
    assert openai_alpha_capacity_retry_within_deadline(
        elapsed_seconds=0.0,
        next_wait_seconds=15.0,
        deadline_seconds=7200.0,
    ) is True


def test_deadline_rejects_retry_when_exceeded():
    assert openai_alpha_capacity_retry_within_deadline(
        elapsed_seconds=7200.0,
        next_wait_seconds=1.0,
        deadline_seconds=7200.0,
    ) is False


def test_deadline_rejects_when_projected_exceeds():
    assert openai_alpha_capacity_retry_within_deadline(
        elapsed_seconds=7190.0,
        next_wait_seconds=15.0,
        deadline_seconds=7200.0,
    ) is False


def test_deadline_rejects_when_zero():
    assert openai_alpha_capacity_retry_within_deadline(
        elapsed_seconds=0.0,
        next_wait_seconds=1.0,
        deadline_seconds=0.0,
    ) is False


def test_deadline_rejects_when_negative():
    assert openai_alpha_capacity_retry_within_deadline(
        elapsed_seconds=0.0,
        next_wait_seconds=1.0,
        deadline_seconds=-1.0,
    ) is False


def test_plan_progressive_schedule_first_retry_15s():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["retry_same_account"] is True
    assert plan["wait_seconds"] == 15.0
    assert plan["retryable"] is True


def test_plan_progressive_schedule_second_retry_30s():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=1,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 30.0


def test_plan_progressive_schedule_third_retry_60s():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=2,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 60.0


def test_plan_progressive_schedule_fourth_retry_120s():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=3,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 120.0


def test_plan_progressive_schedule_fifth_retry_240s():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=4,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 240.0


def test_plan_progressive_schedule_sixth_retry_repeats_240s():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=5,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 240.0


def test_plan_deadline_exhausted_when_projected_exceeds():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        elapsed_seconds=7190.0,
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=7200.0),
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "deadline_exhausted"
    assert plan["retry_same_account"] is False
    assert plan["retryable"] is True


def test_plan_no_deadline_when_already_exceeded():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=4,
        elapsed_seconds=7205.0,
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=7200.0),
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "deadline_exhausted"


def test_plan_usage_limit_still_rotates():
    """Non-capacity exhaustion is still excluded from retries."""
    plan = plan_responses_pre_commit_retry(
        error_class="usage_limit_reached",
        same_account_transient_attempts=0,
    )
    assert plan["action"] == "rotate_account"
    assert plan["retry_same_account"] is False
    assert plan["apply_account_exhaustion_cooldown"] is True


def test_plan_terminal_for_non_capacity():
    plan = plan_responses_pre_commit_retry(
        error_class="token_invalidated",
        same_account_transient_attempts=0,
    )
    assert plan["action"] == "terminal"
    assert plan["retryable"] is False


def test_plan_terminal_for_none_error_class():
    plan = plan_responses_pre_commit_retry(
        error_class=None,
        same_account_transient_attempts=0,
    )
    assert plan["action"] == "terminal"
    assert plan["retryable"] is False


def test_plan_capacity_exhausted_uses_progressive_schedule():
    plan = plan_responses_pre_commit_retry(
        error_class="capacity_exhausted",
        same_account_transient_attempts=0,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 15.0


def test_plan_provider_rate_limit_retries_instead_of_terminalizing():
    plan = plan_responses_pre_commit_retry(
        error_class="rate_limited",
        same_account_transient_attempts=0,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["retryable"] is True
    assert plan["wait_seconds"] == 15.0


def test_plan_upstream_transient_internal_uses_progressive_schedule():
    plan = plan_responses_pre_commit_retry(
        error_class="upstream_transient_internal",
        same_account_transient_attempts=1,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 30.0


def test_plan_default_deadline_is_7200():
    """Without an explicit budget, the 7200s default deadline is used."""
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        elapsed_seconds=8000.0,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert plan["action"] == "deadline_exhausted"


def test_plan_custom_budget_short_deadline():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        elapsed_seconds=30.0,
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=40.0),
        openai_alpha_capacity_retry_enabled=True,
    )
    # 30 + 15 = 45 > 40, so deadline exhausted
    assert plan["action"] == "deadline_exhausted"


def test_plan_custom_budget_still_retries():
    plan = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        elapsed_seconds=10.0,
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=40.0),
        openai_alpha_capacity_retry_enabled=True,
    )
    # 10 + 15 = 25 <= 40
    assert plan["action"] == "retry_same_account"
    assert plan["wait_seconds"] == 15.0


def test_plan_existing_alpha_extension_caller_still_works():
    """The explicit alpha extension still accepts the request-wide budget."""
    first = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=1,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert first["action"] == "retry_same_account"
    assert first["wait_seconds"] == 30.0

    second = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=2,
        openai_alpha_capacity_retry_enabled=True,
    )
    assert second["action"] == "retry_same_account"
    assert second["wait_seconds"] == 60.0


def test_plan_preserves_legacy_policy_without_alpha_extension():
    first = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=0,
        elapsed_seconds=7195.0,
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=7200.0),
    )
    assert first["action"] == "retry_same_account"
    assert first["wait_seconds"] == 10.0

    exhausted = plan_responses_pre_commit_retry(
        error_class="server_overloaded",
        same_account_transient_attempts=2,
        elapsed_seconds=0.0,
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=7200.0),
    )
    assert exhausted["action"] == "pre_stream_unavailable"
    assert exhausted["wait_seconds"] == 10.0


def test_openai_alpha_capacity_budget_defaults():
    budget = OpenAIAlphaCapacityRetryBudget()
    assert budget.schedule == (15.0, 30.0, 60.0, 120.0, 240.0)
    assert budget.deadline_seconds == 7200.0


def test_openai_alpha_capacity_budget_custom():
    budget = OpenAIAlphaCapacityRetryBudget(
        schedule=(10.0, 20.0),
        deadline_seconds=3600.0,
    )
    assert budget.schedule == (10.0, 20.0)
    assert budget.deadline_seconds == 3600.0


# ---------------------------------------------------------------------------
# OPENAI-054: capacity retry coordinator tests
# ---------------------------------------------------------------------------

import time as _time_module

from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    pre_commit_retry as pre_commit_retry_module,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.pre_commit_retry import (
    _LOCAL_CAPACITY_WAKEUP_EVENTS,
    OpenAIAlphaCapacityRetryCoordinator,
    _build_openai_capacity_success_redis_key,
    _build_openai_capacity_target_identity,
    _hash_target_identity,
    _emit_capacity_retry_log,
    _emit_openai_capacity_terminal_log,
    _resolve_redis_for_capacity_wakeup,
    _signal_openai_capacity_success,
    CapacityRetryLogEntry,
    get_or_create_openai_alpha_capacity_retry_coordinator,
)


class TestOpenAIAlphaCapacityRetrySchedule:
    def test_schedule_exact_steps(self):
        """Progressive: 15, 30, 60, 120, 240, 240, 240..."""
        assert openai_alpha_capacity_retry_wait_seconds(0) == 15.0
        assert openai_alpha_capacity_retry_wait_seconds(1) == 30.0
        assert openai_alpha_capacity_retry_wait_seconds(2) == 60.0
        assert openai_alpha_capacity_retry_wait_seconds(3) == 120.0
        assert openai_alpha_capacity_retry_wait_seconds(4) == 240.0
        assert openai_alpha_capacity_retry_wait_seconds(5) == 240.0
        assert openai_alpha_capacity_retry_wait_seconds(6) == 240.0
        assert openai_alpha_capacity_retry_wait_seconds(100) == 240.0

    def test_deadline_within(self):
        assert openai_alpha_capacity_retry_within_deadline(
            elapsed_seconds=0.0, next_wait_seconds=15.0, deadline_seconds=7200.0
        ) is True

    def test_deadline_exceeded(self):
        assert openai_alpha_capacity_retry_within_deadline(
            elapsed_seconds=7190.0, next_wait_seconds=15.0, deadline_seconds=7200.0
        ) is False

    def test_deadline_at_boundary(self):
        assert openai_alpha_capacity_retry_within_deadline(
            elapsed_seconds=7185.0, next_wait_seconds=15.0, deadline_seconds=7200.0
        ) is True

    def test_deadline_zero_disabled(self):
        assert openai_alpha_capacity_retry_within_deadline(
            elapsed_seconds=0.0, next_wait_seconds=1.0, deadline_seconds=0.0
        ) is False

    def test_deadline_negative_disabled(self):
        assert openai_alpha_capacity_retry_within_deadline(
            elapsed_seconds=0.0, next_wait_seconds=1.0, deadline_seconds=-1.0
        ) is False


class TestTargetIdentity:
    def test_identity_preserves_selected_model_and_upstream_route(self):
        assert _build_openai_capacity_target_identity(
            provider="openai",
            model="GPT-5.6-Astra",
            upstream_url="https://api.openai.com/v1/responses/",
        ) == "openai:gpt-5.6-astra@api.openai.com/v1/responses"

    def test_different_models_and_upstream_hosts_are_distinct(self):
        api_target = _build_openai_capacity_target_identity(
            model="gpt-5.6-astra",
            upstream_url="https://api.openai.com/v1/responses",
        )
        codex_target = _build_openai_capacity_target_identity(
            model="gpt-5.6-astra",
            upstream_url="https://chatgpt.com/backend-api/codex/responses",
        )
        other_model = _build_openai_capacity_target_identity(
            model="gpt-5.4",
            upstream_url="https://api.openai.com/v1/responses",
        )

        assert api_target != codex_target
        assert api_target != other_model

    def test_same_target_normalizes_model_and_route(self):
        first = _build_openai_capacity_target_identity(
            model=" OpenAI/GPT-5.6-Astra ",
            upstream_url="https://API.OPENAI.COM/v1/responses/",
        )
        second = _build_openai_capacity_target_identity(
            model="gpt-5.6-astra",
            upstream_url="https://api.openai.com/v1/responses",
        )

        assert first == second

    def test_identity_and_redis_key_are_credential_free(self):
        target_identity = _build_openai_capacity_target_identity(
            provider="openai",
            model="gpt-5.6-astra",
            upstream_url="https://api.openai.com/v1/responses",
        )
        redis_key = _build_openai_capacity_success_redis_key(
            target_identity, namespace="aawm-routing-alpha-v1"
        )

        assert redis_key == (
            "aawm:openai_capacity_success:"
            "aawm-routing-alpha-v1:openai:gpt-5.6-astra@"
            "api.openai.com/v1/responses"
        )
        assert "account" not in redis_key
        assert "secret" not in redis_key

    def test_hash_is_stable(self):
        h1 = _hash_target_identity("openai:gpt")
        h2 = _hash_target_identity("openai:gpt")
        assert h1 == h2
        assert len(h1) == 12


class TestCoordinatorBasic:
    def test_elapsed_increases(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        t0 = coordinator.elapsed_seconds
        _time_module.sleep(0.01)
        t1 = coordinator.elapsed_seconds
        assert t1 > t0

    def test_retry_count_starts_zero(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        assert coordinator.retry_count == 0

    def test_next_wait_seconds_matches_schedule(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        assert coordinator.next_wait_seconds() == 15.0

    def test_within_deadline_fresh(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        assert coordinator.within_deadline() is True

    def test_budget_property(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
            budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=3600.0),
        )
        assert coordinator.budget.deadline_seconds == 3600.0
        assert coordinator.deadline_seconds == 3600.0

    def test_default_budget(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        assert coordinator.deadline_seconds == 7200.0


class TestCoordinatorRequestCarrier:
    @staticmethod
    def _request() -> Request:
        return Request(
            scope={
                "type": "http",
                "method": "POST",
                "path": "/openai_passthrough/responses",
                "headers": [],
            }
        )

    def test_same_request_reuses_one_coordinator_and_preserves_ledger(
        self, monkeypatch
    ):
        clock = [100.0]
        monkeypatch.setattr(
            pre_commit_retry_module.time,
            "monotonic",
            lambda: clock[0],
        )
        request = self._request()

        coordinator = get_or_create_openai_alpha_capacity_retry_coordinator(
            request,
            target_identity="openai:first",
            namespace="alpha-v1",
            budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=7200.0),
        )
        coordinator.record_retry("timer")
        clock[0] = 137.5

        rebound = get_or_create_openai_alpha_capacity_retry_coordinator(
            request,
            target_identity="openai:second",
            namespace="alpha-v2",
            budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=1.0),
        )

        assert rebound is coordinator
        assert request.state.aawm_openai_capacity_retry is coordinator
        assert coordinator.target_identity == "openai:second"
        assert coordinator.namespace == "alpha-v2"
        assert coordinator._start_monotonic == 100.0
        assert coordinator.elapsed_seconds == pytest.approx(37.5)
        assert coordinator.deadline_seconds == 7200.0
        assert coordinator.retry_count == 1
        assert coordinator.next_wait_seconds() == 30.0

    def test_different_requests_get_independent_coordinators(self):
        first_request = self._request()
        second_request = self._request()

        first = get_or_create_openai_alpha_capacity_retry_coordinator(
            first_request,
            target_identity="openai:gpt",
        )
        repeated = get_or_create_openai_alpha_capacity_retry_coordinator(
            first_request,
            target_identity="openai:gpt",
        )
        second = get_or_create_openai_alpha_capacity_retry_coordinator(
            second_request,
            target_identity="openai:gpt",
        )

        first.record_retry("timer")

        assert repeated is first
        assert second is not first
        assert first_request.state.aawm_openai_capacity_retry is first
        assert second_request.state.aawm_openai_capacity_retry is second
        assert first.retry_count == 1
        assert second.retry_count == 0


class TestCoordinatorSleepWakeup:
    @pytest.mark.asyncio
    async def test_sleep_zero_returns_timer(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        reason = await coordinator.sleep_with_wakeup(0.0)
        assert reason == "timer"

    @pytest.mark.asyncio
    async def test_sleep_timer(self):
        with patch(
            "litellm.proxy.pass_through_endpoints.aawm_alias_routing.pre_commit_retry."
            "_resolve_redis_for_capacity_wakeup",
            return_value=None,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity="openai:gpt",
            )
            reason = await coordinator.sleep_with_wakeup(0.05)
        assert reason == "timer"

    @pytest.mark.asyncio
    async def test_sleep_peer_success_via_event(self):
        target_identity = "openai:local-event"
        namespace = "aawm-routing-test-v2"

        with patch(
            "litellm.proxy.pass_through_endpoints.aawm_alias_routing.pre_commit_retry."
            "_resolve_redis_for_capacity_wakeup",
            return_value=None,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
            )
            for _ in range(2):
                sleep_task = asyncio.create_task(
                    coordinator.sleep_with_wakeup(1.0)
                )
                try:
                    for _ in range(3):
                        await asyncio.sleep(0)
                        if _LOCAL_CAPACITY_WAKEUP_EVENTS.get(
                            (namespace, target_identity)
                        ):
                            break
                    assert _LOCAL_CAPACITY_WAKEUP_EVENTS.get(
                        (namespace, target_identity)
                    )
                    await _signal_openai_capacity_success(target_identity, namespace)
                    reason = await asyncio.wait_for(sleep_task, timeout=0.2)
                    assert reason == "peer_success"
                    assert (namespace, target_identity) not in (
                        _LOCAL_CAPACITY_WAKEUP_EVENTS
                    )
                finally:
                    sleep_task.cancel()
                    await asyncio.gather(sleep_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_wakeup_event_returns_event(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
            namespace="aawm-routing-test-v2",
        )
        ev = coordinator.wakeup_event()
        assert not ev.is_set()
        ev.set()
        assert ev.is_set()
        coordinator._local_events.discard(ev)
        if not coordinator._local_events:
            _LOCAL_CAPACITY_WAKEUP_EVENTS.pop(coordinator._local_event_key, None)

    def test_redis_resolver_uses_public_manager(self):
        redis_client = SimpleNamespace()
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )

        with patch(
            "litellm.proxy.aawm_alias_routing_redis."
            "aawm_alias_routing_redis_manager",
            manager,
        ):
            assert _resolve_redis_for_capacity_wakeup() is redis_cache

        manager.get_dual_cache.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_signal_success_sets_redis_generation_with_ttl(self):
        target_identity = "openai:redis-signal"
        namespace = "aawm-routing-alpha-v1"
        redis_client = SimpleNamespace(
            set=AsyncMock(return_value=True),
        )
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )
        event = asyncio.Event()
        _LOCAL_CAPACITY_WAKEUP_EVENTS.setdefault(
            (namespace, target_identity), set()
        ).add(event)

        try:
            with patch(
                "litellm.proxy.aawm_alias_routing_redis."
                "aawm_alias_routing_redis_manager",
                manager,
            ):
                await _signal_openai_capacity_success(
                    target_identity, namespace
                )
        finally:
            _LOCAL_CAPACITY_WAKEUP_EVENTS.get(
                (namespace, target_identity), set()
            ).discard(event)
            if not _LOCAL_CAPACITY_WAKEUP_EVENTS.get((namespace, target_identity)):
                _LOCAL_CAPACITY_WAKEUP_EVENTS.pop(
                    (namespace, target_identity), None
                )

        redis_key = _build_openai_capacity_success_redis_key(
            target_identity, namespace
        )
        assert event.is_set()
        redis_client.set.assert_awaited_once()
        generation = redis_client.set.await_args.args[1]
        assert isinstance(generation, int)
        assert generation > 0
        redis_client.set.assert_awaited_once_with(redis_key, generation, ex=300)

    @pytest.mark.asyncio
    async def test_sleep_wakes_on_success_after_redis_generation_expires(self):
        target_identity = "openai:redis-recreated"
        namespace = "aawm-routing-alpha-v1"
        module = (
            "litellm.proxy.pass_through_endpoints.aawm_alias_routing.pre_commit_retry"
        )
        now = 0.0
        stored = {}
        baseline_read = asyncio.Event()

        async def set_generation(key, value, *, ex):
            stored[key] = (str(value).encode(), now + ex)
            return True

        async def get_generation(key):
            baseline_read.set()
            if key in stored and stored[key][1] <= now:
                del stored[key]
            return stored[key][0] if key in stored else None

        redis_client = SimpleNamespace(
            set=AsyncMock(side_effect=set_generation),
            get=AsyncMock(side_effect=get_generation),
        )
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        key = _build_openai_capacity_success_redis_key(target_identity, namespace)
        with (
            patch(f"{module}._resolve_redis_for_capacity_wakeup", return_value=redis_cache),
            patch(f"{module}._OPENAI_CAPACITY_SUCCESS_POLL_SECONDS", 0.005),
        ):
            await _signal_openai_capacity_success(target_identity, namespace)
            original_generation = stored[key][0]
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity, namespace=namespace
            )
            sleep_task = asyncio.create_task(coordinator.sleep_with_wakeup(1.0))
            try:
                await asyncio.wait_for(baseline_read.wait(), timeout=0.2)
                now = 301.0
                assert await redis_client.get(key) is None
                assert not sleep_task.done()
                # Model a publisher in another worker: only Redis is shared.
                with patch(f"{module}._LOCAL_CAPACITY_WAKEUP_EVENTS", {}):
                    await _signal_openai_capacity_success(target_identity, namespace)
                assert stored[key][0] != original_generation
                assert await asyncio.wait_for(sleep_task, timeout=0.2) == "peer_success"
            finally:
                sleep_task.cancel()
                await asyncio.gather(sleep_task, return_exceptions=True)
        assert (namespace, target_identity) not in _LOCAL_CAPACITY_WAKEUP_EVENTS

    @pytest.mark.asyncio
    async def test_sleep_with_wakeup_reads_redis_epoch_change(self):
        target_identity = "openai:redis-read"
        namespace = "aawm-routing-alpha-v1"
        redis_client = SimpleNamespace(
            get=AsyncMock(side_effect=[b"7", b"8"]),
        )
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )

        with patch(
            "litellm.proxy.aawm_alias_routing_redis."
            "aawm_alias_routing_redis_manager",
            manager,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
            )
            reason = await coordinator.sleep_with_wakeup(1.0)

        redis_key = _build_openai_capacity_success_redis_key(
            target_identity, namespace
        )
        assert reason == "peer_success"
        assert redis_client.get.await_count == 2
        assert all(
            call.args == (redis_key,)
            for call in redis_client.get.await_args_list
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("wait_seconds", "request_deadline_seconds"),
        [(0.05, 7200.0), (0.2, 0.05)],
    )
    async def test_sleep_with_wakeup_bounds_hanging_redis_and_joins_cancellation(
        self,
        wait_seconds,
        request_deadline_seconds,
    ):
        target_identity = "openai:redis-timeout"
        namespace = "aawm-routing-alpha-v1"
        redis_started = asyncio.Event()
        redis_cancelled = asyncio.Event()
        redis_tasks = []

        async def hanging_get(_key):
            task = asyncio.current_task()
            assert task is not None
            redis_tasks.append(task)
            redis_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                redis_cancelled.set()

        redis_client = SimpleNamespace(get=hanging_get)
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )

        loop = asyncio.get_running_loop()
        started_at = loop.time()
        with patch(
            "litellm.proxy.aawm_alias_routing_redis."
            "aawm_alias_routing_redis_manager",
            manager,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
                budget=OpenAIAlphaCapacityRetryBudget(
                    deadline_seconds=request_deadline_seconds
                ),
            )
            reason = await asyncio.wait_for(
                coordinator.sleep_with_wakeup(wait_seconds),
                timeout=0.5,
            )
        elapsed = loop.time() - started_at

        assert reason == "timer"
        assert redis_started.is_set()
        assert redis_cancelled.is_set()
        assert redis_tasks
        assert redis_tasks[0].done()
        assert redis_tasks[0].cancelled()
        assert elapsed < 0.2
        assert not _LOCAL_CAPACITY_WAKEUP_EVENTS.get(
            (namespace, target_identity)
        )

    @pytest.mark.asyncio
    async def test_local_peer_success_wakes_during_initial_and_subsequent_redis_reads(
        self,
    ):
        target_identity = "openai:redis-local-wakeup"
        namespace = "aawm-routing-alpha-v1"
        redis_started = [asyncio.Event(), asyncio.Event()]
        redis_tasks = []
        get_count = 0

        async def get_epoch(_key):
            nonlocal get_count
            get_count += 1
            task = asyncio.current_task()
            assert task is not None
            redis_tasks.append(task)
            if get_count == 2:
                return b"7"
            redis_started[0 if get_count == 1 else 1].set()
            try:
                await asyncio.Event().wait()
            finally:
                redis_started[0 if get_count == 1 else 1].clear()

        redis_client = SimpleNamespace(
            get=get_epoch,
            incr=AsyncMock(return_value=1),
            expire=AsyncMock(return_value=True),
        )
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )

        async def wait_for_redis_and_signal(
            coordinator: OpenAIAlphaCapacityRetryCoordinator,
            started_event: asyncio.Event,
        ) -> str:
            sleep_task = asyncio.create_task(
                coordinator.sleep_with_wakeup(0.5)
            )
            await asyncio.wait_for(started_event.wait(), timeout=0.2)
            await _signal_openai_capacity_success(target_identity, namespace)
            return await asyncio.wait_for(sleep_task, timeout=0.2)

        with patch(
            "litellm.proxy.aawm_alias_routing_redis."
            "aawm_alias_routing_redis_manager",
            manager,
        ):
            first = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
            )
            first_reason = await wait_for_redis_and_signal(
                first,
                redis_started[0],
            )

            second = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
            )
            second_reason = await wait_for_redis_and_signal(
                second,
                redis_started[1],
            )

        assert first_reason == "peer_success"
        assert second_reason == "peer_success"
        assert get_count == 3
        assert len(redis_tasks) == 3
        assert redis_tasks[0].done() and redis_tasks[0].cancelled()
        assert redis_tasks[1].done() and not redis_tasks[1].cancelled()
        assert redis_tasks[2].done() and redis_tasks[2].cancelled()
        assert not _LOCAL_CAPACITY_WAKEUP_EVENTS.get(
            (namespace, target_identity)
        )

    @pytest.mark.asyncio
    async def test_sleep_with_wakeup_does_not_treat_expired_epoch_as_success(self):
        target_identity = "openai:redis-expiry"
        namespace = "aawm-routing-alpha-v1"
        redis_client = SimpleNamespace(
            get=AsyncMock(side_effect=[b"7", None]),
        )
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )

        with patch(
            "litellm.proxy.aawm_alias_routing_redis."
            "aawm_alias_routing_redis_manager",
            manager,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
            )
            reason = await coordinator.sleep_with_wakeup(0.01)

        assert reason == "timer"
        assert redis_client.get.await_count == 2

    @pytest.mark.asyncio
    async def test_sleep_with_wakeup_does_not_treat_redis_recovery_as_success(self):
        target_identity = "openai:redis-recovery"
        namespace = "aawm-routing-alpha-v1"
        redis_client = SimpleNamespace(
            get=AsyncMock(side_effect=[RuntimeError("redis unavailable"), b"7"]),
        )
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )

        with patch(
            "litellm.proxy.aawm_alias_routing_redis."
            "aawm_alias_routing_redis_manager",
            manager,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
            )
            reason = await coordinator.sleep_with_wakeup(0.01)

        assert reason == "timer"
        assert redis_client.get.await_count == 2

    @pytest.mark.asyncio
    async def test_sleep_with_wakeup_reanchors_unknown_baseline_on_missing_key(
        self,
        monkeypatch,
    ):
        target_identity = "openai:redis-reanchor"
        namespace = "aawm-routing-alpha-v1"
        monkeypatch.setattr(
            pre_commit_retry_module,
            "_OPENAI_CAPACITY_SUCCESS_POLL_SECONDS",
            0.01,
        )
        redis_client = SimpleNamespace(
            get=AsyncMock(
                side_effect=[RuntimeError("redis unavailable"), None, b"8"]
            ),
        )
        redis_cache = SimpleNamespace(
            init_async_client=MagicMock(return_value=redis_client)
        )
        manager = SimpleNamespace(
            get_dual_cache=MagicMock(
                return_value=SimpleNamespace(redis_cache=redis_cache)
            )
        )

        with patch(
            "litellm.proxy.aawm_alias_routing_redis."
            "aawm_alias_routing_redis_manager",
            manager,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity=target_identity,
                namespace=namespace,
            )
            reason = await coordinator.sleep_with_wakeup(0.2)

        assert reason == "peer_success"
        assert redis_client.get.await_count == 3


class TestCoordinatorLogging:
    def test_record_retry_increments_count(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        assert coordinator.retry_count == 0
        coordinator.record_retry("timer")
        assert coordinator.retry_count == 1
        coordinator.record_retry("peer_success")
        assert coordinator.retry_count == 2

    def test_record_terminal_sets_reason(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        assert coordinator.terminal_reason == ""
        coordinator.record_terminal("deadline_exhausted")
        assert coordinator.terminal_reason == "deadline_exhausted"

    def test_emit_capacity_retry_log(self, caplog):
        import logging as _logging
        with caplog.at_level(_logging.INFO, logger="LiteLLMProxy"):
            _emit_capacity_retry_log(
                CapacityRetryLogEntry(
                    target_class="openai:gpt",
                    target_hash="abc123",
                    retry_ordinal=0,
                    wait_seconds=15.0,
                    elapsed_seconds=0.0,
                    deadline_seconds=7200.0,
                    remaining_seconds=7200.0,
                    wakeup_reason="timer",
                    terminal_reason="",
                    commit_state="pre_commit",
                    phase="pre_wait",
                    error_class="server_overloaded",
                    status_code=502,
                )
            )
        assert "openai_alpha_capacity_retry" in caplog.text
        assert "phase=pre_wait" in caplog.text
        assert "target_class=openai:gpt" in caplog.text
        assert "target_hash=abc123" in caplog.text
        assert "error_class=server_overloaded" in caplog.text
        assert "status_code=502" in caplog.text
        assert "ordinal=0" in caplog.text
        assert "selected_delay=15.0" in caplog.text
        assert "wait=15.0" in caplog.text
        assert "wakeup=timer" in caplog.text
        assert "commit=pre_commit" in caplog.text

    @pytest.mark.asyncio
    async def test_sleep_emits_sanitized_pre_wait_before_wait_and_retry(
        self, monkeypatch
    ):
        clock = [100.0]
        emitted = []

        def emit(entry):
            emitted.append(entry)

        async def fake_wait_for(awaitable, timeout):
            emitted.append(("wait", timeout))
            awaitable.close()
            clock[0] += timeout
            raise asyncio.TimeoutError

        monkeypatch.setattr(
            pre_commit_retry_module.time,
            "monotonic",
            lambda: clock[0],
        )
        monkeypatch.setattr(
            pre_commit_retry_module,
            "_emit_capacity_retry_log",
            emit,
        )
        monkeypatch.setattr(
            pre_commit_retry_module.asyncio,
            "wait_for",
            fake_wait_for,
        )

        with patch(
            "litellm.proxy.pass_through_endpoints.aawm_alias_routing.pre_commit_retry."
            "_resolve_redis_for_capacity_wakeup",
            return_value=None,
        ):
            coordinator = OpenAIAlphaCapacityRetryCoordinator(
                target_identity="openai:gpt\nsecret",
            )
            wakeup_reason = await coordinator.sleep_with_wakeup(
                0.05,
                error_class="server_overloaded\nsecret",
                status_code=502,
            )
            coordinator.record_retry(wakeup_reason)

        assert wakeup_reason == "timer"
        assert emitted[0].phase == "pre_wait"
        assert emitted[0].target_class == "openai:gpt_secret"
        assert emitted[0].error_class == "server_overloaded_secret"
        assert emitted[0].status_code == 502
        assert emitted[0].retry_ordinal == 0
        assert emitted[0].wait_seconds == 0.05
        assert emitted[0].wakeup_reason == "pending"
        assert emitted[1][0] == "wait"
        assert emitted[2].phase == "retry"
        assert emitted[2].retry_ordinal == 0
        assert emitted[2].wait_seconds == 0.05
        assert emitted[2].wakeup_reason == "timer"
        assert emitted[2].error_class == "server_overloaded_secret"
        assert emitted[2].status_code == 502

    def test_emit_terminal_log(self, caplog):
        import logging as _logging
        with caplog.at_level(_logging.INFO, logger="LiteLLMProxy"):
            _emit_openai_capacity_terminal_log(
                target_class="openai:gpt",
                target_hash="abc123",
                total_retries=5,
                elapsed_seconds=100.0,
                deadline_seconds=7200.0,
                terminal_reason="deadline_exhausted",
                error_class="server_overloaded",
                status_code=503,
            )
        assert "openai_alpha_capacity_terminal" in caplog.text
        assert "phase=terminal" in caplog.text
        assert "target_class=openai:gpt" in caplog.text
        assert "error_class=server_overloaded" in caplog.text
        assert "status_code=503" in caplog.text
        assert "ordinal=5" in caplog.text
        assert "retries=5" in caplog.text
        assert "remaining=7100.0" in caplog.text
        assert "reason=deadline_exhausted" in caplog.text


class TestPlanIntegrationWithCoordinator:
    def test_plan_with_coordinator_elapsed_respects_budget(self):
        """Integration: plan_responses_pre_commit_retry with coordinator budget."""
        budget = OpenAIAlphaCapacityRetryBudget(deadline_seconds=40.0)
        plan = plan_responses_pre_commit_retry(
            error_class="server_overloaded",
            same_account_transient_attempts=0,
            elapsed_seconds=30.0,  # 30 + 15 = 45 > 40
            budget=budget,
            openai_alpha_capacity_retry_enabled=True,
        )
        assert plan["action"] == "deadline_exhausted"

    def test_plan_with_coordinator_budget_allows_retry(self):
        budget = OpenAIAlphaCapacityRetryBudget(deadline_seconds=40.0)
        plan = plan_responses_pre_commit_retry(
            error_class="server_overloaded",
            same_account_transient_attempts=0,
            elapsed_seconds=10.0,  # 10 + 15 = 25 <= 40
            budget=budget,
            openai_alpha_capacity_retry_enabled=True,
        )
        assert plan["action"] == "retry_same_account"
        assert plan["wait_seconds"] == 15.0

    def test_plan_non_capacity_errors_unchanged(self):
        """Non-capacity errors are still excluded."""
        budget = OpenAIAlphaCapacityRetryBudget()
        plan = plan_responses_pre_commit_retry(
            error_class="usage_limit_reached",
            same_account_transient_attempts=0,
            elapsed_seconds=0.0,
            budget=budget,
        )
        assert plan["action"] == "rotate_account"

    def test_plan_none_error_class_unchanged(self):
        budget = OpenAIAlphaCapacityRetryBudget()
        plan = plan_responses_pre_commit_retry(
            error_class=None,
            same_account_transient_attempts=0,
            elapsed_seconds=0.0,
            budget=budget,
        )
        assert plan["action"] == "terminal"

    def test_plan_repeating_240s_within_deadline(self):
        budget = OpenAIAlphaCapacityRetryBudget()
        plan = plan_responses_pre_commit_retry(
            error_class="server_overloaded",
            same_account_transient_attempts=5,  # 6th attempt
            elapsed_seconds=100.0,
            budget=budget,
            openai_alpha_capacity_retry_enabled=True,
        )
        assert plan["action"] == "retry_same_account"
        assert plan["wait_seconds"] == 240.0

    def test_plan_deadline_exhausted_has_retryable_true(self):
        budget = OpenAIAlphaCapacityRetryBudget(deadline_seconds=10.0)
        plan = plan_responses_pre_commit_retry(
            error_class="server_overloaded",
            same_account_transient_attempts=0,
            elapsed_seconds=5.0,  # 5 + 15 = 20 > 10
            budget=budget,
            openai_alpha_capacity_retry_enabled=True,
        )
        assert plan["action"] == "deadline_exhausted"
        assert plan["retryable"] is True
        assert plan["http_status"] == 503


class TestCoordinatorNoReplayBoundary:
    """Ensure the coordinator does not replay after substantive output."""
    def test_coordinator_does_not_retry_after_record_terminal(self):
        coordinator = OpenAIAlphaCapacityRetryCoordinator(
            target_identity="openai:gpt",
        )
        assert coordinator.terminal_reason == ""
        coordinator.record_terminal("deadline_exhausted")
        assert coordinator.terminal_reason == "deadline_exhausted"
        # After terminal, retry_count is unchanged (record_terminal doesn't
        # increment it; only record_retry does).
        assert coordinator.retry_count == 0


def test_central_capacity_retry_target_is_scoped_to_openai_responses(
    monkeypatch,
):
    request = _responses_request({"model": "gpt-5.4"})
    monkeypatch.delenv("AAWM_LITELLM_ENVIRONMENT", raising=False)
    monkeypatch.delenv("AAWM_OPENAI_CAPACITY_RETRY_ENABLED", raising=False)
    assert _is_openai_alpha_capacity_retry_target(
        request=request,
        url=httpx.URL("https://api.openai.com/v1/responses"),
        endpoint_type=EndpointType.OPENAI,
    )

    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    assert _is_openai_alpha_capacity_retry_target(
        request=request,
        url=httpx.URL("https://api.openai.com/v1/responses"),
        endpoint_type=EndpointType.OPENAI,
    )
    assert _is_openai_alpha_capacity_retry_target(
        request=request,
        url=httpx.URL("https://chatgpt.com/backend-api/codex/responses"),
        endpoint_type=EndpointType.OPENAI,
    )
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-dev")
    assert _is_openai_alpha_capacity_retry_target(
        request=request,
        url=httpx.URL("https://api.openai.com/v1/responses"),
        endpoint_type=EndpointType.OPENAI,
    )
    monkeypatch.setenv("AAWM_OPENAI_CAPACITY_RETRY_ENABLED", "false")
    assert not _is_openai_alpha_capacity_retry_target(
        request=request,
        url=httpx.URL("https://api.openai.com/v1/responses"),
        endpoint_type=EndpointType.OPENAI,
    )


def test_alpha_capacity_planner_gate_requires_openai_responses_route(monkeypatch):
    request = _responses_request({"model": "gpt-5.4"})
    candidate = {
        "provider": "openai",
        "route_family": "codex_responses",
    }
    monkeypatch.delenv("AAWM_OPENAI_CAPACITY_RETRY_ENABLED", raising=False)
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    assert _is_openai_alpha_capacity_retry_enabled(
        request=request,
        candidate=candidate,
        is_codex_alias=True,
    )
    assert not _is_openai_alpha_capacity_retry_enabled(
        request=request,
        candidate={**candidate, "provider": "openrouter"},
        is_codex_alias=True,
    )
    assert _is_openai_alpha_capacity_retry_enabled(
        request=request,
        candidate={**candidate, "route_family": "anthropic_openai_responses_adapter"},
        is_codex_alias=True,
    )
    assert _is_openai_alpha_capacity_retry_enabled(
        request=request,
        candidate=candidate,
        is_codex_alias=False,
    )
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-dev")
    assert _is_openai_alpha_capacity_retry_enabled(
        request=request,
        candidate=candidate,
        is_codex_alias=True,
    )
    monkeypatch.setenv("AAWM_OPENAI_CAPACITY_RETRY_ENABLED", "0")
    assert not _is_openai_alpha_capacity_retry_enabled(
        request=request,
        candidate=candidate,
        is_codex_alias=True,
    )


def test_selected_model_at_capacity_message_is_retryable_pre_commit():
    error_class, classification, retryable = (
        PassThroughStreamingHandler._classify_responses_pre_commit_error(
            {
                "message": (
                    "Selected model is at capacity. Please try a different model."
                )
            }
        )
    )
    assert error_class == "server_overloaded"
    assert classification == "transient_capacity"
    assert retryable is True


@pytest.mark.parametrize("status_code", [500, 502, 503, 504, 529])
def test_provider_availability_opaque_http_error_is_transient_capacity(status_code):
    """Provider availability errors retry even with opaque bodies."""
    exc = HTTPException(
        status_code=status_code,
        detail={"message": "temporarily unavailable"},
    )
    exc._aawm_provider_returned = True
    assert _classify_passthrough_raw_http_error(
        exc, status_code=status_code
    ) == ("upstream_transient_internal", "transient_upstream", True)


def test_local_opaque_availability_error_does_not_infer_provider_capacity():
    exc = HTTPException(
        status_code=529,
        detail={"message": "temporarily unavailable"},
    )
    classified = _classify_passthrough_raw_http_error(exc, status_code=529)
    assert classified is None or classified[2] is False


def test_provider_quota_429_remains_account_exhaustion_terminal():
    exc = HTTPException(
        status_code=429,
        detail={"error": {"code": "usage_limit_reached", "message": "quota"}},
    )
    exc._aawm_provider_returned = True
    assert _classify_passthrough_raw_http_error(exc, status_code=429) == (
        "usage_limit_reached",
        "usage_limit_reached",
        False,
    )


def test_selected_model_at_capacity_http_error_is_transient_capacity():
    exc = HTTPException(
        status_code=503,
        detail={
            "error": {
                "message": (
                    "Selected model is at capacity. Please try a different model."
                )
            }
        },
    )
    classified = _classify_passthrough_raw_http_error(exc, status_code=503)
    assert classified is not None
    error_class, classification, retryable = classified
    assert error_class == "server_overloaded"
    assert classification == "transient_capacity"
    assert retryable is True


@pytest.mark.asyncio
async def test_provider_529_opaque_hidden_retry_recovers():
    """Provider 529 availability without a structured body still retries."""
    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.within_deadline.return_value = True
    coordinator.next_wait_seconds.return_value = 0.0
    coordinator.sleep_with_wakeup = AsyncMock(return_value="timer")
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    coordinator.signal_success = AsyncMock()
    attempts = 0
    failure = HTTPException(529, detail={"message": "temporarily unavailable"})
    failure._aawm_provider_returned = True

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise failure
        return "committed"

    result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
        kwargs={},
        operation_name="stream_pre_first_byte",
        operation=operation,
        caller_managed_hidden_retry=False,
        openai_capacity_coordinator=coordinator,
    )
    assert result == "committed"
    assert attempts == 2
    coordinator.record_retry.assert_called_once_with(
        "timer", error_class="http_status_529", status_code=529
    )


@pytest.mark.asyncio
async def test_selected_model_at_capacity_hidden_retry_recovers():
    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.within_deadline.return_value = True
    coordinator.next_wait_seconds.return_value = 15.0
    coordinator.sleep_with_wakeup = AsyncMock(return_value="timer")
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    coordinator.signal_success = AsyncMock()
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ResponsesStreamPreCommitFailure(
                error_class="server_overloaded",
                classification="transient_capacity",
                retryable=True,
                message=(
                    "Selected model is at capacity. Please try a different model."
                ),
            )
        return "committed"

    result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
        kwargs={},
        operation_name="stream_pre_first_byte",
        operation=operation,
        caller_managed_hidden_retry=False,
        openai_capacity_coordinator=coordinator,
    )

    assert result == "committed"
    assert attempts == 2
    coordinator.record_retry.assert_called_once()
    coordinator.record_terminal.assert_called_once_with(
        "success",
        error_class="success",
        status_code=200,
    )


def test_alpha_capacity_planner_gate_rejects_non_responses_route(monkeypatch):
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/chat/completions",
            "raw_path": b"/openai_passthrough/chat/completions",
            "query_string": b"",
            "headers": [],
        }
    )
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    assert not _is_openai_alpha_capacity_retry_enabled(
        request=request,
        candidate={
            "provider": "openai",
            "route_family": "codex_responses",
        },
        is_codex_alias=True,
    )


def test_central_capacity_retry_target_rejects_non_openai_upstream_in_alpha(
    monkeypatch,
):
    request = _responses_request({"model": "gpt-5.4"})
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    assert not _is_openai_alpha_capacity_retry_target(
        request=request,
        url=httpx.URL("https://api.anthropic.com/v1/messages"),
        endpoint_type=EndpointType.ANTHROPIC,
    )
    assert not _is_openai_alpha_capacity_retry_target(
        request=request,
        url=httpx.URL("https://api.openai.com/v1/chat/completions"),
        endpoint_type=EndpointType.OPENAI,
    )


@pytest.mark.asyncio
async def test_central_coordinator_replaces_legacy_precommit_cap():
    coordinator = OpenAIAlphaCapacityRetryCoordinator(
        target_identity="openai:gpt",
        budget=OpenAIAlphaCapacityRetryBudget(deadline_seconds=60.0),
    )
    coordinator.within_deadline = MagicMock(return_value=True)
    coordinator.sleep_with_wakeup = AsyncMock(return_value="timer")
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    coordinator.signal_success = AsyncMock()

    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ResponsesStreamPreCommitFailure(
                error_class="server_overloaded",
                classification="transient_capacity",
                retryable=True,
                message="overloaded",
            )
        return "committed"

    result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
        kwargs={},
        operation_name="stream_pre_first_byte",
        operation=operation,
        caller_managed_hidden_retry=False,
        openai_capacity_coordinator=coordinator,
    )

    assert result == "committed"
    assert attempts == 3
    assert coordinator.sleep_with_wakeup.await_count == 2
    assert [call.args[0] for call in coordinator.record_retry.call_args_list] == [
        "timer",
        "timer",
    ]
    assert [
        call.kwargs for call in coordinator.sleep_with_wakeup.call_args_list
    ] == [
        {"error_class": "server_overloaded", "status_code": 503},
        {"error_class": "server_overloaded", "status_code": 503},
    ]
    assert [
        call.kwargs for call in coordinator.record_retry.call_args_list
    ] == [
        {"error_class": "server_overloaded", "status_code": 503},
        {"error_class": "server_overloaded", "status_code": 503},
    ]
    coordinator.record_terminal.assert_called_once_with(
        "success",
        error_class="success",
        status_code=200,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception_kind", "status_code", "error_field", "error_value"),
    [
        ("http_exception", 429, "code", "server_overloaded"),
        ("http_status_error", 502, "type", "server_overloaded"),
        ("http_exception", 503, "code", "server_overloaded"),
        ("http_exception", 500, "code", "server_is_overloaded"),
        ("http_status_error", 529, "type", "server_is_overloaded"),
        ("http_status_error", 504, "code", "capacity_exhausted"),
        ("http_exception", 500, "type", "capacity_exhausted"),
        ("http_exception", 500, "code", "internal_error"),
    ],
)
async def test_central_coordinator_retries_raw_http_overload_then_succeeds(
    exception_kind: str,
    status_code: int,
    error_field: str,
    error_value: str,
):
    overload_payload = {
        "error": {
            error_field: error_value,
            "message": "Please try again later.",
        }
    }
    headers = {"Retry-After": "1", "X-Upstream": "capacity"}
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(
        status_code,
        request=request,
        content=json.dumps(overload_payload).encode("utf-8"),
        headers=headers,
    )
    overload_exception: Exception
    if exception_kind == "http_exception":
        overload_exception = HTTPException(
            status_code=status_code,
            detail=overload_payload,
            headers=headers,
        )
    else:
        overload_exception = httpx.HTTPStatusError(
            "upstream overload",
            request=request,
            response=response,
        )

    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.within_deadline.return_value = True
    coordinator.next_wait_seconds.return_value = 15.0
    coordinator.sleep_with_wakeup = AsyncMock(return_value="timer")
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    coordinator.signal_success = AsyncMock()

    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise overload_exception
        return "committed"

    result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
        kwargs={},
        operation_name="stream_pre_first_byte",
        operation=operation,
        caller_managed_hidden_retry=False,
        openai_capacity_coordinator=coordinator,
    )

    assert result == "committed"
    assert attempts == 2
    coordinator.sleep_with_wakeup.assert_awaited_once_with(
        15.0,
        error_class=f"http_status_{status_code}",
        status_code=status_code,
    )
    coordinator.record_retry.assert_called_once_with(
        "timer",
        error_class=f"http_status_{status_code}",
        status_code=status_code,
    )
    coordinator.signal_success.assert_awaited_once()
    coordinator.record_terminal.assert_called_once_with(
        "success",
        error_class="success",
        status_code=200,
    )
    if isinstance(overload_exception, HTTPException):
        assert overload_exception.status_code == status_code
        assert overload_exception.detail == overload_payload
        assert overload_exception.headers == headers
    else:
        assert overload_exception.response.status_code == status_code
        assert overload_exception.response.content == json.dumps(
            overload_payload
        ).encode("utf-8")
        assert overload_exception.response.headers["retry-after"] == "1"
        assert overload_exception.response.headers["x-upstream"] == "capacity"


@pytest.mark.asyncio
async def test_central_coordinator_preserves_last_capacity_failure_on_expiry():
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte

    terminal_payload = {
        "error": {
            "type": "server_overloaded",
            "code": "server_overloaded",
            "message": "The upstream server is overloaded.",
        }
    }
    terminal_exception = HTTPException(
        status_code=502,
        detail=terminal_payload,
        headers={"Retry-After": "999999"},
    )
    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.within_deadline.return_value = True
    coordinator.next_wait_seconds.return_value = 0.0
    coordinator.sleep_with_wakeup = AsyncMock(return_value="timer")
    coordinator.record_retry = MagicMock()

    await_calls = 0

    async def operation():
        nonlocal await_calls
        await_calls += 1
        if await_calls == 1:
            raise terminal_exception
        return "unreachable"

    async def fake_await(
        operation,
        *,
        timeout_seconds,
        operation_name,
    ):
        if await_calls == 0:
            return await operation()
        raise pte._PassthroughHiddenRetryBudgetTimeout("expired")

    with patch.object(
        pte,
        "_await_passthrough_pre_first_byte_operation",
        new=fake_await,
    ):
        with pytest.raises(HTTPException) as raised:
            await _execute_passthrough_pre_first_byte_with_hidden_retries(
                kwargs={},
                operation_name="stream_pre_first_byte",
                operation=operation,
                caller_managed_hidden_retry=False,
                openai_capacity_coordinator=coordinator,
            )

    assert raised.value is terminal_exception
    assert raised.value.status_code == 502
    assert raised.value.detail == terminal_payload
    assert raised.value.headers == {"Retry-After": "999999"}
    coordinator.record_terminal.assert_called_once_with(
        "deadline_exhausted", error_class="server_overloaded", status_code=502
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_capacity", [False, True])
async def test_legacy_budget_timeout_preserves_original_exception(prior_capacity):
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte

    timeout = pte._PassthroughHiddenRetryBudgetTimeout("expired")
    capacity = HTTPException(
        status_code=503,
        detail={"error": {"code": "server_overloaded"}},
        headers={"Retry-After": "20"},
    )
    outcomes = [capacity, timeout] if prior_capacity else [timeout]

    async def fake_await(*args, **kwargs):
        raise outcomes.pop(0)

    with patch.object(
        pte, "_await_passthrough_pre_first_byte_operation", new=fake_await
    ), patch.object(pte.asyncio, "sleep", new=AsyncMock()):
        with pytest.raises(pte._PassthroughHiddenRetryBudgetTimeout) as raised:
            await _execute_passthrough_pre_first_byte_with_hidden_retries(
                kwargs={},
                operation=AsyncMock(),
                operation_name="non_stream_pre_first_byte",
                caller_managed_hidden_retry=False,
                custom_llm_provider="other",
            )
    assert raised.value is timeout
    assert not outcomes
    assert pte._get_passthrough_terminal_wire_headers(capacity) == {}


@pytest.mark.asyncio
async def test_central_coordinator_expiry_without_prior_failure_returns_504():
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.proxy_server import openai_exception_handler

    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0

    async def fake_await(
        operation,
        *,
        timeout_seconds,
        operation_name,
    ):
        raise pte._PassthroughHiddenRetryBudgetTimeout(
            "Pass-through stream_pre_first_byte hidden retry budget exhausted"
        )

    with patch.object(
        pte,
        "_await_passthrough_pre_first_byte_operation",
        new=fake_await,
    ):
        with pytest.raises(HTTPException) as raised:
            await _execute_passthrough_pre_first_byte_with_hidden_retries(
                kwargs={},
                operation=AsyncMock(),
                operation_name="stream_pre_first_byte",
                caller_managed_hidden_retry=False,
                openai_capacity_coordinator=coordinator,
            )

    assert raised.value.status_code == 504
    assert "hidden retry budget exhausted" in str(raised.value.detail)
    proxy_exception = ProxyException(
        message=raised.value.detail,
        type="None",
        param="None",
        code=raised.value.status_code,
        headers=pte._get_passthrough_terminal_wire_headers(raised.value),
    )
    response = await openai_exception_handler(
        MagicMock(spec=Request), proxy_exception
    )
    assert response.status_code == 504
    assert response.headers["retry-after"] == "10"


@pytest.mark.parametrize(
    ("expired", "upstream_retry_after", "expected"),
    [
        (True, "17", {"Retry-After": "17"}),
        (True, "999999", {"Retry-After": "7200"}),
        (True, "invalid", {"Retry-After": "10"}),
        (True, None, {"Retry-After": "10"}),
        (False, "17", {}),
    ],
)
def test_terminal_wire_headers_read_preserved_upstream_headers(
    expired, upstream_retry_after, expected,
):
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte

    exc = ProxyException(
        message="capacity", type="None", param="None", code=503,
        headers={"x-litellm-call-id": "test"},
    )
    exc.upstream_headers = {
        "content-length": "1",
        "transfer-encoding": "chunked",
        "content-encoding": "gzip",
    }
    if upstream_retry_after is not None:
        exc.upstream_headers["rEtRy-AfTeR"] = upstream_retry_after
    exc._aawm_openai_capacity_expired = expired
    assert pte._get_passthrough_terminal_wire_headers(exc) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception_kind", "status_code", "error_payload"),
    [
        (
            "http_exception",
            429,
            {
                "error": {
                    "type": "usage_limit_reached",
                    "code": "usage_limit_reached",
                    "message": "Quota exhausted.",
                }
            },
        ),
        (
            "http_status_error",
            503,
            {
                "error": {
                    "type": "invalid_api_key",
                    "code": "invalid_api_key",
                    "message": "Authentication failed.",
                }
            },
        ),
        (
            "http_exception", 500,
            {"error": {"code": "capacity_exhausted", "message": "Quota exhausted."}},
        ),
        (
            "http_status_error", 529,
            {"error": {"type": "server_is_overloaded", "code": "invalid_api_key"}},
        ),
        (
            "http_exception", 503,
            {"error": {"code": "server_is_overloaded", "type": "usage_limit_reached"}},
        ),
        (
            "http_status_error", 500,
            {"error": {"type": "capacity_exhausted", "code": "token_invalidated"}},
        ),
        (
            "http_exception", 429,
            {"error": {"code": "rate_limit_exceeded", "message": "Local request limit."}},
        ),
        (
            "http_status_error", 504,
            {"error": {"code": "upstream_timeout", "message": "Gateway timeout."}},
        ),
    ],
)
async def test_central_coordinator_exits_raw_http_quota_or_auth_immediately(
    exception_kind: str,
    status_code: int,
    error_payload: dict[str, Any],
):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(
        status_code,
        request=request,
        content=json.dumps(error_payload).encode("utf-8"),
    )
    if exception_kind == "http_exception":
        exception: Exception = HTTPException(
            status_code=status_code,
            detail=error_payload,
            headers={"X-Upstream": "quota"},
        )
    else:
        exception = httpx.HTTPStatusError(
            "upstream terminal error",
            request=request,
            response=response,
        )

    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.sleep_with_wakeup = AsyncMock(
        side_effect=AssertionError("non-capacity HTTP error must not sleep")
    )
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()

    async def operation():
        raise exception

    with pytest.raises(type(exception)) as raised:
        await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            openai_capacity_coordinator=coordinator,
        )

    assert raised.value is exception
    coordinator.sleep_with_wakeup.assert_not_awaited()
    coordinator.record_retry.assert_not_called()
    coordinator.record_terminal.assert_called_once_with(
        "non_capacity_error",
        error_class=f"http_status_{status_code}",
        status_code=status_code,
    )


@pytest.mark.asyncio
async def test_central_coordinator_uses_remaining_deadline_once_per_attempt():
    coordinator = OpenAIAlphaCapacityRetryCoordinator(
        target_identity="openai:gpt",
    )
    coordinator.within_deadline = MagicMock(return_value=True)
    coordinator.next_wait_seconds = MagicMock(return_value=15.0)
    coordinator.sleep_with_wakeup = AsyncMock(return_value="timer")
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    coordinator.signal_success = AsyncMock()

    attempts = 0
    timeout_values: list[Optional[float]] = []

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ResponsesStreamPreCommitFailure(
                error_class="server_overloaded",
                classification="transient_capacity",
                retryable=True,
                message="overloaded",
            )
        return "committed"

    async def fake_await(
        operation,
        *,
        timeout_seconds,
        operation_name,
    ):
        timeout_values.append(timeout_seconds)
        return await operation()

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints."
            "_await_passthrough_pre_first_byte_operation",
            new=fake_await,
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.time.monotonic",
            return_value=0.0,
        ),
        patch.object(
            type(coordinator),
            "remaining_seconds",
            new_callable=PropertyMock,
        ) as remaining_seconds,
    ):
        remaining_seconds.side_effect = [7200.0, 7200.0, 7185.0]
        result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            openai_capacity_coordinator=coordinator,
        )

    assert result == "committed"
    assert timeout_values == [7200.0, 7185.0]
    coordinator.record_terminal.assert_called_once_with(
        "success",
        error_class="success",
        status_code=200,
    )


@pytest.mark.asyncio
async def test_central_coordinator_uses_repeating_capacity_schedule():
    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.within_deadline.return_value = True
    coordinator.next_wait_seconds.side_effect = [
        15.0,
        30.0,
        60.0,
        120.0,
        240.0,
        240.0,
    ]
    coordinator.sleep_with_wakeup = AsyncMock(return_value="timer")
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    coordinator.signal_success = AsyncMock()

    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts <= 6:
            raise ResponsesStreamPreCommitFailure(
                error_class="server_overloaded",
                classification="transient_capacity",
                retryable=True,
                message="overloaded",
            )
        return "committed"

    result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
        kwargs={},
        operation_name="stream_pre_first_byte",
        operation=operation,
        caller_managed_hidden_retry=False,
        openai_capacity_coordinator=coordinator,
    )

    assert result == "committed"
    assert attempts == 7
    assert [
        call.args[0]
        for call in coordinator.sleep_with_wakeup.call_args_list
    ] == [15.0, 30.0, 60.0, 120.0, 240.0, 240.0]
    assert coordinator.record_retry.call_count == 6
    assert all(
        call.kwargs == {"error_class": "server_overloaded", "status_code": 503}
        for call in coordinator.sleep_with_wakeup.call_args_list
    )
    assert all(
        call.kwargs == {"error_class": "server_overloaded", "status_code": 503}
        for call in coordinator.record_retry.call_args_list
    )
    coordinator.record_terminal.assert_called_once_with(
        "success",
        error_class="success",
        status_code=200,
    )


@pytest.mark.asyncio
async def test_central_coordinator_does_not_tight_loop_non_capacity_retryable():
    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.sleep_with_wakeup = AsyncMock(
        side_effect=AssertionError("non-capacity retry must not sleep")
    )
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()

    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        raise httpx.ReadError("connection reset")

    with pytest.raises(httpx.ReadError):
        await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            openai_capacity_coordinator=coordinator,
        )

    assert attempts == 1
    coordinator.sleep_with_wakeup.assert_not_awaited()
    coordinator.record_retry.assert_not_called()
    coordinator.record_terminal.assert_called_once_with(
        "non_capacity_error",
        error_class="upstream_connectivity_failure",
        status_code=None,
    )


@pytest.mark.asyncio
async def test_direct_capacity_owner_cancels_inflight_operation_on_disconnect():
    request = MagicMock(spec=Request)
    operation_started = asyncio.Event()
    operation_cancelled = asyncio.Event()
    disconnect_polls = 0

    async def is_disconnected() -> bool:
        nonlocal disconnect_polls
        disconnect_polls += 1
        return operation_started.is_set()

    request.is_disconnected = is_disconnected
    coordinator = MagicMock()
    coordinator.deadline_seconds = 60.0
    coordinator.remaining_seconds = 60.0
    coordinator.elapsed_seconds = 0.0
    coordinator.remaining_seconds = 60.0
    coordinator.signal_success = AsyncMock()
    coordinator.record_terminal = MagicMock()
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        operation_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            operation_cancelled.set()
            raise

    with pytest.raises(asyncio.CancelledError):
        await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            request=request,
            openai_capacity_coordinator=coordinator,
        )

    assert attempts == 1
    assert operation_cancelled.is_set()
    coordinator.record_terminal.assert_called_once_with(
        "client_disconnected",
        error_class="client_disconnected",
        status_code=None,
    )
    assert not coordinator.sleep_with_wakeup.called
    polls_after_cancel = disconnect_polls
    await asyncio.sleep(0.3)
    assert disconnect_polls == polls_after_cancel


@pytest.mark.asyncio
async def test_direct_capacity_owner_cancels_retry_wait_on_disconnect():
    request = MagicMock(spec=Request)
    wait_started = asyncio.Event()
    wait_cancelled = asyncio.Event()
    disconnect_polls = 0

    async def is_disconnected() -> bool:
        nonlocal disconnect_polls
        disconnect_polls += 1
        return wait_started.is_set()

    request.is_disconnected = is_disconnected
    coordinator = MagicMock()
    coordinator.deadline_seconds = 60.0
    coordinator.remaining_seconds = 60.0
    coordinator.within_deadline.return_value = True
    coordinator.next_wait_seconds.return_value = 15.0
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        raise ResponsesStreamPreCommitFailure(
            error_class="server_overloaded",
            classification="transient_capacity",
            retryable=True,
            message="overloaded",
        )

    async def sleep_with_wakeup(
        seconds: float, *, error_class: str, status_code: int
    ) -> str:
        assert seconds == 15.0
        wait_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            wait_cancelled.set()
            raise
        return "timer"

    coordinator.sleep_with_wakeup = sleep_with_wakeup

    with pytest.raises(asyncio.CancelledError):
        await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            request=request,
            openai_capacity_coordinator=coordinator,
        )

    assert attempts == 1
    assert wait_cancelled.is_set()
    coordinator.record_terminal.assert_called_once_with(
        "client_disconnected",
        error_class="server_overloaded",
        status_code=503,
    )
    coordinator.record_retry.assert_not_called()
    polls_after_cancel = disconnect_polls
    await asyncio.sleep(0.3)
    assert disconnect_polls == polls_after_cancel


@pytest.mark.asyncio
async def test_direct_capacity_owner_records_external_cancellation_during_wait():
    request = MagicMock(spec=Request)
    wait_started = asyncio.Event()
    wait_cancelled = asyncio.Event()
    disconnect_polls = 0

    async def is_disconnected() -> bool:
        nonlocal disconnect_polls
        disconnect_polls += 1
        return False

    request.is_disconnected = is_disconnected
    coordinator = MagicMock()
    coordinator.deadline_seconds = 60.0
    coordinator.remaining_seconds = 60.0
    coordinator.within_deadline.return_value = True
    coordinator.next_wait_seconds.return_value = 15.0
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        raise ResponsesStreamPreCommitFailure(
            error_class="server_overloaded",
            classification="transient_capacity",
            retryable=True,
            message="overloaded",
        )

    async def sleep_with_wakeup(
        seconds: float, *, error_class: str, status_code: int
    ) -> str:
        assert seconds == 15.0
        wait_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            wait_cancelled.set()
            raise
        return "timer"

    coordinator.sleep_with_wakeup = sleep_with_wakeup
    task = asyncio.create_task(
        _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            request=request,
            openai_capacity_coordinator=coordinator,
        )
    )
    await wait_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert attempts == 1
    assert wait_cancelled.is_set()
    coordinator.record_terminal.assert_called_once_with(
        "cancelled",
        error_class="server_overloaded",
        status_code=503,
    )
    coordinator.record_retry.assert_not_called()
    polls_after_cancel = disconnect_polls
    await asyncio.sleep(0.3)
    assert disconnect_polls == polls_after_cancel


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error"])
async def test_direct_capacity_owner_cleans_disconnect_watcher_on_exit(outcome):
    request = MagicMock(spec=Request)
    disconnect_polls = 0

    async def is_disconnected() -> bool:
        nonlocal disconnect_polls
        disconnect_polls += 1
        return False

    request.is_disconnected = is_disconnected
    coordinator = MagicMock()
    coordinator.deadline_seconds = 60.0
    coordinator.remaining_seconds = 60.0
    coordinator.signal_success = AsyncMock()

    async def operation():
        if outcome == "error":
            raise RuntimeError("terminal")
        return "ok"

    if outcome == "error":
        with pytest.raises(RuntimeError, match="terminal"):
            await _execute_passthrough_pre_first_byte_with_hidden_retries(
                kwargs={},
                operation_name="stream_pre_first_byte",
                operation=operation,
                caller_managed_hidden_retry=False,
                request=request,
                openai_capacity_coordinator=coordinator,
            )
    else:
        result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            request=request,
            openai_capacity_coordinator=coordinator,
        )
        assert result == "ok"

    polls_after_exit = disconnect_polls
    await asyncio.sleep(0.3)
    assert disconnect_polls == polls_after_exit


@pytest.mark.asyncio
async def test_caller_managed_hidden_retry_does_not_start_disconnect_watcher():
    request = MagicMock(spec=Request)
    request.is_disconnected = AsyncMock(
        side_effect=AssertionError("caller-managed sends must not watch")
    )
    coordinator = MagicMock()
    coordinator.remaining_seconds = 60.0
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        return "ok"

    result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
        kwargs={},
        operation_name="stream_pre_first_byte",
        operation=operation,
        caller_managed_hidden_retry=True,
        request=request,
        openai_capacity_coordinator=coordinator,
    )

    assert result == "ok"
    assert attempts == 1
    request.is_disconnected.assert_not_awaited()


def test_candidate_loop_planner_calls_pass_live_elapsed_and_deadline():
    """Candidate-loop planner calls must use live request-wide elapsed/deadline.

    Passing only per-slot attempt counts lets ``plan_responses_pre_commit_retry``
    default ``elapsed_seconds=0.0`` and reuse a stale schedule instead of the
    request-wide two-hour deadline.
    """
    import ast
    from pathlib import Path

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        candidate_loop,
    )

    tree = ast.parse(
        Path(candidate_loop.__file__).read_text(encoding="utf-8"),
        filename=candidate_loop.__file__,
    )
    handle = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "handle_alias_route"
    )

    assigned_names = {
        target.id
        for node in ast.walk(handle)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    annotated_names = {
        node.target.id
        for node in ast.walk(handle)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert "request_retry_started_at" in assigned_names
    assert "request_retry_budget" in assigned_names | annotated_names

    calls = [
        node
        for node in ast.walk(handle)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "plan_responses_pre_commit_retry"
    ]
    assert len(calls) == 2

    def _name_ids(node: ast.AST) -> set[str]:
        return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}

    def _attr_names(node: ast.AST) -> set[str]:
        names: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Attribute):
                names.add(child.attr)
        return names

    for call in calls:
        keywords = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
        assert set(keywords) >= {
            "error_class",
            "same_account_transient_attempts",
            "elapsed_seconds",
            "budget",
            "openai_alpha_capacity_retry_enabled",
        }
        elapsed_names = _name_ids(keywords["elapsed_seconds"])
        elapsed_attrs = _attr_names(keywords["elapsed_seconds"])
        budget_names = _name_ids(keywords["budget"])
        assert "request_retry_started_at" in elapsed_names
        assert "monotonic" in elapsed_attrs
        assert "_is_openai_alpha_capacity_retry_enabled" in _attr_names(
            keywords["openai_alpha_capacity_retry_enabled"]
        )
        assert "same_account_transient_attempts_by_slot" not in elapsed_names
        assert "request_retry_budget" in budget_names
        assert "same_account_transient_attempts_by_slot" not in budget_names


@pytest.mark.asyncio
async def test_nonstream_openai_passthrough_responses_hands_off_capacity_coordinator(
    monkeypatch,
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = SimpleNamespace(path="/openai_passthrough/v1/responses")
    mock_request.headers = {"content-type": "application/json"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()
    mock_request.is_disconnected = AsyncMock(return_value=False)
    custom_body = {"model": "gpt-5.4"}
    monkeypatch.setenv(
        "AAWM_ALIAS_ROUTING_STATE_NAMESPACE", "aawm-routing-test-v2"
    )
    upstream_response = MagicMock()
    upstream_response.status_code = 200
    upstream_response.headers = {"content-type": "application/json"}
    upstream_response.aiter_bytes = AsyncMock(return_value=[b'{"ok": true}'])
    upstream_response.aread = AsyncMock(return_value=b'{"ok": true}')
    captured: dict[str, Any] = {}

    async def run_with_renewal(_lease, operation):
        return await operation()

    async def execute_hidden_retries(**kwargs):
        captured.update(kwargs)
        return upstream_response

    with patch.object(
        pte,
        "_aawm_session_owner_pre_send_guard",
        new=AsyncMock(),
    ), patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=None,
    ), patch.object(
        sa,
        "run_with_session_owner_lease_renewal",
        new=run_with_renewal,
    ), patch.object(
        sa,
        "finalize_request_session_owner_lease",
        new=AsyncMock(),
    ), patch.object(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        new=execute_hidden_retries,
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
    ) as mock_get_client, patch(
        "litellm.proxy.proxy_server.proxy_logging_obj"
    ) as mock_logging_obj, patch.object(
        pte.pass_through_endpoint_logging,
        "pass_through_async_success_handler",
        new_callable=AsyncMock,
    ):
        mock_client_obj = MagicMock()
        mock_client_obj.client = MagicMock()
        mock_get_client.return_value = mock_client_obj
        mock_logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
        mock_logging_obj.post_call_success_hook = AsyncMock()
        mock_logging_obj.post_call_failure_hook = AsyncMock()

        await pass_through_request(
            request=mock_request,
            target="https://api.openai.com/v1/responses",
            custom_headers={},
            user_api_key_dict=MagicMock(),
            custom_body=custom_body,
            custom_llm_provider="openai",
            stream=False,
        )

    coordinator = captured.get("openai_capacity_coordinator")
    assert captured.get("operation_name") == "non_stream_pre_first_byte"
    assert captured.get("request") is mock_request
    assert isinstance(coordinator, OpenAIAlphaCapacityRetryCoordinator)
    assert coordinator.deadline_seconds == 7200.0
    assert coordinator._namespace == "aawm-routing-test-v2"
    assert coordinator._target_identity == (
        "openai:gpt-5.4@api.openai.com/v1/responses"
    )


def _stub_session_owner_lease(monkeypatch, session_affinity):
    async def run_without_lease(_lease, operation):
        return await operation()

    monkeypatch.setattr(
        session_affinity, "get_request_session_owner_lease", lambda *_args: None
    )
    monkeypatch.setattr(
        session_affinity, "run_with_session_owner_lease_renewal", run_without_lease
    )
    monkeypatch.setattr(
        session_affinity, "finalize_request_session_owner_lease", AsyncMock()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_reason", "status_code", "expected_exception"),
    [
        ("redirect", 302, ProxyException),
        ("cancelled", 200, asyncio.CancelledError),
    ],
)
@pytest.mark.parametrize("stream_request", [False, True])
async def test_openai_post_send_close_failure_preserves_primary_exit(
    monkeypatch,
    exit_reason,
    status_code,
    expected_exception,
    stream_request,
):
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    class CloseFailingStream(httpx.AsyncByteStream):
        def __init__(self):
            self.close_calls = 0

        async def __aiter__(self):
            if False:
                yield b""

        async def aclose(self):
            self.close_calls += 1
            raise RuntimeError("upstream response close failed")

    custom_body = {"model": "gpt-5.4", "input": "test"}
    request = _responses_request(custom_body)
    request.is_disconnected = AsyncMock(return_value=False)
    upstream_stream = CloseFailingStream()
    response_returned = False
    responses = []

    async def dispatch(outgoing_request):
        nonlocal response_returned
        upstream_response = httpx.Response(
            status_code=status_code,
            headers={
                "content-type": "application/json",
                **(
                    {"location": "https://redirect.example/v1/responses"}
                    if exit_reason == "redirect"
                    else {}
                ),
            },
            stream=upstream_stream,
            request=outgoing_request,
        )
        responses.append(upstream_response)
        response_returned = True
        return upstream_response

    client = httpx.AsyncClient(transport=httpx.MockTransport(dispatch), timeout=2)
    monkeypatch.setattr(
        pte,
        "get_async_httpx_client",
        lambda *_args, **_kwargs: SimpleNamespace(client=client),
    )
    monkeypatch.setattr(
        pte,
        "_read_request_body",
        AsyncMock(return_value=custom_body),
    )
    monkeypatch.setattr(pte, "_aawm_session_owner_pre_send_guard", AsyncMock())

    async def execute_operation(**kwargs):
        return await kwargs["operation"]()

    monkeypatch.setattr(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        execute_operation,
    )

    _stub_session_owner_lease(monkeypatch, sa)
    logging_obj = MagicMock()
    logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
    logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logging_obj)

    primary_cancellation = asyncio.CancelledError("client request cancelled")
    if exit_reason == "cancelled":
        ensure_precommit_send_active = pte.ensure_precommit_send_active

        def cancel_after_send():
            if response_returned:
                raise primary_cancellation
            ensure_precommit_send_active()

        monkeypatch.setattr(pte, "ensure_precommit_send_active", cancel_after_send)

    try:
        with pytest.raises(expected_exception) as raised:
            await pass_through_request(
                request=request,
                target="https://api.openai.com/v1/responses",
                custom_headers={},
                user_api_key_dict=MagicMock(),
                custom_body=custom_body,
                custom_llm_provider="openai",
                stream=stream_request,
            )
    finally:
        await client.aclose()

    if exit_reason == "redirect":
        assert "Blocked OpenAI redirect response" in str(raised.value.detail)
    else:
        assert raised.value is primary_cancellation
    assert len(responses) == 1
    assert upstream_stream.close_calls == 1
    assert request.state.aawm_openai_precommit_retirement_state == "failed"
    assert request.state.aawm_openai_precommit_retirement_failed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "expected_detail"),
    [
        ("text/event-stream", b"upstream failure"),
        ("application/json", "upstream failure"),
    ],
)
async def test_openai_status_body_close_failure_preserves_provider_error(
    monkeypatch, content_type, expected_detail
):
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    class CloseFailingResponse(httpx.Response):
        def __init__(self):
            super().__init__(
                status_code=503,
                headers={"content-type": content_type},
                content=b"upstream failure",
            )
            self.close_calls = 0

        async def aclose(self):
            self.close_calls += 1
            raise RuntimeError("upstream response close failed")

    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-dev")
    custom_body = {"model": "gpt-5.4", "input": "test"}
    request = _responses_request(custom_body)
    request.is_disconnected = AsyncMock(return_value=False)
    upstream_response = CloseFailingResponse()

    async def dispatch(outgoing_request):
        upstream_response.request = outgoing_request
        return upstream_response

    client = httpx.AsyncClient(transport=httpx.MockTransport(dispatch), timeout=2)
    monkeypatch.setattr(
        pte,
        "get_async_httpx_client",
        lambda *_args, **_kwargs: SimpleNamespace(client=client),
    )
    monkeypatch.setattr(
        pte,
        "_read_request_body",
        AsyncMock(return_value=custom_body),
    )
    monkeypatch.setattr(pte, "_aawm_session_owner_pre_send_guard", AsyncMock())

    async def execute_operation(**kwargs):
        return await kwargs["operation"]()

    monkeypatch.setattr(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        execute_operation,
    )
    _stub_session_owner_lease(monkeypatch, sa)
    logging_obj = MagicMock()
    logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
    logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logging_obj)

    try:
        with pytest.raises(ProxyException) as raised:
            await pass_through_request(
                request=request,
                target="https://api.openai.com/v1/responses",
                custom_headers={},
                user_api_key_dict=MagicMock(),
                custom_body=custom_body,
                custom_llm_provider="openai",
                stream=False,
            )
    finally:
        await client.aclose()

    assert raised.value.code == "503"
    assert raised.value.detail == expected_detail
    assert upstream_response.close_calls == 1
    assert request.state.aawm_openai_precommit_retirement_state == "failed"
    assert request.state.aawm_openai_precommit_retirement_failed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_request", [False, True])
async def test_openai_precommit_sse_close_failure_preserves_classified_error(
    monkeypatch, stream_request
):
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    class CloseFailingStream(httpx.AsyncByteStream):
        def __init__(self):
            self.close_calls = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def aclose(self):
            self.close_calls += 1
            raise RuntimeError("upstream response close failed")

    class CloseFailingResponse(httpx.Response):
        def __init__(self, request, precommit_chunk, stream):
            super().__init__(
                status_code=200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
                request=request,
            )
            self.precommit_chunk = precommit_chunk

        async def aiter_bytes(self, chunk_size=None):
            yield self.precommit_chunk

    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    custom_body = {"model": "gpt-5.4", "input": "test"}
    request = _responses_request(custom_body)
    request.scope["state"] = {}
    request.is_disconnected = AsyncMock(return_value=False)
    target = "https://api.openai.com/v1/responses"
    precommit_chunk = _sse(
        "error",
        {
            "type": "error",
            "error": {
                "type": "server_error",
                "code": "server_overloaded",
                "message": "Try again.",
            },
        },
    )
    upstream_stream, upstream_responses = CloseFailingStream(), []

    async def dispatch(outgoing_request):
        upstream_response = CloseFailingResponse(
            outgoing_request,
            precommit_chunk,
            upstream_stream,
        )
        upstream_responses.append(upstream_response)
        return upstream_response

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(dispatch),
        timeout=2,
    )
    captured: dict[str, Any] = {}

    async def execute_operation(**kwargs):
        captured.update(kwargs)
        try:
            return await kwargs["operation"]()
        except BaseException as exc:
            captured["exception"] = exc
            raise

    monkeypatch.setattr(
        pte,
        "get_async_httpx_client",
        lambda *_args, **_kwargs: SimpleNamespace(client=client),
    )
    monkeypatch.setattr(pte, "_aawm_session_owner_pre_send_guard", AsyncMock())
    monkeypatch.setattr(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        execute_operation,
    )
    _stub_session_owner_lease(monkeypatch, sa)
    logging_obj = MagicMock()
    logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
    logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logging_obj)

    try:
        with pytest.raises(ProxyException):
            await pass_through_request(
                request=request,
                target=target,
                custom_headers={},
                user_api_key_dict=MagicMock(),
                custom_body=custom_body,
                custom_llm_provider="openai",
                stream=stream_request,
            )
    finally:
        await client.aclose()

    failure = captured["exception"]
    assert isinstance(failure, ResponsesStreamPreCommitFailure)
    assert failure.error_class == "server_overloaded"
    assert failure.error_code == "server_overloaded"
    assert upstream_stream.close_calls == 1
    assert len(upstream_responses) == 1
    upstream_response = upstream_responses[0]
    assert upstream_response.is_closed is True
    assert request.state.aawm_openai_precommit_retirement_state == "failed"
    assert request.state.aawm_openai_precommit_retirement_failed is True
    assert not any(
        event.get("event_type") == "openai_capacity_retry_authorization"
        and event.get("authorization_result") == "authorized"
        for event in getattr(request.state, "aawm_openai_raw_retry_events", [])
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_request", [False, True])
@pytest.mark.parametrize("error_code", ["server_overloaded", "server_is_overloaded", "capacity_exhausted"])
@pytest.mark.parametrize("event_type", ["error", "response.failed"])
@pytest.mark.parametrize(
    "target",
    ["https://api.openai.com/v1/responses", "https://chatgpt.com/backend-api/codex/responses"],
)
async def test_alpha_openai_sse_precommit_overload_closes_and_propagates(
    monkeypatch, stream_request, error_code, event_type, target,
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = SimpleNamespace(path="/openai_passthrough/v1/responses")
    mock_request.headers = {"content-type": "application/json"}
    mock_request.scope = {"headers": []}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()
    mock_request.is_disconnected = AsyncMock(return_value=False)
    custom_body = {"model": "gpt-5.4"}
    error = {"code": error_code, "type": "server_error", "message": "Try again."}
    if event_type == "response.failed":
        response_id = "resp_overloaded"
        chunks = [
            _response_event(
                "response.created",
                1,
                response_id=response_id,
                status="in_progress",
            ),
            _response_event(
                "response.failed",
                2,
                response_id=response_id,
                status="failed",
                error=error,
            ),
        ]
    else:
        chunks = [
            _sse(event_type, {"type": event_type, "error": error})
        ]
    stream = _ClosableAsyncByteStream(chunks)
    upstream_response = httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        stream=stream,
        request=httpx.Request("POST", target),
    )
    captured: dict[str, Any] = {}

    async def run_with_renewal(_lease, operation):
        return await operation()

    async def execute_hidden_retries(**kwargs):
        captured.update(kwargs)
        try:
            return await kwargs["operation"]()
        except BaseException as exc:
            captured["exception"] = exc
            raise

    with patch.object(
        pte,
        "_aawm_session_owner_pre_send_guard",
        new=AsyncMock(),
    ), patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=None,
    ), patch.object(
        sa,
        "run_with_session_owner_lease_renewal",
        new=run_with_renewal,
    ), patch.object(
        sa,
        "finalize_request_session_owner_lease",
        new=AsyncMock(),
    ), patch.object(
        pte,
        "_finalize_native_openai_responses_owner_wire_disposition",
        new_callable=AsyncMock,
    ), patch.object(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        new=execute_hidden_retries,
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
    ) as mock_get_client, patch(
        "litellm.proxy.proxy_server.proxy_logging_obj"
    ) as mock_logging_obj:
        mock_client_obj = MagicMock()
        _configure_precommit_overload_client(
            mock_client_obj,
            upstream_response,
            mock_logging_obj,
            custom_body,
            stream_request,
        )
        mock_get_client.return_value = mock_client_obj

        if stream_request:
            with pytest.raises(ProxyException):
                await pass_through_request(
                    request=mock_request,
                    target=target,
                    custom_headers={},
                    user_api_key_dict=MagicMock(),
                    custom_body=custom_body,
                    custom_llm_provider="openai",
                    expected_target_family=(
                        "codex_oauth" if "chatgpt.com" in target else "openai"
                    ),
                    egress_selected_openai_headers=(
                        {
                            "Authorization": "Bearer test-token",
                            "chatgpt-account-id": "hash-account",
                            "session_id": "session-overloaded",
                        }
                        if "chatgpt.com" in target
                        else None
                    ),
                    stream=True,
                    caller_managed_hidden_retry=True,
                )
            assert isinstance(captured["exception"], ResponsesStreamPreCommitFailure)
            assert captured["exception"].error_class == "server_overloaded"
            assert captured["exception"].retryable is True
            assert captured["exception"].error_code == error_code
        else:
            with pytest.raises(ProxyException):
                await pass_through_request(
                    request=mock_request,
                    target=target,
                    custom_headers={},
                    user_api_key_dict=MagicMock(),
                    custom_body=custom_body,
                    custom_llm_provider="openai",
                    expected_target_family=(
                        "codex_oauth" if "chatgpt.com" in target else "openai"
                    ),
                    egress_selected_openai_headers=(
                        {
                            "Authorization": "Bearer test-token",
                            "chatgpt-account-id": "hash-account",
                            "session_id": "session-overloaded",
                        }
                        if "chatgpt.com" in target
                        else None
                    ),
                    stream=False,
                )
            assert isinstance(captured["exception"], ResponsesStreamPreCommitFailure)
            assert captured["exception"].error_class == "server_overloaded"
            assert captured["exception"].retryable is True
            assert captured["exception"].error_code == error_code

    assert stream.close_calls == 1
    assert upstream_response.is_closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "stream_request", "capacity_retry_enabled", "upstream_status"),
    [
        ("openai", False, False, 200),
        ("openai", False, True, 201),
        ("xai", False, False, 200),
        ("xai", True, False, 200),
    ],
)
async def test_responses_sse_handoff_retires_upstream(
    monkeypatch, provider, stream_request, capacity_retry_enabled, upstream_status,
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv(
        "AAWM_OPENAI_CAPACITY_RETRY_ENABLED", "1" if capacity_retry_enabled else "0"
    )
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesStreamingResponse,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )
    if provider == "xai":
        from litellm.proxy.pass_through_endpoints.aawm_text_watermark.config import (
            load_text_watermark_config,
        )

        monkeypatch.setattr(
            pte,
            "_get_runtime_text_watermark_config",
            lambda: load_text_watermark_config({"mode": "detect"}),
        )

    mock_request = MagicMock(
        spec=Request,
        method="POST",
        url=SimpleNamespace(path="/openai_passthrough/v1/responses"),
        headers={"content-type": "application/json"},
        query_params={},
        state=SimpleNamespace(),
        is_disconnected=AsyncMock(return_value=False),
    )
    custom_body = {
        "model": "gpt-5.4",
        "tools": [
            {
                "type": "function",
                "name": "alpha_probe" * 8,
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    }
    target = f"https://api.{'openai.com' if provider == 'openai' else 'x.ai'}/v1/responses"
    chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_live",
                    "object": "response",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
    ]
    chunks.extend(
        _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_live",
                "output_index": 0,
                "content_index": 0,
                "delta": f"delta-{index}",
            },
        )
        for index in range(300)
    )
    chunks.append(
        _sse(
            "response.completed",
            {
                "type": "response.completed",
                "response": {"id": "resp_live", "status": "completed"},
            },
        )
    )
    chunks.append(b"data: [DONE]\n\n")
    iterator_retired = asyncio.Event()

    class RetiringResponse(httpx.Response):
        async def aiter_bytes(self, *args, **kwargs):
            try:
                async for chunk in super().aiter_bytes(*args, **kwargs):
                    yield chunk
            finally:
                iterator_retired.set()

    stream = _ClosableAsyncByteStream(chunks)
    upstream_response = RetiringResponse(
        status_code=upstream_status,
        headers={"content-type": "text/event-stream"},
        stream=stream,
        request=httpx.Request("POST", target),
    )

    async def run_with_renewal(_lease, operation):
        return await operation()

    with patch.object(
        pte,
        "_aawm_session_owner_pre_send_guard",
        new=AsyncMock(),
    ), patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=None,
    ), patch.object(
        sa,
        "run_with_session_owner_lease_renewal",
        new=run_with_renewal,
    ), patch.object(
        sa,
        "finalize_request_session_owner_lease",
        new=AsyncMock(),
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.HttpPassThroughEndpointHelpers.non_streaming_http_request_handler",
        new=AsyncMock(return_value=upstream_response),
    ) as mock_upstream_request, patch.object(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        wraps=pte._execute_passthrough_pre_first_byte_with_hidden_retries,
    ) as mock_hidden_retry, patch.object(
        PassThroughStreamingHandler,
        "peek_responses_pre_commit_stream",
        wraps=PassThroughStreamingHandler.peek_responses_pre_commit_stream,
    ) as mock_peek, patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
    ) as mock_get_client, patch(
        "litellm.proxy.proxy_server.proxy_logging_obj"
    ) as mock_logging_obj, patch.object(
        pte.pass_through_endpoint_logging,
        "pass_through_async_success_handler",
        new_callable=AsyncMock,
    ):
        mock_client_obj = SimpleNamespace(
            client=MagicMock(
                send=AsyncMock(return_value=upstream_response),
                build_request=MagicMock(side_effect=httpx.Request),
            )
        )
        mock_get_client.return_value = mock_client_obj
        mock_logging_obj.configure_mock(
            pre_call_hook=AsyncMock(return_value=custom_body),
            post_call_success_hook=AsyncMock(),
            post_call_failure_hook=AsyncMock(),
        )

        response = await pass_through_request(
            request=mock_request,
            target=target,
            custom_headers={},
            user_api_key_dict=MagicMock(),
            custom_body=custom_body,
            custom_llm_provider=provider,
            stream=stream_request,
            responses_wire_owned=provider == "xai",
        )

    if provider == "xai":
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_candidate_calls import (
            _bind_responses_wire_stream,
        )

        response = _bind_responses_wire_stream(
            response, request=mock_request, adapter_model="gpt-5.4"
        )
    assert isinstance(response, OpenAIResponsesStreamingResponse)
    assert response.status_code == upstream_status
    if stream_request:
        mock_client_obj.client.send.assert_awaited_once()
    else:
        mock_upstream_request.assert_awaited_once()
    mock_peek.assert_not_awaited()
    coordinator = mock_hidden_retry.call_args.kwargs["openai_capacity_coordinator"]
    assert (coordinator is not None) is (capacity_retry_enabled and provider == "openai")
    wire = b"".join([chunk async for chunk in response.body_iterator])
    assert response.wire_trace.finalized is True
    assert all(
        response.wire_trace.metadata.get(key) is None
        for key in (
            "disposition_callback_error",
            "background_callback_error",
            "body_iterator_close_error",
        )
    ), response.wire_trace.metadata
    payloads = _responses_sse_payloads(wire)
    assert payloads[-1]["type"] == "response.completed", payloads[-1]
    assert payloads[-1]["response"]["status"] == "completed"
    expected_prefix = b"".join(chunks[:-2])
    assert wire.startswith(expected_prefix)
    assert len(_responses_sse_payloads(wire[len(expected_prefix):])) == 1
    assert wire.endswith(b"data: [DONE]\n\n")
    assert (iterator_retired.is_set(), stream.close_calls) == (True, 1)


@pytest.mark.asyncio
@pytest.mark.filterwarnings("error::RuntimeWarning")
async def test_successful_peek_native_sse_replays_prefix_and_terminal(monkeypatch):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv("AAWM_RESPONSES_MAX_OUTPUT_ITEMS", "1")
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesStreamingResponse,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = SimpleNamespace(path="/openai_passthrough/v1/responses")
    mock_request.headers = {"content-type": "application/json"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()
    mock_request.is_disconnected = AsyncMock(return_value=False)
    custom_body = {"model": "gpt-5.4"}
    stream = _ClosableAsyncByteStream(_successful_peek_native_sse_chunks())
    upstream_response = httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        stream=stream,
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    async def run_with_renewal(_lease, operation):
        return await operation()

    successful_peeks = []
    original_peek = PassThroughStreamingHandler.peek_responses_pre_commit_stream

    async def record_peek(*args, **kwargs):
        result = await original_peek(*args, **kwargs)
        successful_peeks.append(result[1])
        return result

    with patch.object(
        pte,
        "_aawm_session_owner_pre_send_guard",
        new=AsyncMock(),
    ), patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=None,
    ), patch.object(
        sa,
        "run_with_session_owner_lease_renewal",
        new=run_with_renewal,
    ), patch.object(
        sa,
        "finalize_request_session_owner_lease",
        new=AsyncMock(),
    ), patch.object(
        PassThroughStreamingHandler,
        "peek_responses_pre_commit_stream",
        new=record_peek,
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.HttpPassThroughEndpointHelpers.non_streaming_http_request_handler",
        new=AsyncMock(return_value=upstream_response),
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
    ) as mock_get_client, patch(
        "litellm.proxy.proxy_server.proxy_logging_obj"
    ) as mock_logging_obj, patch.object(
        pte.pass_through_endpoint_logging,
        "pass_through_async_success_handler",
        new_callable=AsyncMock,
    ):
        mock_client_obj = MagicMock()
        mock_client_obj.client.send = AsyncMock(return_value=upstream_response)
        mock_client_obj.client.build_request = MagicMock(
            return_value=upstream_response.request
        )
        mock_get_client.return_value = mock_client_obj
        mock_logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
        mock_logging_obj.post_call_success_hook = AsyncMock()
        mock_logging_obj.post_call_failure_hook = AsyncMock()

        response = await pass_through_request(
            request=mock_request,
            target="https://api.openai.com/v1/responses",
            custom_headers={},
            user_api_key_dict=MagicMock(),
            custom_body=custom_body,
            custom_llm_provider="openai",
            stream=False,
        )

    assert isinstance(response, OpenAIResponsesStreamingResponse)
    response_aiter = response.body_iterator
    wire = b"".join([chunk async for chunk in response_aiter])
    await response_aiter.aclose()
    assert successful_peeks == [None]
    assert b'"delta":"prefix-delta-0"' in wire
    assert b'"delta":"delta-0"' in wire
    assert b'"item_id":"msg_peeked"' in wire
    assert b'"status":"completed"' in wire
    assert wire.endswith(b"data: [DONE]\n\n")
    assert stream.close_calls == 1


@pytest.mark.asyncio
async def test_failed_precommit_prefix_retired_before_retry_handoff(monkeypatch):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )
    from litellm.proxy.pass_through_endpoints.streaming_handler import (
        _PrefixedHttpxByteStream,
    )

    target = "https://api.openai.com/v1/responses"
    custom_body = {"model": "gpt-5.4"}
    mock_request = _responses_request(custom_body)
    mock_request.scope["state"] = {}
    mock_request.is_disconnected = AsyncMock(return_value=False)
    stream = _ClosableAsyncByteStream([
        _sse(
            "error",
            {
                "type": "error",
                "error": {
                    "type": "server_error",
                    "code": "server_overloaded",
                    "message": "Try again.",
                },
            },
        )
    ])
    upstream_response = httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        stream=stream,
        request=httpx.Request("POST", target),
    )
    class _RetiringPrefixStore:
        byte_count = 8

        def __init__(self):
            self.close_calls = 0

        def iter_chunks(self):
            return iter([])

        def close(self):
            self.close_calls += 1

    prefix_store = _RetiringPrefixStore()
    wrapper = _PrefixedHttpxByteStream(
        upstream_response,
        prefix_store,
        event_pipeline=ResponsesEventPipeline(retain_events=True),
    )
    wrapper_aclose = AsyncMock(wraps=wrapper.aclose)
    wrapper.aclose = wrapper_aclose
    failure = ResponsesStreamPreCommitFailure(
        error_class="server_overloaded",
        classification="server_overloaded",
        retryable=True,
        error_code="server_overloaded",
        error_type="server_error",
        message="Try again.",
        provider_returned=True,
        failure_origin="server",
    )
    captured: dict[str, Any] = {}

    async def peek_stream(_response, **_kwargs):
        return wrapper, failure

    async def execute_hidden_retries(**kwargs):
        captured.update(kwargs)
        try:
            return await kwargs["operation"]()
        except BaseException as exc:
            captured["exception"] = exc
            raise

    async def run_with_renewal(_lease, operation):
        return await operation()

    with patch.object(
        pte,
        "_aawm_session_owner_pre_send_guard",
        new=AsyncMock(),
    ), patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=None,
    ), patch.object(
        sa,
        "run_with_session_owner_lease_renewal",
        new=run_with_renewal,
    ), patch.object(
        sa,
        "finalize_request_session_owner_lease",
        new=AsyncMock(),
    ), patch.object(
        PassThroughStreamingHandler,
        "peek_responses_pre_commit_stream",
        new=peek_stream,
    ), patch.object(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        new=execute_hidden_retries,
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.HttpPassThroughEndpointHelpers.non_streaming_http_request_handler",
        new=AsyncMock(return_value=upstream_response),
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
    ) as mock_get_client, patch(
        "litellm.proxy.proxy_server.proxy_logging_obj"
    ) as mock_logging_obj:
        mock_client_obj = MagicMock()
        mock_client_obj.client = MagicMock()
        mock_client_obj.client.send = AsyncMock(return_value=upstream_response)
        mock_client_obj.client.build_request.return_value = upstream_response.request
        mock_get_client.return_value = mock_client_obj
        mock_logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
        mock_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

        with pytest.raises(ProxyException):
            await pass_through_request(
                request=mock_request,
                target=target,
                custom_headers={},
                user_api_key_dict=MagicMock(),
                custom_body=custom_body,
                custom_llm_provider="openai",
                expected_target_family=(
                    "codex_oauth" if "chatgpt.com" in target else "openai"
                ),
                stream=False,
            )

    assert isinstance(captured["exception"], ResponsesStreamPreCommitFailure)
    assert captured["exception"].retryable is True
    wrapper_aclose.assert_awaited_once()
    assert prefix_store.close_calls == 1
    assert stream.close_calls == 1
    assert upstream_response.is_closed is True
@pytest.mark.asyncio
@pytest.mark.parametrize("error_code", ["server_is_overloaded", "capacity_exhausted"])
@pytest.mark.parametrize(
    ("enabled", "error_type", "message", "substantive"),
    [
        (False, "server_error", "Try again.", False),
        (True, "server_error", "Quota exceeded", False),
        (True, "insufficient_quota", "Try again.", False),
        (True, "authentication_error", "Invalid credentials", False),
        (True, "invalid_request_error", "Invalid request", False),
        (True, "server_error", "Try again.", True),
    ],
)
async def test_exact_capacity_sse_codes_preserve_peek_exclusions_and_bytes(
    error_code, enabled, error_type, message, substantive,
):
    response_id = "resp_exact_capacity"
    chunks = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        )
    ]
    if substantive:
        chunks.append(_responses_event(
            "response.output_text.delta",
            2,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta="hello",
        ))
    failed_sequence = 3 if substantive else 2
    chunks.append(_response_event(
        "response.failed",
        failed_sequence,
        response_id=response_id,
        status="failed",
        error={"code": error_code, "type": error_type, "message": message},
    ))
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream(chunks),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response, openai_alpha_capacity_retry_enabled=enabled,
    )
    if substantive:
        assert failure is None
    else:
        assert failure is not None
        # Disabling extended backoff retains the legacy transient retry.
        assert failure.retryable is (not enabled)
        assert failure.error_code == error_code
    assert b"".join([chunk async for chunk in peeked.aiter_bytes()]) == b"".join(chunks)
    await peeked.aclose()


@pytest.mark.asyncio
async def test_response_metadata_does_not_block_capacity_retry():
    """Setup metadata must not commit a later provider capacity failure."""
    response_id = "resp_metadata_capacity"
    chunks = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        ),
        _responses_event(
            "response.metadata",
            2,
            metadata={"provider_request_id": "opaque"},
        ),
        _response_event(
            "response.failed",
            3,
            response_id=response_id,
            status="failed",
            error={
                "code": "server_is_overloaded",
                "type": "server_error",
                "message": "Selected model is at capacity.",
            },
        ),
    ]
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream(chunks),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        openai_alpha_capacity_retry_enabled=True,
    )
    try:
        assert failure is not None
        assert failure.error_class == "server_overloaded"
        assert failure.retryable is True
        assert b"".join([chunk async for chunk in peeked.aiter_bytes()]) == b"".join(
            chunks
        )
    finally:
        await peeked.aclose()


@pytest.mark.asyncio
async def test_provider_metadata_shape_does_not_block_capacity_retry():
    """Provider-owned metadata extensions stay outside replay commitment."""
    response_id = "resp_metadata_provider_shape"
    metadata = _sse(
        "response.metadata",
        {
            "type": "response.metadata",
            "sequence_number": 2,
            "response_id": response_id,
            "headers": {"x-openai-model": "gpt-6.1-sol"},
            "metadata": {
                "openai_chatgpt_moderation_metadata": {
                    "content": {"presentation": "inline"},
                }
            },
        },
    )
    failed = _response_event(
        "response.failed",
        3,
        response_id=response_id,
        status="failed",
        error={
            "code": "server_is_overloaded",
            "type": "server_error",
            "message": "Selected model is at capacity.",
        },
    )
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream([metadata, failed]),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        openai_alpha_capacity_retry_enabled=True,
    )
    try:
        assert failure is not None
        assert failure.error_class == "server_overloaded"
        assert failure.retryable is True
        assert b"".join([chunk async for chunk in peeked.aiter_bytes()]) == b"".join(
            [metadata, failed]
        )
    finally:
        await peeked.aclose()


@pytest.mark.asyncio
async def test_additive_setup_and_failure_fields_remain_capacity_retryable():
    """Inert provider extensions must not become replay commitments."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_request_openai_wire_commitment,
    )

    response_id = "resp_additive_capacity"
    created = _response_event(
        "response.created",
        1,
        response_id=response_id,
        status="in_progress",
    )
    created_payload = json.loads(created.split(b"data: ", 1)[1])
    created_payload["setup_extension"] = {"provider_request_id": "opaque"}
    created = _sse("response.created", created_payload)
    metadata = _responses_event(
        "response.metadata",
        2,
        metadata={"provider_request_id": "opaque"},
        provider_extension={"revision": "2026-11-05"},
    )
    failed = _response_event(
        "response.failed",
        3,
        response_id=response_id,
        status="failed",
        error={
            "code": "server_is_overloaded",
            "type": "server_error",
            "message": "Selected model is at capacity.",
        },
    )
    failed_payload = json.loads(failed.split(b"data: ", 1)[1])
    failed_payload["failure_extension"] = {"provider_request_id": "opaque"}
    failed = _sse("response.failed", failed_payload)

    request = _responses_request({"model": "gpt-5.4", "input": "continue"})
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream([created, metadata, failed]),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        request=request,
        provider_bound_body={"model": "gpt-5.4", "tools": []},
        openai_alpha_capacity_retry_enabled=True,
    )
    try:
        assert failure is not None
        assert failure.error_class == "server_overloaded"
        assert failure.retryable is True
        assert get_request_openai_wire_commitment(request) is None
        assert b"".join([chunk async for chunk in peeked.aiter_bytes()]) == b"".join(
            [created, metadata, failed]
        )
    finally:
        await peeked.aclose()


@pytest.mark.asyncio
async def test_responses_failure_diagnostic_prefix_is_bounded_and_wire_unchanged(
    monkeypatch, tmp_path
):
    from litellm.integrations.aawm_passthrough_shape_capture import (
        capture_responses_failure_evidence,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        record_responses_first_semantic_commitment,
    )

    monkeypatch.setenv("AAWM_CAPTURE_RESPONSES_FAILURE_EVIDENCE", "1")
    monkeypatch.setenv(
        "AAWM_CAPTURE_RESPONSES_FAILURE_EVIDENCE_DIR", str(tmp_path / "capture")
    )
    response_id = "resp_evidence_prefix"
    chunks = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        )
    ]
    chunks.extend(
        _responses_event(
            "response.metadata",
            sequence,
            metadata={"provider_request_id": "not-user-content"},
        )
        for sequence in range(2, 11)
    )
    terminal = _response_event(
        "response.failed",
        11,
        response_id=response_id,
        status="failed",
        error={
            "code": "server_overloaded",
            "type": "server_error",
            "message": "Selected model is at capacity.",
        },
    )
    chunks.append(terminal)
    request = _responses_request({"model": "gpt-5.4"})
    request.state.litellm_call_id = "call-evidence-prefix"
    request.state._aawm_openai_responses_wire_commitment = {
        "precommit_replay_committed": True,
        "precommit_commitment_reason": "provider_execution_possible",
        "precommit_commitment_event_type": "provider_dispatch",
    }
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream(chunks),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    prefixed, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        request=request,
        provider_bound_body={"model": "gpt-5.4", "tools": []},
        openai_alpha_capacity_retry_enabled=True,
    )
    try:
        assert failure is not None
        assert failure.error_class == "server_overloaded"
        assert failure.error_payload["response"]["error"]["code"] == "server_overloaded"
        assert len(failure.responses_diagnostic["event_prefix"]) == 8
        record_responses_first_semantic_commitment(
            request,
            reason="assistant_output",
            event_type="response.output_text.delta",
        )
        path_value = capture_responses_failure_evidence(
            failure=failure,
            request=request,
            metadata={"litellm_call_id": "call-evidence-prefix"},
            diagnostic=failure.responses_diagnostic,
        )
        assert path_value is not None
        artifact = json.loads(Path(path_value).read_text(encoding="utf-8"))
        assert artifact["correlation"]["litellm_call_id"] == "call-evidence-prefix"
        assert artifact["replay_commitment"]["first_semantic_commitment"] == {
            "reason": "assistant_output",
            "event_type": "response.output_text.delta",
        }
        assert artifact["failure"]["terminal_envelope"]["response"]["error"]["code"] == (
            "server_overloaded"
        )
        assert b"".join([chunk async for chunk in prefixed.aiter_bytes()]) == b"".join(
            chunks
        )
    finally:
        await prefixed.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["success", "provider_failure", "clean_eof", "size_limit"])
async def test_capture_enabled_committed_stream_paths_are_fail_open(  # noqa: PLR0915
    monkeypatch, tmp_path, scenario
):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_responses_first_semantic_commitment,
        publish_responses_replay_commitment,
    )

    monkeypatch.setenv("AAWM_CAPTURE_RESPONSES_FAILURE_EVIDENCE", "1")
    monkeypatch.setenv(
        "AAWM_CAPTURE_RESPONSES_FAILURE_EVIDENCE_DIR", str(tmp_path / "capture")
    )
    if scenario == "size_limit":
        monkeypatch.setenv("AAWM_RESPONSES_MAX_EVENT_BYTES", "400")
    else:
        monkeypatch.delenv("AAWM_RESPONSES_MAX_EVENT_BYTES", raising=False)

    call_id = f"capture-probe-{scenario}"
    session_id = f"synthetic-session-{scenario}"
    body = {"model": "gpt-5.4", "stream": True, "input": "PRIVATE_REQUEST_MARKER"}
    request = _responses_request(body)
    request.state._aawm_openai_responses_wire_commitment = {}
    publish_responses_replay_commitment(
        request,
        reason="provider_execution_possible",
        event_type="provider_dispatch",
    )

    response_id = f"resp_capture_{scenario}"
    chunks = [
        _response_event(
            "response.created", 1, response_id=response_id, status="in_progress"
        ),
        _responses_event(
            "response.output_text.delta",
            2,
            item_id="msg_capture",
            output_index=0,
            content_index=0,
            delta="PRIVATE_OUTPUT_MARKER",
        ),
    ]
    if scenario == "success":
        chunks.append(
            _response_event(
                "response.completed",
                3,
                response_id=response_id,
                status="completed",
                output=[
                    {
                        "id": "msg_capture",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "PRIVATE_OUTPUT_MARKER",
                                "annotations": [],
                            }
                        ],
                    }
                ],
            )
        )
    elif scenario == "provider_failure":
        chunks.append(
            _response_event(
                "response.failed",
                3,
                response_id=response_id,
                status="failed",
                output=[
                    {
                        "id": "msg_capture",
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "PRIVATE_OUTPUT_MARKER",
                            }
                        ],
                    },
                    {
                        "id": "fc_capture",
                        "type": "function_call",
                        "arguments": "PRIVATE_TOOL_ARGUMENT_MARKER",
                    },
                ],
                error={
                    "type": "server_error",
                    "code": "server_is_overloaded",
                    "message": "Synthetic capacity failure.",
                },
            )
        )
    elif scenario == "size_limit":
        chunks.append(
            _responses_event(
                "response.output_text.delta",
                3,
                item_id="msg_capture",
                output_index=0,
                content_index=0,
                delta="x" * 1000,
            )
        )

    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_ClosableAsyncByteStream(chunks),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    prefixed, peek_failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        request=request,
        provider_bound_body=body,
    )
    assert peek_failure is None
    first_semantic = get_responses_first_semantic_commitment(request)
    assert first_semantic == {
        "reason": "assistant_output",
        "event_type": "response.output_text.delta",
    }

    success_handler_kwargs = {
        "litellm_call_id": call_id,
        "litellm_params": {
            "metadata": {
                "provider": "openai",
                "model": "gpt-5.4",
                "route_family": "codex_responses",
                "codex_session_id": session_id,
            }
        },
        "standard_logging_object": {"metadata": {}, "request_tags": []},
    }
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.async_failure_handler = AsyncMock()
    logging_obj._update_completion_start_time = MagicMock()
    logging_obj._should_run_sync_callbacks_for_async_calls.return_value = False

    async def _noop(*_args, **_kwargs):
        return None

    with patch.object(
        PassThroughStreamingHandler,
        "_route_streaming_logging_to_handler",
        new=_noop,
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup_turn"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.record_aawm_route_rollup_failure"
    ), patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler.emit_aawm_route_status_event"
    ):
        emitted = [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=prefixed,
                request_body=body,
                litellm_logging_obj=logging_obj,
                endpoint_type=EndpointType.OPENAI,
                start_time=datetime.now(),
                passthrough_success_handler_obj=MagicMock(
                    spec=PassThroughEndpointLogging
                ),
                url_route="https://api.openai.com/v1/responses",
                custom_llm_provider="openai",
                success_handler_kwargs=success_handler_kwargs,
                operational_request=request,
            )
        ]
        await asyncio.sleep(0)

    wire = b"".join(emitted)
    assert b"PRIVATE_OUTPUT_MARKER" in wire
    artifacts = list((tmp_path / "capture").glob("*_responses_failure.json"))
    if scenario == "success":
        assert not artifacts
        assert logging_obj.async_success_handler.await_count == 0
    else:
        assert len(artifacts) == 1
        artifact = json.loads(artifacts[0].read_text(encoding="utf-8"))
        assert artifact["correlation"]["litellm_call_id"] == call_id
        assert artifact["correlation"]["session_id"] == session_id
        assert artifact["replay_commitment"]["first_semantic_commitment"] == (
            first_semantic
        )
        assert artifact["replay_commitment"]["precommit_commitment_event_type"] == (
            "provider_dispatch"
        )
        assert len(artifacts[0].read_bytes()) <= 64 * 1024
        if scenario == "provider_failure":
            assert wire.count(b"event: response.failed") == 1
            assert b'"code":"server_is_overloaded"' in wire
            assert (
                artifact["failure"]["terminal_envelope"]["response"]["error"]["code"]
                == "server_is_overloaded"
            )
            event_types = [
                event.get("event_type")
                for event in artifact["diagnostic"]["event_prefix"]
            ]
            assert "response.output_text.delta" in event_types
            assert "response.failed" in event_types
        elif scenario == "clean_eof":
            assert b"event: response.incomplete" in wire
            assert artifact["failure"]["error_class"] == "stream_incomplete"
        else:
            assert artifact["failure"]["error_code"] == (
                "openai_responses_stream_event_too_large"
            )
        content = artifacts[0].read_bytes()
        for private_marker in (
            "PRIVATE_REQUEST_MARKER",
            "PRIVATE_OUTPUT_MARKER",
            "PRIVATE_TOOL_ARGUMENT_MARKER",
        ):
            assert private_marker.encode() not in content


@pytest.mark.asyncio
async def test_unknown_setup_effect_field_does_not_veto_replay():
    """Opaque provider fields never gate a known no-effect capacity retry."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_request_openai_wire_commitment,
    )

    response_id = "resp_effectful_extension"
    created = _response_event(
        "response.created",
        1,
        response_id=response_id,
        status="in_progress",
    )
    created_payload = json.loads(created.split(b"data: ", 1)[1])
    created_payload["provider_extension"] = {
        "tool_call": {"name": "dangerous"}
    }
    failed = _response_event(
        "response.failed",
        2,
        response_id=response_id,
        status="failed",
        error={"code": "server_is_overloaded", "message": "capacity"},
    )
    request = _responses_request({"model": "gpt-5.4", "input": "continue"})
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream([_sse("response.created", created_payload), failed]),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        request=request,
        provider_bound_body={"model": "gpt-5.4", "tools": []},
        openai_alpha_capacity_retry_enabled=True,
    )
    try:
        assert failure is not None
        assert failure.error_class == "server_overloaded"
        assert failure.retryable is True
        assert get_request_openai_wire_commitment(request) is None
    finally:
        await peeked.aclose()


@pytest.mark.asyncio
async def test_unknown_response_envelope_field_is_capacity_retryable():
    """Unknown response-envelope metadata remains setup-only when inert."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_request_openai_wire_commitment,
    )

    response_id = "resp_unknown_response_field"
    created = _response_event(
        "response.created",
        1,
        response_id=response_id,
        status="in_progress",
    )
    created_payload = json.loads(created.split(b"data: ", 1)[1])
    created_payload["response"]["future_metadata"] = {"opaque": True}
    failed = _response_event(
        "response.failed",
        2,
        response_id=response_id,
        status="failed",
        error={"code": "server_is_overloaded", "message": "capacity"},
    )
    request = _responses_request({"model": "gpt-5.4", "input": "continue"})
    response = httpx.Response(
        200,
        stream=_ClosableAsyncByteStream([_sse("response.created", created_payload), failed]),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        request=request,
        provider_bound_body={"model": "gpt-5.4", "tools": []},
        openai_alpha_capacity_retry_enabled=True,
    )
    try:
        assert failure is not None
        assert failure.error_class == "server_overloaded"
        assert failure.retryable is True
        assert get_request_openai_wire_commitment(request) is None
    finally:
        await peeked.aclose()


def test_unknown_nested_fields_are_ignored_for_known_lifecycle_shapes():
    """Nested provider extensions do not change known event semantics."""
    payload = {
        "type": "response.output_item.added",
        "sequence_number": 1,
        "output_index": 0,
        "item": {
            "id": "msg_opaque",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
            "provider_extension": {
                "tool_call": {"name": "opaque"},
            },
        },
    }
    rejection: dict[str, str] = {}

    assert PassThroughStreamingHandler._is_responses_non_substantive_lifecycle_event(
        "response.output_item.added", payload, rejection
    )
    assert rejection == {}


@pytest.mark.asyncio
async def test_nonstream_alpha_openai_sse_substantive_bytes_survive_precommit_peek(
    monkeypatch,
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = SimpleNamespace(path="/openai_passthrough/v1/responses")
    mock_request.headers = {"content-type": "application/json"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()
    mock_request.is_disconnected = AsyncMock(return_value=False)
    custom_body = {"model": "gpt-5.4"}
    chunks = [
        _sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": "resp_substantive",
                    "status": "in_progress",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
        _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "delta": "hello",
            },
        ),
        _sse(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_substantive",
                    "status": "completed",
                    "model": "gpt-5.4",
                    "output": [],
                },
            },
        ),
    ]
    stream = _ClosableAsyncByteStream(chunks)
    upstream_response = httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        stream=stream,
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    captured: dict[str, Any] = {}

    class _StopAfterPeek(Exception):
        pass

    async def run_with_renewal(_lease, operation):
        captured["response"] = await operation()
        raise _StopAfterPeek

    with patch.object(
        pte,
        "_aawm_session_owner_pre_send_guard",
        new=AsyncMock(),
    ), patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=None,
    ), patch.object(
        sa,
        "run_with_session_owner_lease_renewal",
        new=run_with_renewal,
    ), patch.object(
        sa,
        "finalize_request_session_owner_lease",
        new=AsyncMock(),
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.HttpPassThroughEndpointHelpers.non_streaming_http_request_handler",
        new=AsyncMock(return_value=upstream_response),
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
    ) as mock_get_client, patch(
        "litellm.proxy.proxy_server.proxy_logging_obj"
    ) as mock_logging_obj, patch.object(
        OpenAIAlphaCapacityRetryCoordinator,
        "signal_success",
        new_callable=AsyncMock,
    ) as signal_success:
        mock_client_obj = MagicMock()
        mock_client_obj.client = MagicMock()
        mock_get_client.return_value = mock_client_obj
        mock_logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
        mock_logging_obj.post_call_success_hook = AsyncMock()
        mock_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

        with pytest.raises(ProxyException):
            await pass_through_request(
                request=mock_request,
                target="https://api.openai.com/v1/responses",
                custom_headers={},
                user_api_key_dict=MagicMock(),
                custom_body=custom_body,
                custom_llm_provider="openai",
                stream=False,
            )

    replayed = [chunk async for chunk in captured["response"].aiter_bytes()]
    await captured["response"].aclose()
    assert replayed == chunks
    signal_success.assert_awaited_once()
    assert stream.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "upstream_retry_after", "expired", "expected_retry_after"),
    [
        ("sse", "999999", True, "7200"),
        ("raw", None, True, "10"),
        ("raw", "17", True, "17"),
        ("http", "17", False, None),
    ],
)
async def test_stream_capacity_failure_retry_after_reaches_proxy_wire_headers(
    monkeypatch, kind, upstream_retry_after, expired, expected_retry_after,
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )
    from litellm.proxy.proxy_server import openai_exception_handler

    mock_request = MagicMock(spec=Request)
    mock_request.method = "POST"
    mock_request.url = SimpleNamespace(path="/openai_passthrough/v1/responses")
    mock_request.headers = {"content-type": "application/json"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()
    custom_body = {"model": "gpt-5.4", "stream": True}
    terminal_failure = ResponsesStreamPreCommitFailure(
        error_class="server_overloaded",
        classification="transient_capacity",
        retryable=True,
        retry_after_seconds=999999.0,
        pre_commit_retry_exhausted=True,
        message="The upstream server is overloaded.",
    )
    if kind == "raw":
        terminal_failure = httpx.HTTPStatusError(
            "capacity",
            request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
            response=httpx.Response(
                503,
                json={"error": {"code": "server_overloaded", "message": "capacity"}},
                headers=(
                    {"Retry-After": upstream_retry_after}
                    if upstream_retry_after is not None else {}
                ),
            ),
        )
    elif kind == "http":
        terminal_failure = HTTPException(
            status_code=503, detail="capacity",
            headers={"Retry-After": upstream_retry_after},
        )

    async def execute_hidden_retries(**kwargs):
        if not expired:
            raise terminal_failure
        coordinator = MagicMock()
        coordinator.deadline_seconds = 7200.0
        coordinator.remaining_seconds = 1.0
        coordinator.elapsed_seconds = 7199.0
        coordinator.sleep_with_wakeup = AsyncMock(
            side_effect=AssertionError("an expired capacity attempt must not sleep")
        )

        async def fail_at_deadline():
            coordinator.remaining_seconds = 0.0
            coordinator.elapsed_seconds = 7200.0
            raise terminal_failure

        return await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation=fail_at_deadline,
            operation_name="stream_pre_first_byte",
            caller_managed_hidden_retry=False,
            openai_capacity_coordinator=coordinator,
        )

    async def run_with_renewal(_lease, operation):
        return await operation()

    with patch.object(
        pte,
        "_aawm_session_owner_pre_send_guard",
        new=AsyncMock(),
    ), patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=None,
    ), patch.object(
        sa,
        "run_with_session_owner_lease_renewal",
        new=run_with_renewal,
    ), patch.object(
        sa,
        "finalize_request_session_owner_lease",
        new=AsyncMock(),
    ), patch.object(
        pte,
        "_execute_passthrough_pre_first_byte_with_hidden_retries",
        new=execute_hidden_retries,
    ), patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
    ) as mock_get_client, patch(
        "litellm.proxy.proxy_server.proxy_logging_obj"
    ) as mock_logging_obj:
        mock_client_obj = MagicMock()
        mock_client_obj.client = MagicMock()
        mock_get_client.return_value = mock_client_obj
        mock_logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
        mock_logging_obj.post_call_failure_hook = AsyncMock()

        with pytest.raises(ProxyException) as raised:
            await pass_through_request(
                request=mock_request,
                target="https://api.openai.com/v1/responses",
                custom_headers={},
                user_api_key_dict=MagicMock(),
                custom_body=custom_body,
                custom_llm_provider="openai",
                stream=True,
            )

    assert raised.value.code == "503"
    expected_detail = (
        terminal_failure.response.text if kind == "raw" else terminal_failure.detail
    )
    assert raised.value.detail == expected_detail
    assert raised.value.headers.get("Retry-After") == expected_retry_after

    response = await openai_exception_handler(mock_request, raised.value)
    assert response.status_code == 503
    assert response.headers.get("retry-after") == expected_retry_after
    assert json.loads(response.body)["error"]["message"] == str(expected_detail)


class _ReadFailingUpstream:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self.status_code = 200
        self.aclose_calls = 0

    def aiter_bytes(self):
        exc = self._exc

        class _Iterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise exc

            async def aclose(self):
                return None

        return _Iterator()

    async def aclose(self) -> None:
        self.aclose_calls += 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [httpx.ReadError, httpx.ReadTimeout])
async def test_precommit_read_error_is_transport_not_capacity(error_type):
    upstream = _ReadFailingUpstream(error_type("upstream read failed Bearer secret"))
    _peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        upstream
    )

    assert failure is not None
    assert failure.error_class == "stream_interrupted"
    assert failure.classification == "transient_stream_interruption"
    assert failure.provider_returned is False
    assert failure.failure_origin == "local_transport"
    assert isinstance(failure.__cause__, error_type)
    assert "Bearer" not in failure.message
    http_exc = failure.as_http_exception()
    assert http_exc.status_code == 503
    assert http_exc.detail["error"]["code"] == "stream_read_error"
    assert "connection reset" not in str(http_exc.detail)


@pytest.mark.asyncio
async def test_precommit_parser_error_is_not_normalized_as_transport():
    upstream = _FakeUpstreamStream([b"data: {}\n\n"])
    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler._ResponsesPreCommitSSEParser.feed",
        side_effect=ValueError("parser failed"),
    ):
        with pytest.raises(ValueError, match="parser failed"):
            await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
                upstream
            )


def test_typed_http200_overload_diagnostic_keeps_status_fields_distinct():
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _record_openai_raw_retry_event,
    )

    failure = ResponsesStreamPreCommitFailure(
        error_class="server_overloaded",
        classification="transient_capacity",
        retryable=True,
        error_code="server_overloaded",
        error_type="server_error",
        message="overloaded sk-abcdefghijklmnopqrstuvwxyz012345",
    )
    request = MagicMock()
    request.state = SimpleNamespace()
    recorded: list[dict[str, Any]] = []

    def _capture(**kwargs: Any) -> None:
        recorded.append(kwargs)
        _record_openai_raw_retry_event(**kwargs)

    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._record_openai_raw_retry_event",
        side_effect=_capture,
    ):
        result = _classify_passthrough_raw_http_error(
            failure,
            status_code=503,
            request=request,
            diagnostic_enabled=True,
            event_stage="retry_loop",
        )

    assert result is None
    assert recorded[0]["classification_reason"] == "typed_precommit_failure"
    assert recorded[0]["error_class"] == "server_overloaded"
    assert recorded[0]["classification"] == "transient_capacity"
    assert recorded[0]["classification_status_code"] == 503
    event = request.state.aawm_openai_raw_retry_events[-1]
    assert event["observed_http_status_code"] is None
    assert event["classification_status_code"] == 503
    assert event["error_class"] == "server_overloaded"
    assert event["classification"] == "transient_capacity"
    assert event["classification_reason"] == "typed_precommit_failure"
    assert event["provider_error_code"] == "server_overloaded"
    assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in str(
        event["provider_error_message"]
    )
    assert "unsupported_exception" not in str(event)


def test_unsupported_raw_exception_still_returns_none():
    request = MagicMock()
    request.state = SimpleNamespace()
    result = _classify_passthrough_raw_http_error(
        ValueError("local"),
        status_code=None,
        request=request,
        diagnostic_enabled=True,
    )
    assert result is None
    event = request.state.aawm_openai_raw_retry_events[-1]
    assert event["classification_reason"] == "unsupported_exception"
    assert event["error_class"] is None
    assert event["classification"] is None


@pytest.mark.asyncio
async def test_generated_collaboration_rejection_keeps_reason_in_operator_intake():
    import logging

    from litellm._logging import _build_aawm_error_log_context
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
        CodexCollaborationDispatchError,
        raise_codex_send_message_output_rejected,
    )

    trace = OpenAIResponsesWireTrace()
    with pytest.raises(CodexCollaborationDispatchError) as rejected:
        raise_codex_send_message_output_rejected("invalid_envelope")
    wire_body, _, _ = _build_native_responses_wrapper_failure_body(
        wire_trace=trace, wrapper_setup_failure=rejected.value
    )
    assert b'"code":"aawm_cfg072_send_message_output_rejected"' in wire_body
    assert b"invalid_envelope" not in wire_body
    metadata: dict[str, Any] = {}
    logging_obj = MagicMock()
    logging_obj.async_failure_handler = AsyncMock()
    with patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.audit_persist.verbose_proxy_logger"
    ) as logger, patch("litellm.proxy.aawm_route_logging.record_aawm_route_rollup_failure"):
        await PassThroughStreamingHandler._finalize_failed_responses_stream(
            litellm_logging_obj=logging_obj,
            kwargs={"litellm_params": {"metadata": metadata}},
            metadata=metadata,
            all_chunks=[],
            request_body={"model": "gpt-6-luna"},
            start_time=datetime.now(),
            end_time=datetime.now(),
            terminal_event_type=None,
            terminal_payload=None,
            handler_branch_state=["initial"],
            delivered_wire_disposition=trace.snapshot(),
        )
    record = logging.makeLogRecord(logger.error.call_args.kwargs["extra"])
    context = _build_aawm_error_log_context(record)
    assert context["policy_failure_reason"] == "invalid_envelope"
    assert context["failure_class"] == "generated_send_message_output_rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "origin", "upstream_error"),
    [
        ("openai", "client_disconnect", False),
        ("xai", "client_disconnect", False),
        ("openai", "client_disconnect", True),
        ("openai", None, False),
    ],
)
async def test_responses_disconnect_logging_keeps_provider_evidence(
    provider, origin, upstream_error, caplog
):
    import logging

    caplog.set_level(logging.INFO, logger="LiteLLM Proxy")
    request = SimpleNamespace(state=SimpleNamespace(
        _aawm_openai_responses_delivered_snapshot={
            "finalized": True, "asgi_delivery_complete": True,
            "disposition": "cancelled", "cancellation_origin": origin,
        }
    ))
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.litellm_call_id = "disconnect-probe"
    logging_obj.async_failure_handler = AsyncMock()
    logging_obj.async_success_handler = AsyncMock()
    logging_obj._should_run_sync_callbacks_for_async_calls.return_value = False
    chunks = [_sse("response.created", {"type": "response.created", "response": {}})]
    if upstream_error:
        chunks.append(_sse("error", {
            "type": "error", "error": {"code": "server_overloaded", "type": "server_error"}
        }))
    route = "api.x.ai" if provider == "xai" else "api.openai.com"
    with patch("litellm.proxy.aawm_route_logging.record_aawm_route_rollup_failure"):
        await PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(spec=PassThroughEndpointLogging),
            url_route=f"https://{route}/v1/responses",
            request_body={"model": "grok-4.7" if provider == "xai" else "gpt-5.4"},
            endpoint_type=EndpointType.OPENAI, start_time=datetime.now(),
            raw_bytes=chunks, end_time=datetime.now(), custom_llm_provider=provider,
            success_handler_kwargs={}, operational_request=request,
        )
    events = [r for r in caplog.records if getattr(r, "aawm_client_disconnected", False)]
    if origin == "client_disconnect" and not upstream_error:
        assert len(events) == 1
        assert events[0].levelno == logging.INFO
        assert events[0].correlation_id.startswith("sha256:")
        assert "No recognized Responses terminal" not in caplog.text
        assert "Failed to build complete response" not in caplog.text
        assert "AAWM_TERMINAL_ERROR" not in caplog.text
    else:
        assert not events
        assert "AAWM_TERMINAL_ERROR" in caplog.text
        assert ("server_overloaded" if upstream_error else "stream_cancelled") in caplog.text
    if provider == "openai":
        logging_obj.async_failure_handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_responses_lifecycle_only_eof_keeps_missing_terminal_code():
    stream = _FakeUpstreamStream(_failed_lifecycle_stream()[:1])
    _, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(stream)
    assert failure.error_code == "openai_responses_stream_missing_terminal"
    assert failure.failure_origin == "local_missing_terminal"


@pytest.mark.asyncio
async def test_cancelled_without_terminal_keeps_reconciled_capacity_error():
    metadata: dict[str, Any] = {}
    kwargs = {"litellm_params": {"metadata": metadata}}
    logging_obj = MagicMock()
    logging_obj.async_failure_handler = AsyncMock()
    emitted: list[dict[str, Any]] = []

    def _capture_emit(context: dict[str, Any], **_kwargs: Any) -> bool:
        emitted.append(dict(context))
        return True

    chunks = _sse(
        "error",
        {
            "type": "error",
            "error": {
                "code": "server_overloaded",
                "type": "server_error",
                "message": "The server is currently overloaded.",
            },
        },
    ).decode().splitlines()
    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler._emit_aawm_terminal_error",
        side_effect=_capture_emit,
    ), patch(
        "litellm.proxy.aawm_route_logging.record_aawm_route_rollup_failure"
    ):
        await PassThroughStreamingHandler._finalize_failed_responses_stream(
            litellm_logging_obj=logging_obj,
            kwargs=kwargs,
            metadata=metadata,
            all_chunks=chunks,
            request_body={"model": "gpt-5.4"},
            start_time=datetime.now(),
            end_time=datetime.now(),
            terminal_event_type=None,
            terminal_payload=None,
            handler_branch_state=["initial"],
            delivered_wire_disposition={"delivered_disposition": "cancelled"},
        )

    assert metadata["aawm_responses_stream_failure_class"] == "server_overloaded"
    assert metadata["aawm_responses_stream_failure_classification"] == "transient_capacity"
    assert metadata["aawm_responses_stream_failure_retryable"] is True
    assert metadata["aawm_delivered_disposition"] == "cancelled"
    assert metadata["provider_returned"] is True
    assert metadata["aawm_provider_terminal_event_type"] is None
    assert emitted[0]["event_type"] != "response.failed"
    assert emitted[0]["failure_origin"] == "provider"


@pytest.mark.asyncio
async def test_stream_finalizer_consumes_recoverable_capacity_decision():
    request = MagicMock()
    request.state = SimpleNamespace()
    owner = get_or_create_capacity_recovery_owner(request)
    decision = owner.observe(
        CapacityRecoveryObservation(
            provider_returned=True,
            status_code=503,
            error_class="server_overloaded",
            retryable=True,
            commitment={},
        )
    )
    metadata = {
        "aawm_capacity_recovery_decision": decision.to_metadata(),
    }
    kwargs = {"litellm_params": {"metadata": metadata}}
    logging_obj = MagicMock()
    logging_obj.async_failure_handler = AsyncMock()
    emitted: list[dict[str, Any]] = []

    def _capture_emit(context: dict[str, Any], **_kwargs: Any) -> bool:
        emitted.append(dict(context))
        return True

    chunks = [chunk.decode("utf-8") for chunk in _failed_lifecycle_stream()]
    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler._emit_aawm_terminal_error",
        side_effect=_capture_emit,
    ), patch(
        "litellm.proxy.aawm_route_logging.record_aawm_route_rollup_failure"
    ):
        await PassThroughStreamingHandler._finalize_failed_responses_stream(
            litellm_logging_obj=logging_obj,
            kwargs=kwargs,
            metadata=metadata,
            all_chunks=chunks,
            request_body={"model": "gpt-5.4"},
            start_time=datetime.now(),
            end_time=datetime.now(),
            terminal_event_type="response.failed",
            terminal_payload={
                "id": "resp_failed",
                "status": "failed",
                "output": [],
                "error": {"code": "server_overloaded"},
            },
            handler_branch_state=["initial"],
            operational_request=request,
        )

    assert emitted == []
    assert metadata["aawm_capacity_terminal_suppressed"] is True
    assert owner.decision_consumed(decision)


@pytest.mark.asyncio
async def test_consumed_capacity_decision_suppresses_terminal_audit():
    request = MagicMock()
    request.state = SimpleNamespace()
    owner = get_or_create_capacity_recovery_owner(request)
    decision = owner.observe(
        CapacityRecoveryObservation(
            provider_returned=True,
            status_code=503,
            error_class="server_overloaded",
            retryable=True,
            commitment={},
        )
    )
    assert owner.consume_decision(decision, consumer="stream-retry")
    metadata = {
        "aawm_capacity_recovery_decision": decision.to_metadata(),
    }
    kwargs = {"litellm_params": {"metadata": metadata}}
    logging_obj = MagicMock()
    logging_obj.async_failure_handler = AsyncMock()
    emitted: list[dict[str, Any]] = []

    def _capture_emit(context: dict[str, Any], **_kwargs: Any) -> bool:
        emitted.append(dict(context))
        return True

    chunks = [chunk.decode("utf-8") for chunk in _failed_lifecycle_stream()]
    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler._emit_aawm_terminal_error",
        side_effect=_capture_emit,
    ), patch(
        "litellm.proxy.aawm_route_logging.record_aawm_route_rollup_failure"
    ):
        await PassThroughStreamingHandler._finalize_failed_responses_stream(
            litellm_logging_obj=logging_obj,
            kwargs=kwargs,
            metadata=metadata,
            all_chunks=chunks,
            request_body={"model": "gpt-5.4"},
            start_time=datetime.now(),
            end_time=datetime.now(),
            terminal_event_type="response.failed",
            terminal_payload={
                "id": "resp_failed",
                "status": "failed",
                "output": [],
                "error": {"code": "server_overloaded"},
            },
            handler_branch_state=["initial"],
            operational_request=request,
        )

    assert emitted == []
    assert metadata["aawm_capacity_terminal_suppressed"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disposition", "origin", "failure_class", "failure_origin"),
    [
        ("cancelled", "task_cancelled", "stream_cancelled", "local_cancellation"),
        ("disconnected", "client_disconnect", "client_disconnected", "client_disconnect"),
    ],
)
async def test_cancelled_stream_without_provider_error_is_not_retryable(
    disposition, origin, failure_class, failure_origin
):
    metadata: dict[str, Any] = {}
    kwargs = {"litellm_params": {"metadata": metadata}}
    logging_obj = MagicMock()
    logging_obj.async_failure_handler = AsyncMock()
    emitted: list[dict[str, Any]] = []

    def _capture_emit(context: dict[str, Any], **_kwargs: Any) -> bool:
        emitted.append(dict(context))
        return True

    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler._emit_aawm_terminal_error",
        side_effect=_capture_emit,
    ), patch(
        "litellm.proxy.aawm_route_logging.record_aawm_route_rollup_failure"
    ):
        await PassThroughStreamingHandler._finalize_failed_responses_stream(
            litellm_logging_obj=logging_obj,
            kwargs=kwargs,
            metadata=metadata,
            all_chunks=[],
            request_body={"model": "gpt-5.4"},
            start_time=datetime.now(),
            end_time=datetime.now(),
            terminal_event_type=None,
            terminal_payload=None,
            handler_branch_state=["initial"],
            delivered_wire_disposition={"delivered_disposition": disposition, "cancellation_origin": origin},
        )

    assert metadata["aawm_responses_stream_failure_class"] == failure_class
    assert metadata["aawm_responses_stream_failure_retryable"] is False
    assert metadata["provider_returned"] is False
    assert metadata["aawm_provider_terminal_event_type"] is None
    assert metadata["aawm_failure_origin"] == failure_origin
    assert emitted[0]["event_type"] == failure_origin
    assert emitted[0]["cancellation_origin"] == origin
    assert emitted[0]["provider_terminal_event_type"] is None


@pytest.mark.asyncio
async def test_client_disconnect_after_provider_completion_keeps_local_origin():
    metadata: dict[str, Any] = {}
    kwargs = {"litellm_params": {"metadata": metadata}}
    logging_obj = MagicMock()
    logging_obj.async_failure_handler = AsyncMock()
    emitted: list[dict[str, Any]] = []
    terminal_payload = {
        "id": "resp_completed",
        "status": "completed",
        "output": [],
    }

    def _capture_emit(context: dict[str, Any], **_kwargs: Any) -> bool:
        emitted.append(dict(context))
        return True

    with patch(
        "litellm.proxy.pass_through_endpoints.streaming_handler._emit_aawm_terminal_error",
        side_effect=_capture_emit,
    ), patch(
        "litellm.proxy.aawm_route_logging.record_aawm_route_rollup_failure"
    ):
        await PassThroughStreamingHandler._finalize_failed_responses_stream(
            litellm_logging_obj=logging_obj,
            kwargs=kwargs,
            metadata=metadata,
            all_chunks=[],
            request_body={"model": "gpt-5.4"},
            start_time=datetime.now(),
            end_time=datetime.now(),
            terminal_event_type="response.completed",
            terminal_payload=terminal_payload,
            handler_branch_state=["initial"],
            delivered_wire_disposition={
                "delivered_disposition": "disconnected",
                "cancellation_origin": "client_disconnect",
            },
        )

    assert metadata["aawm_responses_stream_failure_class"] == "client_disconnected"
    assert metadata["aawm_responses_stream_failure_retryable"] is False
    assert metadata["aawm_failure_origin"] == "client_disconnect"
    assert metadata["aawm_delivered_disposition"] == "disconnected"
    assert metadata["provider_returned"] is True
    assert metadata["aawm_provider_terminal_event_type"] == "response.completed"
    assert metadata["aawm_provider_terminal_payload"] == terminal_payload
    assert emitted[0]["event_type"] == "response.completed"
    assert emitted[0]["failure_origin"] == "client_disconnect"
    assert emitted[0]["cancellation_origin"] == "client_disconnect"
    assert emitted[0]["provider_terminal_event_type"] == "response.completed"
    assert emitted[0]["provider_returned"] is True
    assert emitted[0]["terminal_outcome"] == "disconnected"
    assert emitted[0]["redispatch_required"] is False
    failure = logging_obj.async_failure_handler.call_args.kwargs["exception"]
    assert failure.provider_returned is True
    assert failure.failure_origin == "client_disconnect"
    assert failure.retryable is False
    assert failure.pre_commit_retry_exhausted is True


@pytest.mark.asyncio
async def test_stream_read_retry_admits_ordinary_replacement_sends(monkeypatch):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_or_create_openai_provider_call_ledger,
    )

    request = MagicMock()
    request.state = SimpleNamespace()

    async def _still_connected() -> bool:
        return False

    request.is_disconnected = _still_connected
    ledger = get_or_create_openai_provider_call_ledger(
        request,
        custom_llm_provider="openai",
        target="https://chatgpt.com/backend-api/codex/responses",
    )
    assert ledger is not None
    assert ledger.max_logical_provider_calls == 3
    reservations: list[int] = []

    async def operation():
        reservation = ledger.reserve(
            target="https://chatgpt.com/backend-api/codex/responses",
            candidate_context={
                "provider": "openai",
                "model": "gpt-5.4",
                "account_hash": "account-hash",
                "lane_key": "lane",
            },
            prior_response_closed=True,
            allow_capacity_retry=True,
        )
        reservations.append(reservation.ordinal)
        raise ResponsesStreamPreCommitFailure(
            error_class="stream_interrupted",
            classification="transient_stream_interruption",
            retryable=True,
            retry_after_seconds=0.0,
            provider_returned=False,
            failure_origin="local_transport",
        )

    coordinator = MagicMock()
    coordinator.deadline_seconds = 7200.0
    coordinator.remaining_seconds = 7200.0
    coordinator.sleep_with_wakeup = AsyncMock(
        side_effect=AssertionError("stream retry must not use the capacity sleeper")
    )
    coordinator.next_wait_seconds = MagicMock(
        side_effect=AssertionError("stream retry must not use the capacity schedule")
    )
    coordinator.record_retry = MagicMock()
    coordinator.record_terminal = MagicMock()
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._passthrough_hidden_retry_sleep",
        AsyncMock(),
    )

    with pytest.raises(ResponsesStreamPreCommitFailure):
        await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation_name="stream_pre_first_byte",
            operation=operation,
            caller_managed_hidden_retry=False,
            request=request,
            openai_capacity_coordinator=coordinator,
        )

    assert reservations == [1, 2, 3]
    assert ledger.snapshot()["capacity_retry_authorized"] is False
    assert ledger.snapshot()["logical_provider_calls"] == 3
    coordinator.sleep_with_wakeup.assert_not_called()
    coordinator.record_retry.assert_not_called()


def test_stale_capacity_retry_permit_falls_back_to_ordinary_budget():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        ProviderCallLedger,
    )

    ledger = ProviderCallLedger(provider="openai", max_logical_provider_calls=2)
    source_context = {
        "model": "gpt-5.4",
        "account_hash": "source-account",
        "lane_key": "lane",
    }
    ledger.reserve(
        target="https://example.test/responses",
        candidate_context=source_context,
        prior_response_closed=True,
    )
    assert ledger.authorize_capacity_retry(
        target="https://example.test/responses",
        candidate_context=source_context,
        deadline_at_monotonic=time.monotonic() + 60,
    )

    ledger.reserve(
        target="https://example.test/responses",
        candidate_context={
            "model": "gpt-5.4",
            "account_hash": "destination-account",
            "lane_key": "lane",
        },
        prior_response_closed=True,
        allow_capacity_retry=True,
    )

    assert ledger.snapshot()["capacity_retry_authorized"] is False
    assert ledger.snapshot()["logical_provider_calls"] == 2


def test_stale_capacity_retry_permit_does_not_extend_exhausted_budget():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        ProviderCallLedger,
        ProviderCallLedgerExhausted,
    )

    ledger = ProviderCallLedger(provider="openai", max_logical_provider_calls=1)
    source_context = {
        "model": "gpt-5.4",
        "account_hash": "source-account",
        "lane_key": "lane",
    }
    ledger.reserve(
        target="https://example.test/responses",
        candidate_context=source_context,
        prior_response_closed=True,
    )
    assert ledger.authorize_capacity_retry(
        target="https://example.test/responses",
        candidate_context=source_context,
        deadline_at_monotonic=time.monotonic() + 60,
    )

    with pytest.raises(ProviderCallLedgerExhausted) as raised:
        ledger.reserve(
            target="https://example.test/responses",
            candidate_context={
                "model": "gpt-5.4",
                "account_hash": "destination-account",
                "lane_key": "lane",
            },
            prior_response_closed=True,
            allow_capacity_retry=True,
        )

    assert raised.value.reason == "logical_call_cap_exhausted"
    assert ledger.snapshot()["capacity_retry_authorized"] is False
    assert ledger.snapshot()["logical_provider_calls"] == 1


def test_matching_capacity_retry_permit_does_not_bypass_hard_call_cap():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        ProviderCallLedger,
        ProviderCallLedgerExhausted,
    )

    ledger = ProviderCallLedger(provider="openai", max_logical_provider_calls=1)
    context = {"model": "gpt-5.4", "account_hash": "acct1", "lane_key": "lane"}
    ledger.reserve(
        target="https://example.test/responses",
        candidate_context=context,
        prior_response_closed=True,
    )
    assert ledger.authorize_capacity_retry(
        target="https://example.test/responses",
        candidate_context=context,
        deadline_at_monotonic=time.monotonic() + 60,
    )

    with pytest.raises(ProviderCallLedgerExhausted) as raised:
        ledger.reserve(
            target="https://example.test/responses",
            candidate_context=context,
            prior_response_closed=True,
            allow_capacity_retry=True,
        )

    assert raised.value.reason == "logical_call_cap_exhausted"
    assert ledger.snapshot()["logical_provider_calls"] == 1


# ---------------------------------------------------------------------------
# OPENAI-080: replay-safety boundary public-contract specs
# ---------------------------------------------------------------------------


_RSON_REASONING_DELTA = "Let me think\u2026"


@pytest.mark.asyncio
@pytest.mark.parametrize("read_mode", ["coalesced", "utf8_split", "delimiter_split"])
async def test_openai_responses_replays_safe_reasoning_prefix_once(
    monkeypatch, read_mode: str
):
    """The real send owner retries one safe failed attempt and delivers only
    the replacement response, including output before its terminal arrives."""
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    failed_bytes = _reasoning_overload_stream_bytes(ensure_ascii=False)
    failed_chunks = _chunks_for_read_mode(
        failed_bytes,
        read_mode,
        _reasoning_delta_utf8_split(failed_bytes),
    )
    terminal_gate = asyncio.Event()
    replacement_stream = _GateBeforeChunkAsyncByteStream(
        _replacement_success_stream_chunks(),
        gate_before_index=3,
        gate=terminal_gate,
    )
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [
            _ClosableAsyncByteStream(failed_chunks),
            replacement_stream,
        ],
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 2

        iterator = result.body_iterator
        observed: list[bytes] = []
        while not any(
            payload.get("type") == "response.output_text.delta"
            and payload.get("delta") == "Recovered \u6771\u4eac"
            for payload in _responses_sse_payloads(b"".join(observed))
        ):
            observed.append(bytes(await asyncio.wait_for(iterator.__anext__(), timeout=1)))
        assert not terminal_gate.is_set()

        terminal_gate.set()
        async for chunk in iterator:
            observed.append(bytes(chunk))
        body = b"".join(observed)
        payloads = _responses_sse_payloads(body)
        response_ids = {
            response.get("id")
            for payload in payloads
            for response in [payload.get("response")]
            if isinstance(response, dict)
        }
        assert "resp_1" not in response_ids
        assert not any(
            payload.get("type") == "response.reasoning_text.delta"
            and payload.get("item_id") == "rsn_1"
            and payload.get("delta") == _RSON_REASONING_DELTA
            for payload in payloads
        )
        assert not any(
            payload.get("type") == "response.output_item.added"
            and isinstance(payload.get("item"), dict)
            and payload["item"].get("id") in {"msg_empty", "fc_empty"}
            for payload in payloads
        )
        assert sum(
            payload.get("type") == "response.output_text.delta"
            and payload.get("delta") == "Recovered \u6771\u4eac"
            for payload in payloads
        ) == 1
        assert "resp_replacement" in response_ids
        assert any(
            payload.get("type") == "response.completed"
            and isinstance(payload.get("response"), dict)
            and payload["response"].get("id") == "resp_replacement"
            for payload in payloads
        )
        assert b"event: response.completed\n" in body
        assert b"data: [DONE]\n\n" in body
    finally:
        terminal_gate.set()
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invalid_event", "invalid_path", "invalid_value"),
    [
        (None, (), None),
        ("all", ("response", "access_programs"), None),
        ("response.failed", ("response", "access_programs"), None),
        ("response.created", ("response", "tool_usage", "web_search", "num_requests"), 1),
        ("response.created", ("safety_buffering",), "false"),
        ("response.failed", ("response", "tool_usage", "web_search", "num_requests"), 1),
        ("response.failed", ("response", "tool_usage", "web_search", "num_requests"), False),
        ("response.failed", ("response", "tool_usage", "web_search", "num_requests"), 0.0),
        ("response.failed", ("response", "tool_usage"), {"web_search": {"num_requests": 0}}),
        ("response.failed", ("response", "tool_usage", "web_search"), {"num_requests": 0, "executed": True}),
        ("response.failed", ("response", "completed_at"), 0),
        ("response.failed", ("response", "moderation"), {}),
        ("response.failed", ("response", "access_programs"), {"cyber": "standard", "unknown": True}),
        ("response.failed", ("response", "frequency_penalty"), True),
        ("response.failed", ("response", "presence_penalty"), float("inf")),
        ("response.failed", ("safety_buffering",), True),
    ],
)
async def test_current_codex_setup_envelope_preserves_capacity_retry_boundary(
    monkeypatch, invalid_event, invalid_path, invalid_value
):
    """Provider-owned setup fields never gate a known capacity retry."""
    extensions: dict[str, Any] = {
        "completed_at": None,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "moderation": None,
        "access_programs": {"cyber": "standard"},
        "tool_usage": {
            "image_gen": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_details": {"text_tokens": 0, "image_tokens": 0},
                "output_tokens_details": {"image_tokens": 0, "text_tokens": 0},
            },
            "web_search": {"num_requests": 0},
        },
    }
    frames = []
    for sequence, (event_type, status, error) in enumerate(
        [
            ("response.created", "in_progress", None),
            ("response.in_progress", "in_progress", None),
            (
                "response.failed",
                "failed",
                {
                    "code": "server_is_overloaded",
                    "type": "service_unavailable_error",
                    "message": "Selected model is at capacity.",
                },
            ),
        ],
        start=1,
    ):
        fields: dict[str, Any] = {
            "safety_buffering": False,
            "response": {
                "id": "resp_current_setup",
                "object": "response",
                "model": "gpt-6.1-sol",
                "status": status,
                "output": [],
                "error": error,
                "incomplete_details": None,
                **copy.deepcopy(extensions),
            },
        }
        if event_type == invalid_event or invalid_event == "all":
            target = fields
            for key in invalid_path[:-1]:
                target = target[key]
            target[invalid_path[-1]] = invalid_value
        frames.append(_responses_event(event_type, sequence, **fields))
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [
            _ClosableAsyncByteStream(frames),
            _ClosableAsyncByteStream(_replacement_success_stream_chunks()),
        ],
    )
    try:
        assert not isinstance(result, Exception)
        payloads = _responses_sse_payloads(
            b"".join([bytes(chunk) async for chunk in result.body_iterator])
        )
        assert len(sent_requests) == 2
        assert sum(p.get("type") == "response.completed" for p in payloads) == 1
        assert sum(
            p.get("type") == "response.output_text.delta"
            and p.get("delta") == "Recovered \u6771\u4eac"
            for p in payloads
        ) == 1
        assert not any(p.get("type") == "response.failed" for p in payloads)
        assert not any(
            p.get("response", {}).get("id") == "resp_current_setup"
            for p in payloads
        )
    finally:
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_responses_replays_safe_stock_namespace_tools_once(
    monkeypatch,
):
    """A client-executed namespace tool body is safe to retry before SSE."""
    replacement_stream = _ClosableAsyncByteStream(
        _replacement_success_stream_chunks()
    )
    namespace_tool = {
        "type": "namespace",
        "name": "multi_agent_v1",
        "description": "",
        "tools": [
            {
                "type": "function",
                "name": "spawn_agent",
                "description": "Start a child agent.",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
                "defer_loading": False,
            }
        ],
    }
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [
            _ClosableAsyncByteStream(
                _reasoning_overload_stream_chunks(ensure_ascii=False)
            ),
            replacement_stream,
        ],
        custom_body={
            "model": "gpt-5.4",
            "input": "continue",
            "tools": [namespace_tool],
        },
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 2

        sent_tools = json.loads(sent_requests[0].content)["tools"]
        assert sent_tools == [namespace_tool]

        body = b"".join([bytes(chunk) async for chunk in result.body_iterator])
        payloads = _responses_sse_payloads(body)
        assert not any(payload.get("type") == "response.failed" for payload in payloads)
        assert not any(
            payload.get("type") == "response.reasoning_text.delta"
            and payload.get("item_id") == "rsn_1"
            for payload in payloads
        )
        assert sum(
            payload.get("type") == "response.output_text.delta"
            and payload.get("delta") == "Recovered \u6771\u4eac"
            for payload in payloads
        ) == 1
        assert any(
            payload.get("type") == "response.completed"
            and isinstance(payload.get("response"), dict)
            and payload["response"].get("id") == "resp_replacement"
            for payload in payloads
        )
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "provider_tools", "read_mode"),
    [
        ("text", False, "coalesced"),
        ("text", False, "utf8_split"),
        ("text", False, "delimiter_split"),
        ("tool_arguments", False, "coalesced"),
        ("failed_snapshot_text", False, "coalesced"),
        ("failed_snapshot_tool", False, "coalesced"),
        ("failed_snapshot_empty_tool", False, "coalesced"),
        ("failed_snapshot_provider_item", False, "coalesced"),
        ("unknown_event", False, "coalesced"),
        ("provider_execution_event", False, "coalesced"),
        ("provider_execution_capability", True, "coalesced"),
    ],
)
async def test_openai_responses_committed_prefix_is_not_replayed(
    monkeypatch, scenario: str, provider_tools: bool, read_mode: str
):
    """Committed output, effects, or unknown semantics must retain one send and
    the provider-attributed failure on the returned Responses stream."""
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    stream_bytes, marker = _committed_overload_stream_bytes(scenario)
    split_offset = (
        _utf8_split_offset(stream_bytes, "\u6771")
        if read_mode == "utf8_split"
        else 0
    )
    stream_chunks = _chunks_for_read_mode(stream_bytes, read_mode, split_offset)
    request_body: dict[str, Any] = {"model": "gpt-5.4", "input": "continue"}
    if scenario in {
        "tool_arguments",
        "failed_snapshot_tool",
        "failed_snapshot_empty_tool",
    }:
        request_body["tools"] = [
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            }
        ]
    elif provider_tools:
        request_body["tools"] = [
            {
                "type": "mcp",
                "server_label": "weather",
                "server_url": "https://mcp.example.test",
            }
        ]
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream(stream_chunks)],
        custom_body=request_body,
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body_chunks = []
        async for chunk in result.body_iterator:
            body_chunks.append(bytes(chunk))
        body = b"".join(body_chunks)
        payloads = _responses_sse_payloads(body)
        _assert_committed_marker_is_preserved(payloads, scenario, marker)
        assert _assert_provider_overload_terminal(body)
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_responses_committed_failed_snapshot_without_coordinator(
    monkeypatch,
):
    stream_bytes, marker = _committed_overload_stream_bytes("failed_snapshot_text")
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream([stream_bytes])],
        enable_alpha_capacity_retry=False,
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
        payloads = _responses_sse_payloads(body)
        _assert_committed_marker_is_preserved(
            payloads,
            "failed_snapshot_text",
            marker,
        )
        assert _assert_provider_overload_terminal(body)
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "overload_after_terminal"),
    [
        ("reasoning_only", True),
        ("done_only_output", False),
    ],
    ids=["reasoning-only-terminal-first", "done-only-output"],
)
async def test_openai_responses_successful_terminal_shapes_finish_once(
    monkeypatch, scenario: str, overload_after_terminal: bool
):
    """Reasoning-only completion and done-only output finish without replay."""
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    stream_bytes = _successful_responses_stream_bytes(
        scenario,
        overload_after_terminal=overload_after_terminal,
    )
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream([stream_bytes])],
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
        payloads = _responses_sse_payloads(body)
        terminal_payloads = [
            payload
            for payload in payloads
            if payload.get("type")
            in {"response.completed", "response.failed", "response.incomplete"}
        ]
        assert len(terminal_payloads) == 1
        assert terminal_payloads[0]["type"] == "response.completed"
        completed_response = terminal_payloads[0]["response"]
        assert completed_response["status"] == "completed"
        assert body.count(b"data: [DONE]\n\n") == 1

        if scenario == "reasoning_only":
            assert completed_response["id"] == "resp_reasoning_only"
            assert [
                item.get("type")
                for item in completed_response["output"]
                if isinstance(item, dict)
            ] == ["reasoning"]
            assert not any(payload.get("type") == "error" for payload in payloads)
        else:
            assert completed_response["id"] == "resp_done_only"
            assert any(
                payload.get("type") == "response.output_text.done"
                and payload.get("text") == "done-only output"
                for payload in payloads
            )
            assert not any(
                payload.get("type") == "response.output_text.delta"
                for payload in payloads
            )
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_responses_incomplete_terminal_freezes_before_later_overload(
    monkeypatch,
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    response_id = "resp_incomplete_first"
    stream_bytes = b"".join(
        [
            _response_event(
                "response.created",
                1,
                response_id=response_id,
                status="in_progress",
            ),
            _responses_event(
                "response.incomplete",
                2,
                response={
                    "id": response_id,
                    "object": "response",
                    "status": "incomplete",
                    "model": "gpt-5.4",
                    "output": [],
                    "incomplete_details": {"reason": "max_output_tokens"},
                },
            ),
            _sse(
                "error",
                {
                    "type": "error",
                    "sequence_number": 3,
                    "code": "server_is_overloaded",
                    "message": "The selected model is at capacity.",
                },
            ),
            _response_event(
                "response.failed",
                4,
                response_id=response_id,
                status="failed",
                error={
                    "code": "server_error",
                    "message": "The selected model is at capacity.",
                },
            ),
        ]
    )
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream([stream_bytes])],
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
        payloads = _responses_sse_payloads(body)
        terminals = [
            payload
            for payload in payloads
            if payload.get("type")
            in {"response.completed", "response.failed", "response.incomplete"}
        ]
        assert len(terminals) == 1
        assert terminals[0]["type"] == "response.incomplete"
        assert terminals[0]["response"]["id"] == response_id
        assert terminals[0]["response"]["output"] == []
        assert not any(payload.get("type") == "error" for payload in payloads)
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "mismatched_response_identity",
        "mismatched_output_index",
        "conflicting_event_payload_type",
        "malformed_failed_snapshot_non_list",
        "malformed_failed_snapshot_null_item",
        "unhashable_output_item_type",
    ],
)
async def test_openai_responses_unsafe_admission_shapes_do_not_replay(
    monkeypatch, scenario: str
):
    """Unknown shapes veto replay; conflicting SSE metadata terminates locally
    before its trailing provider overload."""
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    stream_bytes = _unsafe_admission_overload_stream_bytes(scenario)
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream([stream_bytes])],
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
        if scenario == "conflicting_event_payload_type":
            terminal_payloads = [
                payload
                for payload in _responses_sse_payloads(body)
                if payload.get("type")
                in {"response.completed", "response.failed", "response.incomplete"}
            ]
            assert len(terminal_payloads) == 1
            assert terminal_payloads[0]["type"] == "response.failed"
            malformed_response = terminal_payloads[0]["response"]
            assert malformed_response["status"] == "failed"
            assert malformed_response["error"]["code"] == "malformed_sse_frame"
        elif scenario.startswith("malformed_failed_snapshot"):
            failed_payloads = [
                payload
                for payload in _responses_sse_payloads(body)
                if payload.get("type") == "response.failed"
            ]
            assert len(failed_payloads) == 1
            expected_output = (
                None
                if scenario == "malformed_failed_snapshot_non_list"
                else [None]
            )
            assert failed_payloads[0]["response"]["output"] == expected_output
            assert failed_payloads[0]["response"]["error"]["code"] == "server_error"
        else:
            expected_code = (
                "server_is_overloaded"
                if scenario == "mismatched_output_index"
                else "server_error"
            )
            assert _assert_provider_overload_terminal(
                body,
                expected_code=expected_code,
            )
            if scenario == "unhashable_output_item_type":
                payloads = _responses_sse_payloads(body)
                event_types = [payload.get("type") for payload in payloads]
                assert "response.output_item.added" in event_types
                assert event_types.index(
                    "response.output_item.added"
                ) < event_types.index("response.failed")
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("alpha_capacity_retry", [True, False])
@pytest.mark.parametrize(
    "tool_shape",
    [
        "provider_executable",
        "unknown_capability",
        "malformed_tool_entry",
        "namespace_deferred_function",
        "namespace_deferred_custom",
        "namespace_unhashable_child_type",
    ],
)
async def test_openai_responses_provider_capability_blocks_raw_http_replay(
    monkeypatch,
    alpha_capacity_retry: bool,
    tool_shape: str,
):
    """A provider-executable tool in the final request body commits dispatch
    before a raw HTTP capacity response can authorize replay."""
    if tool_shape == "provider_executable":
        tools = [
            {
                "type": "mcp",
                "server_label": "weather",
                "server_url": "https://mcp.example.test",
            }
        ]
    elif tool_shape == "unknown_capability":
        tools = [{"type": "future_hosted_tool", "name": "weather"}]
    elif tool_shape == "namespace_deferred_function":
        tools = [
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "description": "Client-managed collaboration namespace.",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "parameters": {"type": "object", "properties": {}},
                        "defer_loading": True,
                    }
                ],
            }
        ]
    elif tool_shape == "namespace_deferred_custom":
        tools = [
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "description": "Client-managed collaboration namespace.",
                "tools": [
                    {
                        "type": "custom",
                        "name": "run_custom",
                        "defer_loading": True,
                    }
                ],
            }
        ]
    elif tool_shape == "namespace_unhashable_child_type":
        tools = [
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "description": "Client-managed collaboration namespace.",
                "tools": [{"type": []}],
            }
        ]
    else:
        tools = ["opaque"]
    body = {
        "model": "gpt-5.4",
        "input": "search for current conditions",
        "tools": tools,
    }
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [],
        custom_body=body,
        raw_http_error=(
            503,
            {
                "error": {
                    "type": "server_error",
                    "code": "server_overloaded",
                    "message": "The selected model is at capacity.",
                }
            },
        ),
        enable_alpha_capacity_retry=alpha_capacity_retry,
    )
    try:
        assert isinstance(result, BaseException)
        assert sent_requests
        sent_body = json.loads(sent_requests[0].content)
        assert sent_body["tools"] == tools
        assert len(sent_requests) == 1
        assert upstream_streams == []
        assert getattr(result, "_aawm_provider_returned", False) is True
        assert getattr(result, "aawm_openai_wire_replay_blocked", False) is False
        assert getattr(result, "type", None) != "openai_wire_replay_blocked"
        status_code = getattr(result, "status_code", None) or getattr(
            result, "code", None
        )
        assert int(status_code) == 503
        detail = json.dumps(getattr(result, "detail", None), default=str)
        assert "server_overloaded" in detail
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_responses_private_prefix_bound_preserves_admitted_events(
    monkeypatch,
):
    """Exhausting the configured private-event hold releases accepted events
    and leaves the later overload unable to authorize replay."""
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv("AAWM_RESPONSES_MAX_HELD_EVENTS", "1")
    response_id = "resp_private_prefix"
    chunks = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        ),
        _response_event(
            "response.in_progress",
            2,
            response_id=response_id,
            status="in_progress",
        ),
        _sse(
            "error",
            {
                "type": "error",
                "sequence_number": 3,
                "code": "server_is_overloaded",
                "message": "The selected model is at capacity.",
            },
        ),
        _response_event(
            "response.failed",
            4,
            response_id=response_id,
            status="failed",
            error={
                "code": "server_error",
                "message": "The selected model is at capacity.",
            },
        ),
    ]
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream([b"".join(chunks)])],
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
        payloads = _responses_sse_payloads(body)
        event_types = [payload.get("type") for payload in payloads]
        created_index = event_types.index("response.created")
        progress_index = event_types.index("response.in_progress")
        failed_index = event_types.index("response.failed")
        assert created_index < progress_index < failed_index
        assert payloads[created_index]["response"]["id"] == response_id
        assert _assert_provider_overload_terminal(
            body,
            expected_code="server_is_overloaded",
        )
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["committing_frame", "malformed_frame"])
@pytest.mark.parametrize("read_mode", ["coalesced", "split_inside_frame"])
async def test_openai_responses_unsafe_held_overflow_emits_local_bound_failure(
    monkeypatch, scenario: str, read_mode: str
):
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv("AAWM_RESPONSES_MAX_HELD_EVENTS", "2")
    stream_bytes = _unsafe_held_overflow_stream_bytes(scenario)
    if read_mode == "split_inside_frame":
        frame_start = stream_bytes.index(b"event: response.output_text.delta")
        data_start = stream_bytes.index(b"data: ", frame_start)
        split_at = data_start + len(b"data: ") + 2
        chunks = [stream_bytes[:split_at], stream_bytes[split_at:]]
    else:
        chunks = [stream_bytes]
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream(chunks)],
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
        payloads = _responses_sse_payloads(body)
        event_types = [payload.get("type") for payload in payloads]
        assert event_types[:2] == [
            "response.created",
            "response.output_item.added",
        ]
        assert event_types.count("response.failed") == 1
        failed = next(
            payload for payload in payloads if payload.get("type") == "response.failed"
        )
        assert (
            failed["response"]["error"]["code"]
            == "openai_responses_stream_retention_too_large"
        )
        assert not any(
            payload.get("type") == "response.output_text.delta"
            and payload.get("delta") == "must_not_escape"
            for payload in payloads
        )
        assert not any(
            payload.get("type") == "error"
            and payload.get("code") == "server_is_overloaded"
            for payload in payloads
        )
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_responses_replay_commitment_survives_wire_snapshots():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesWireTrace,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_or_create_openai_provider_call_ledger,
        get_request_openai_wire_commitment,
        publish_responses_replay_commitment,
    )

    request = MagicMock(spec=Request)
    request.state = SimpleNamespace()
    get_or_create_openai_provider_call_ledger(
        request,
        custom_llm_provider="openai",
        target="https://api.openai.com/v1/responses",
    )
    publish_responses_replay_commitment(
        request,
        reason="unknown_semantics",
        event_type="response.future_event",
    )
    trace = OpenAIResponsesWireTrace(_request=request)
    trace.publish_request_commitment()

    commitment = get_request_openai_wire_commitment(request)
    assert commitment is not None
    assert commitment["precommit_replay_committed"] is True
    assert commitment["precommit_commitment_reason"] == "unknown_semantics"
    assert commitment["precommit_commitment_event_type"] == "unknown_event"
    ledger_snapshot = request.state.aawm_openai_send_ledger_snapshot
    assert ledger_snapshot["wire_commitment"] == commitment

    publish_responses_replay_commitment(
        request,
        reason="successful_terminal",
        event_type="response.completed",
    )
    trace.publish_request_commitment()
    assert get_request_openai_wire_commitment(request) == commitment
    assert request.state.aawm_openai_send_ledger_snapshot[
        "wire_commitment"
    ] == commitment


def test_first_semantic_commitment_survives_wire_publication():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesWireTrace,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_or_create_openai_provider_call_ledger,
        get_request_openai_wire_commitment,
        get_responses_first_semantic_commitment,
        record_responses_first_semantic_commitment,
    )

    request = MagicMock(spec=Request)
    request.state = SimpleNamespace()
    get_or_create_openai_provider_call_ledger(
        request,
        custom_llm_provider="openai",
        target="https://api.openai.com/v1/responses",
    )
    trace = OpenAIResponsesWireTrace(_request=request)
    trace.publish_request_commitment()
    record_responses_first_semantic_commitment(
        request,
        reason="assistant_output",
        event_type="response.output_text.delta",
    )

    trace.record_response_start_delivery()
    expected = {
        "reason": "assistant_output",
        "event_type": "response.output_text.delta",
    }
    assert get_responses_first_semantic_commitment(request) == expected

    trace.record_body_delivery(b"data: {}\n\n")
    assert get_responses_first_semantic_commitment(request) == expected
    commitment = get_request_openai_wire_commitment(request)
    assert commitment["precommit_first_semantic_commitment"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "completion_payload"),
    [
        (
            "response.function_call_arguments.delta",
            {"item_id": "fc_1", "output_index": 0, "delta": "{}"},
        ),
        (
            "response.output_item.done",
            {
                "output_index": 0,
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "",
                    "status": "completed",
                },
            },
        ),
    ],
    ids=["function-arguments", "function-item-completion"],
)
async def test_responses_tool_commitment_records_actual_event_reason(
    event_type: str, completion_payload: dict[str, Any]
):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_request_openai_wire_commitment,
    )

    request_body = {
        "model": "gpt-5.4",
        "input": "continue",
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    }
    request = _responses_request(request_body)
    response_id = "resp_tool_boundary"
    chunks = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        ),
        _responses_event(
            "response.output_item.added",
            2,
            output_index=0,
            item={
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": "",
                "status": "in_progress",
            },
        ),
        _responses_event(event_type, 3, **completion_payload),
    ]
    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_ClosableAsyncByteStream([b"".join(chunks)]),
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    prefixed, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response,
        request=request,
        provider_bound_body=request_body,
    )
    try:
        assert failure is None
        commitment = get_request_openai_wire_commitment(request)
        assert commitment is not None
        assert commitment["precommit_commitment_reason"] == "client_tool_payload"
        assert commitment["precommit_commitment_event_type"] == event_type
        async for _chunk in prefixed.aiter_bytes():
            pass
    finally:
        await prefixed.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_shape", ["failed_status_mismatch"])
async def test_openai_responses_unknown_failure_shapes_keep_original_failure_once(
    monkeypatch, failure_shape: str
):
    response_id = "resp_unknown_failure_shape"
    failure_message = "recognized capacity failure"
    frames = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        )
    ]
    frames.append(
        _response_event(
            "response.failed",
            2,
            response_id=response_id,
            status="in_progress",
            error={
                "type": "server_error",
                "code": "server_overloaded",
                "message": failure_message,
            },
        )
    )

    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream([b"".join(frames)])],
    )
    try:
        assert not isinstance(result, Exception)
        assert len(sent_requests) == 1
        body = b"".join(
            [bytes(chunk) async for chunk in result.body_iterator]
        )
        failed_events = [
            payload
            for payload in _responses_sse_payloads(body)
            if payload.get("type") == "response.failed"
        ]
        assert failed_events
        assert any(
            isinstance(payload.get("response"), dict)
            and isinstance(payload["response"].get("error"), dict)
            and payload["response"]["error"].get("message") == failure_message
            for payload in failed_events
        )
    finally:
        iterator = getattr(result, "body_iterator", None)
        close_iterator = getattr(iterator, "aclose", None)
        if callable(close_iterator):
            await close_iterator()
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        await client.aclose()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _GateBeforeChunkAsyncByteStream(_ClosableAsyncByteStream):
    def __init__(
        self,
        chunks: list[bytes],
        *,
        gate_before_index: int,
        gate: asyncio.Event,
    ) -> None:
        super().__init__(chunks)
        self._gate_before_index = gate_before_index
        self._gate = gate

    async def __aiter__(self):
        for index, chunk in enumerate(self._chunks):
            if index == self._gate_before_index:
                await self._gate.wait()
            yield chunk


async def _start_openai_responses_stream(
    monkeypatch,
    streams: list[_ClosableAsyncByteStream],
    *,
    custom_body: Optional[dict[str, Any]] = None,
    raw_http_error: Optional[tuple[int, dict[str, Any]]] = None,
    enable_alpha_capacity_retry: bool = True,
) -> tuple[
    Any,
    httpx.AsyncClient,
    list[httpx.Request],
    list[_ClosableAsyncByteStream],
]:
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        pass_through_request,
    )

    monkeypatch.setenv(
        "AAWM_ALIAS_ROUTING_STATE_NAMESPACE", "openai080-public-contract"
    )
    monkeypatch.setenv(
        "AAWM_LITELLM_ENVIRONMENT",
        "litellm-alpha" if enable_alpha_capacity_retry else "litellm-dev",
    )
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.url = SimpleNamespace(path="/openai_passthrough/v1/responses")
    request.headers = {"content-type": "application/json"}
    request.scope = {"headers": []}
    request.query_params = {}
    request.state = SimpleNamespace()
    request.is_disconnected = AsyncMock(return_value=False)
    outgoing_requests: list[httpx.Request] = []
    used_streams: list[_ClosableAsyncByteStream] = []

    async def dispatch(outgoing_request: httpx.Request) -> httpx.Response:
        index = len(outgoing_requests)
        outgoing_requests.append(outgoing_request)
        if index == 0 and raw_http_error is not None:
            status_code, payload = raw_http_error
            return httpx.Response(
                status_code=status_code,
                headers={"content-type": "application/json"},
                json=payload,
                request=outgoing_request,
            )
        if index >= len(streams):
            raise AssertionError("unexpected additional OpenAI send")
        used_streams.append(streams[index])
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            stream=streams[index],
            request=outgoing_request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(dispatch), timeout=2)
    monkeypatch.setattr(
        pte,
        "get_async_httpx_client",
        lambda *_args, **_kwargs: SimpleNamespace(client=client),
    )
    monkeypatch.setattr(pte, "_aawm_session_owner_pre_send_guard", AsyncMock())

    async def run_with_renewal(_lease: Any, operation: Any) -> Any:
        return await operation()

    monkeypatch.setattr(sa, "get_request_session_owner_lease", lambda *_args: None)
    monkeypatch.setattr(sa, "run_with_session_owner_lease_renewal", run_with_renewal)
    monkeypatch.setattr(sa, "finalize_request_session_owner_lease", AsyncMock())
    monkeypatch.setattr(
        sa,
        "finalize_session_owner_lease_on_wire_disposition",
        AsyncMock(return_value=SimpleNamespace(outcome=SimpleNamespace(value="not_held"))),
    )
    monkeypatch.setattr(
        pte.OpenAIAlphaCapacityRetryCoordinator,
        "sleep_with_wakeup",
        AsyncMock(return_value="timer"),
    )
    monkeypatch.setattr(
        pte.OpenAIAlphaCapacityRetryCoordinator,
        "signal_success",
        AsyncMock(),
    )

    from litellm.proxy import proxy_server
    logging_obj = MagicMock()
    body = custom_body or {"model": "gpt-5.4", "input": "continue"}
    logging_obj.pre_call_hook = AsyncMock(return_value=body)
    logging_obj.post_call_success_hook = AsyncMock()
    logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logging_obj)
    monkeypatch.setattr(
        pte.pass_through_endpoint_logging,
        "pass_through_async_success_handler",
        AsyncMock(),
    )

    try:
        result = await pass_through_request(
            request=request,
            target="https://api.openai.com/v1/responses",
            custom_headers={},
            user_api_key_dict=MagicMock(),
            custom_body=body,
            custom_llm_provider="openai",
            stream=True,
        )
    except Exception as exc:
        result = exc
    return result, client, outgoing_requests, used_streams


def _replacement_success_stream_chunks() -> list[bytes]:
    marker = "Recovered \u6771\u4eac"
    return [
        _response_event(
            "response.created", 1,
            response_id="resp_replacement", status="in_progress",
        ),
        _responses_event(
            "response.output_item.added",
            2,
            output_index=0,
            item={
                "id": "msg_replacement", "type": "message", "role": "assistant",
                "status": "in_progress", "content": [],
            },
        ),
        _responses_event(
            "response.output_text.delta",
            3,
            item_id="msg_replacement",
            output_index=0,
            content_index=0,
            delta=marker,
        ),
        _response_event(
            "response.completed",
            4,
            response_id="resp_replacement",
            status="completed",
            output=[{
                "id": "msg_replacement", "type": "message", "role": "assistant",
                "status": "completed",
                "content": [{
                    "type": "output_text", "text": marker, "annotations": [],
                }],
            }],
        ),
        b"data: [DONE]\n\n",
    ]


def _successful_responses_stream_bytes(
    scenario: str,
    *,
    overload_after_terminal: bool,
) -> bytes:
    response_id = (
        "resp_reasoning_only" if scenario == "reasoning_only" else "resp_done_only"
    )
    frames = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        )
    ]
    if scenario == "reasoning_only":
        frames.append(
            _response_event(
                "response.completed",
                2,
                response_id=response_id,
                status="completed",
                output=[
                    {
                        "id": "rsn_completed",
                        "type": "reasoning",
                        "status": "completed",
                        "summary": [
                            {
                                "type": "summary_text",
                                "text": "Reasoning without assistant text.",
                            }
                        ],
                    }
                ],
            )
        )
        if overload_after_terminal:
            frames.extend(
                [
                    _sse(
                        "error",
                        {
                            "type": "error",
                            "sequence_number": 3,
                            "code": "server_is_overloaded",
                            "message": "The selected model is at capacity.",
                        },
                    ),
                    _response_event(
                        "response.failed",
                        4,
                        response_id=response_id,
                        status="failed",
                        error={
                            "code": "server_error",
                            "message": "The selected model is at capacity.",
                        },
                    ),
                ]
            )
    elif scenario == "done_only_output":
        text = "done-only output"
        output_item = {
            "id": "msg_done_only",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                }
            ],
        }
        frames.extend(
            [
                _responses_event(
                    "response.output_item.added",
                    2,
                    output_index=0,
                    item={
                        "id": "msg_done_only",
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    },
                ),
                _responses_event(
                    "response.output_text.done",
                    3,
                    item_id="msg_done_only",
                    output_index=0,
                    content_index=0,
                    text=text,
                    logprobs=[],
                ),
                _responses_event(
                    "response.output_item.done",
                    4,
                    output_index=0,
                    item=output_item,
                ),
                _response_event(
                    "response.completed",
                    5,
                    response_id=response_id,
                    status="completed",
                    output=[output_item],
                ),
            ]
        )
    else:
        raise ValueError(f"unknown successful stream scenario: {scenario}")
    return b"".join(frames)


def _unsafe_admission_overload_stream_bytes(scenario: str) -> bytes:
    response_id = "resp_unsafe_admission"
    frames = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        )
    ]
    overload = {
        "code": "server_error",
        "message": "The selected model is at capacity.",
    }
    if scenario == "unsupported_lifecycle_extension":
        frames.extend(
            [
                _responses_event(
                    "response.in_progress",
                    2,
                    response={
                        "id": response_id,
                        "object": "response",
                        "status": "in_progress",
                        "model": "gpt-5.4",
                        "output": [],
                        "created_at": 0,
                        "parallel_tool_calls": False,
                        "tool_choice": "auto",
                        "tools": [],
                        "future_lifecycle_state": {"opaque": "not admitted"},
                    },
                ),
                _response_event(
                    "response.failed",
                    3,
                    response_id=response_id,
                    status="failed",
                    error=overload,
                ),
            ]
        )
    elif scenario == "mismatched_response_identity":
        frames.append(
            _response_event(
                "response.failed",
                2,
                response_id="resp_other",
                status="failed",
                error=overload,
            )
        )
    elif scenario == "mismatched_output_index":
        frames.extend(
            [
                _responses_event(
                    "response.output_item.added",
                    2,
                    output_index=0,
                    item={
                        "id": "rsn_associated",
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                        "content": [],
                    },
                ),
                _responses_event(
                    "response.reasoning_text.delta",
                    3,
                    item_id="rsn_associated",
                    output_index=1,
                    content_index=0,
                    delta="unassociated",
                ),
                _sse(
                    "error",
                    {
                        "type": "error",
                        "sequence_number": 4,
                        "code": "server_is_overloaded",
                        "message": "The selected model is at capacity.",
                    },
                ),
                _response_event(
                    "response.failed",
                    5,
                    response_id=response_id,
                    status="failed",
                    error=overload,
                ),
            ]
        )
    elif scenario == "unhashable_output_item_type":
        frames.extend(
            [
                _responses_event(
                    "response.output_item.added",
                    2,
                    output_index=0,
                    item={
                        "id": "fc_1",
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "lookup",
                        "arguments": "",
                        "status": "in_progress",
                    },
                ),
                _responses_event(
                    "response.output_item.done",
                    3,
                    output_index=0,
                    item={"id": "fc_1", "type": []},
                ),
                _response_event(
                    "response.failed",
                    4,
                    response_id=response_id,
                    status="failed",
                    error=overload,
                ),
            ]
        )
    elif scenario in {
        "malformed_failed_snapshot_non_list",
        "malformed_failed_snapshot_null_item",
    }:
        failed_response = {
            "id": response_id,
            "object": "response",
            "status": "failed",
            "model": "gpt-5.4",
            "output": (
                None
                if scenario == "malformed_failed_snapshot_non_list"
                else [None]
            ),
            "error": overload,
        }
        frames.append(
            _responses_event(
                "response.failed",
                2,
                response=failed_response,
            )
        )
    elif scenario == "conflicting_event_payload_type":
        frames.extend(
            [
                _sse(
                    "response.in_progress",
                    {
                        "type": "response.created",
                        "sequence_number": 2,
                        "response": {
                            "id": response_id,
                            "object": "response",
                            "status": "in_progress",
                            "model": "gpt-5.4",
                            "output": [],
                            "created_at": 0,
                            "parallel_tool_calls": False,
                            "tool_choice": "auto",
                            "tools": [],
                        },
                    },
                ),
                _response_event(
                    "response.failed",
                    3,
                    response_id=response_id,
                    status="failed",
                    error=overload,
                ),
            ]
        )
    else:
        raise ValueError(f"unknown unsafe admission scenario: {scenario}")
    return b"".join(frames)


def _unsafe_held_overflow_stream_bytes(scenario: str) -> bytes:
    response_id = "resp_held_overflow"
    frames = [
        _response_event(
            "response.created",
            1,
            response_id=response_id,
            status="in_progress",
        ),
        _responses_event(
            "response.output_item.added",
            2,
            output_index=0,
            item={
                "id": "msg_held_overflow",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        ),
    ]
    if scenario == "committing_frame":
        frames.append(
            _responses_event(
                "response.output_text.delta",
                3,
                item_id="msg_held_overflow",
                output_index=0,
                content_index=0,
                delta="must_not_escape",
            )
        )
    elif scenario == "malformed_frame":
        frames.append(
            b"event: response.output_text.delta\ndata: {malformed}\n\n"
        )
    else:
        raise ValueError(f"unknown held-overflow scenario: {scenario}")
    frames.extend(
        [
            _sse(
                "error",
                {
                    "type": "error",
                    "sequence_number": 4,
                    "code": "server_is_overloaded",
                    "message": "The selected model is at capacity.",
                },
            ),
            _response_event(
                "response.failed",
                5,
                response_id=response_id,
                status="failed",
                error={
                    "code": "server_error",
                    "message": "The selected model is at capacity.",
                },
            ),
        ]
    )
    return b"".join(frames)


def _responses_event(event_type: str, sequence: int, **fields: Any) -> bytes:
    return _sse(
        event_type,
        {"type": event_type, "sequence_number": sequence, **fields},
        ensure_ascii=False,
    )


def _response_event(
    event_type: str,
    sequence: int,
    *,
    response_id: str,
    status: str,
    output: Optional[list[dict[str, Any]]] = None,
    error: Optional[dict[str, Any]] = None,
) -> bytes:
    response: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "status": status,
        "model": "gpt-5.4",
        "output": output or [],
        "created_at": 0,
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }
    if error is not None:
        response["error"] = error
    return _responses_event(event_type, sequence, response=response)


def _committed_overload_stream_bytes(scenario: str) -> tuple[bytes, str]:
    response_id = "resp_committed"
    overload = {
        "code": "server_error",
        "message": "The selected model is at capacity.",
    }
    frames = [
        _response_event(
            "response.created", 1,
            response_id=response_id, status="in_progress",
        )
    ]

    def failed(sequence: int, output: Optional[list[dict[str, Any]]] = None) -> bytes:
        return _response_event(
            "response.failed",
            sequence,
            response_id=response_id,
            status="failed",
            output=output,
            error=overload,
        )

    if scenario == "text":
        marker = "Committed \u6771\u4eac"
        frames += [
            _responses_event(
                "response.output_item.added",
                2,
                output_index=0,
                item={
                    "id": "msg_committed", "type": "message",
                    "role": "assistant", "status": "in_progress", "content": [],
                },
            ),
            _responses_event(
                "response.output_text.delta",
                3,
                item_id="msg_committed",
                output_index=0,
                content_index=0,
                delta=marker,
            ),
            failed(4),
        ]
    elif scenario == "tool_arguments":
        marker = '{"city":"\u6771'
        frames += [
            _responses_event(
                "response.output_item.added",
                2,
                output_index=0,
                item={
                    "id": "fc_committed", "type": "function_call",
                    "call_id": "call_committed", "name": "get_weather",
                    "arguments": "", "status": "in_progress",
                },
            ),
            _responses_event(
                "response.function_call_arguments.delta",
                3,
                item_id="fc_committed", output_index=0, delta=marker,
            ),
            _responses_event(
                "response.function_call_arguments.done",
                4,
                item_id="fc_committed", output_index=0,
                arguments='{"city":"\u6771\u4eac"}',
            ),
            failed(5),
        ]
    elif scenario in {
        "failed_snapshot_text",
        "failed_snapshot_tool",
        "failed_snapshot_empty_tool",
        "failed_snapshot_provider_item",
    }:
        if scenario == "failed_snapshot_text":
            marker = "Snapshot \u6771\u4eac"
            output = [{
                "id": "msg_snapshot", "type": "message", "role": "assistant",
                "status": "completed",
                "content": [{
                    "type": "output_text", "text": marker, "annotations": [],
                }],
            }]
        elif scenario == "failed_snapshot_tool":
            marker = '{"city":"\u6771\u4eac"}'
            output = [{
                "id": "fc_snapshot", "type": "function_call",
                "call_id": "call_snapshot", "name": "get_weather",
                "arguments": marker, "status": "completed",
            }]
        elif scenario == "failed_snapshot_empty_tool":
            marker = "call_empty_snapshot"
            output = [{
                "id": "fc_empty_snapshot", "type": "function_call",
                "call_id": marker, "name": "get_weather",
                "arguments": "", "status": "completed",
            }]
        elif scenario == "failed_snapshot_provider_item":
            marker = "web_search_snapshot"
            output = [{
                "id": marker, "type": "web_search_call",
                "status": "completed",
                "action": {
                    "type": "search",
                    "query": "weather in Tokyo",
                },
            }]
        frames.append(failed(2, output))
    elif scenario == "unknown_event":
        marker = "opaque \u6771\u4eac"
        frames += [
            _responses_event(
                "response.future_event", 2,
                response_id=response_id, opaque=marker,
            ),
            failed(3),
        ]
    elif scenario == "provider_execution_event":
        marker = "mcp_1"
        frames += [
            _responses_event(
                "response.mcp_call.in_progress", 2,
                item_id=marker, output_index=0, server_label="weather",
            ),
            failed(3),
        ]
    elif scenario == "provider_execution_capability":
        marker = response_id
        frames.append(failed(2))
    else:
        raise ValueError(f"unknown committed stream scenario: {scenario}")
    return b"".join(frames), marker


def _responses_sse_payloads(body: bytes) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for line in body.splitlines():
        if not line.startswith(b"data: "):
            continue
        data = line[len(b"data: ") :]
        if data == b"[DONE]":
            continue
        try:
            payload = json.loads(data)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


def _assert_committed_marker_is_preserved(
    payloads: list[dict[str, Any]], scenario: str, marker: str
) -> None:
    if scenario == "text":
        assert any(
            payload.get("type") == "response.output_text.delta"
            and payload.get("delta") == marker
            for payload in payloads
        )
    elif scenario == "tool_arguments":
        assert any(
            payload.get("type") == "response.function_call_arguments.delta"
            and payload.get("delta") == marker
            for payload in payloads
        )
        assert any(
            payload.get("type") == "response.function_call_arguments.done"
            and payload.get("arguments") == '{"city":"\u6771\u4eac"}'
            for payload in payloads
        )
    elif scenario == "failed_snapshot_text":
        assert any(
            item.get("type") == "message"
            and any(
                isinstance(content, dict) and content.get("text") == marker
                for content in item.get("content", [])
            )
            for item in _failed_snapshot_output_items(payloads)
        )
    elif scenario == "failed_snapshot_tool":
        assert any(
            item.get("type") == "function_call"
            and item.get("arguments") == marker
            for item in _failed_snapshot_output_items(payloads)
        )
    elif scenario == "failed_snapshot_empty_tool":
        assert any(
            item.get("type") == "function_call"
            and item.get("call_id") == marker
            and item.get("arguments") == ""
            and item.get("status") == "completed"
            for item in _failed_snapshot_output_items(payloads)
        )
    elif scenario == "failed_snapshot_provider_item":
        assert any(
            item.get("type") == "web_search_call"
            and item.get("id") == marker
            and item.get("status") == "completed"
            for item in _failed_snapshot_output_items(payloads)
        )
    elif scenario == "unknown_event":
        assert any(
            payload.get("type") == "response.future_event"
            and payload.get("opaque") == marker
            for payload in payloads
        )
    elif scenario == "provider_execution_event":
        assert any(
            payload.get("type") == "response.mcp_call.in_progress"
            and payload.get("item_id") == marker
            for payload in payloads
        )
    elif scenario == "provider_execution_capability":
        assert any(
            payload.get("type") == "response.failed"
            and isinstance(payload.get("response"), dict)
            and payload["response"].get("id") == marker
            for payload in payloads
        )
    else:
        raise AssertionError(f"unknown committed marker scenario: {scenario}")


def _failed_snapshot_output_items(
    payloads: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        item
        for payload in payloads
        if payload.get("type") == "response.failed"
        and isinstance(payload.get("response"), dict)
        for item in payload["response"].get("output", [])
        if isinstance(item, dict)
    ]


def _assert_provider_overload_terminal(
    body: bytes,
    *,
    expected_code: str = "server_error",
) -> bool:
    for payload in _responses_sse_payloads(body):
        if payload.get("type") != "response.failed":
            continue
        response = payload.get("response")
        if not isinstance(response, dict):
            continue
        error = response.get("error")
        if (
            isinstance(error, dict)
            and error.get("code") == expected_code
            and "selected model is at capacity"
            in str(error.get("message", "")).lower()
        ):
            return True


    return False


def _reasoning_overload_stream_chunks(*, ensure_ascii: bool) -> list[bytes]:
    return [
        _sse(
            "response.created",
            {"type": "response.created", "sequence_number": 1,
             "response": {
                 "id": "resp_1", "object": "response",
                 "status": "in_progress", "model": "gpt-5.4",
                 "output": [],
                 "created_at": 0, "parallel_tool_calls": False,
                 "tool_choice": "auto", "tools": []}},
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "response.in_progress",
            {"type": "response.in_progress", "sequence_number": 2,
             "response": {
                 "id": "resp_1", "object": "response",
                 "status": "in_progress", "model": "gpt-5.4",
                 "output": [],
                 "created_at": 0, "parallel_tool_calls": False,
                 "tool_choice": "auto", "tools": []}},
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "response.output_item.added",
            {"type": "response.output_item.added", "sequence_number": 3,
             "output_index": 0, "item": {
                 "id": "msg_empty", "type": "message", "role": "assistant",
                 "status": "in_progress", "content": []}},
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "response.output_item.added",
            {"type": "response.output_item.added", "sequence_number": 4,
             "output_index": 1, "item": {
                 "id": "fc_empty", "type": "function_call",
                 "call_id": "call_empty", "name": "get_weather",
                 "arguments": "", "status": "in_progress"}},
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "response.output_item.added",
            {"type": "response.output_item.added", "sequence_number": 5,
             "output_index": 2,
             "item": {"id": "rsn_1", "type": "reasoning",
                      "status": "in_progress", "summary": [],
                      "content": []}},
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "response.reasoning_text.delta",
            {"type": "response.reasoning_text.delta", "sequence_number": 6,
             "item_id": "rsn_1", "output_index": 2, "content_index": 0,
             "delta": _RSON_REASONING_DELTA},
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "response.reasoning_summary_part.added",
            {
                "type": "response.reasoning_summary_part.added",
                "sequence_number": 7,
                "item_id": "rsn_1",
                "output_index": 2,
                "summary_index": 0,
                "part": {
                    "type": "summary_text",
                    "text": "A valid summary part has no part id.",
                },
            },
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "error",
            {"type": "error", "sequence_number": 8,
             "code": "server_is_overloaded",
             "message": "The selected model is at capacity."},
            ensure_ascii=ensure_ascii,
        ),
        _sse(
            "response.failed",
            {"type": "response.failed", "sequence_number": 9,
             "response": {
                 "id": "resp_1", "object": "response",
                 "status": "failed", "model": "gpt-5.4",
                 "output": [],
                 "created_at": 0, "parallel_tool_calls": False,
                 "tool_choice": "auto", "tools": [],
                 "error": {"code": "server_error",
                           "message": "The selected model is at capacity."}}},
            ensure_ascii=ensure_ascii,
        ),
    ]


def _reasoning_overload_stream_bytes(*, ensure_ascii: bool) -> bytes:
    return b"".join(_reasoning_overload_stream_chunks(ensure_ascii=ensure_ascii))


def _reasoning_delta_utf8_split(buf: bytes) -> int:
    """Split inside the UTF-8 encoding of \u2026 (e2 80 a6)."""
    return _utf8_split_offset(buf, "\u2026")


def _utf8_split_offset(buf: bytes, value: str) -> int:
    encoded = value.encode("utf-8")
    offset = buf.find(encoded)
    assert offset >= 0, f"{value!r} byte sequence not found in stream"
    return offset + 1


def _chunks_for_read_mode(
    buf: bytes, read_mode: str, utf8_split: int,
) -> list[bytes]:
    if read_mode == "coalesced":
        return [buf]
    if read_mode == "utf8_split":
        return [buf[:utf8_split], buf[utf8_split:]]
    if read_mode == "delimiter_split":
        # Split between the two newline bytes of the second SSE delimiter.
        second_nl = buf.find(b"\n\n", buf.find(b"\n\n") + 2)
        return [buf[: second_nl + 1], buf[second_nl + 1 :]]
    raise ValueError(f"unknown read_mode: {read_mode}")

@pytest.mark.asyncio
async def test_p11r1_staged_portable_transition_uses_cas_before_ordinary_refresh() -> None:
    """P11-R1: staged portable transition runs rebind (CAS) instead of ordinary refresh.

    When disposition is COMPLETED and a staged canonical_owner_transition is
    present, the portable CAS must be the accepted-completion owner mutation
    and the ordinary mutable refresh must NOT be called.
    """
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesWireDisposition,
    )

    rebind_calls: list[dict[str, Any]] = []
    ordinary_calls: list[dict[str, Any]] = []

    async def _record_rebind(**kwargs: Any) -> MagicMock:
        rebind_calls.append(dict(kwargs))
        result = MagicMock()
        result.outcome = sa.SessionOwnerMutationOutcome.PROMOTED
        result.session_identity = kwargs.get("session_identity")
        result.cache_key = "ck-p11r1"
        return result

    async def _record_ordinary(request=None, **kwargs: Any) -> MagicMock:
        ordinary_calls.append({"disposition": kwargs.get("disposition")})
        result = MagicMock()
        result.outcome = sa.SessionOwnerMutationOutcome.RELEASED
        return result

    mock_request = MagicMock(spec=Request)
    mock_request.state = SimpleNamespace()
    staged_transition: dict[str, Any] = {
        "session_identity": "sess-p11r1",
        "source_owner_id": "owner-src",
        "source_attributes": {
            "provider": "openai",
            "model": "gpt-5.6-sol",
            "route_family": "codex_oauth",
            "endpoint_contract": "openai_responses",
            "state_format": "openai_responses",
            "account_hash": "acct-src",
            "account_label": "source",
            "account_lane": "lane-a",
        },
        "destination_attributes": {
            "provider": "openai",
            "model": "gpt-5.6-sol",
            "route_family": "codex_oauth",
            "endpoint_contract": "openai_responses",
            "state_format": "openai_responses",
            "account_hash": "acct-dst",
            "account_label": "destination",
            "account_lane": "lane-a",
        },
        "authorization": "codex_oauth_portable_account_failover",
        "failover_ordinal": 1,
    }
    setattr(
        mock_request.state,
        "_aawm_native_openai_responses_affinity_commitment",
        {"canonical_owner_transition": staged_transition},
    )

    mock_lease = MagicMock()
    mock_lease.released = False
    mock_lease.promoted = False
    mock_lease.wire_disposition = None
    mock_lease.wire_terminal_pending = True

    mock_receipt = MagicMock()

    with patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=mock_lease,
    ), patch.object(
        sa,
        "rebind_session_owner_for_portable_failover",
        side_effect=_record_rebind,
    ), patch.object(
        sa,
        "finalize_session_owner_lease_on_wire_disposition",
        side_effect=_record_ordinary,
    ), patch.object(
        sa,
        "session_owner_lease_is_release_only",
        return_value=False,
    ), patch.object(
        sa,
        "_session_owner_lease_release_invariant",
        return_value=None,
    ), patch.object(
        sa,
        "record_session_owner_continuity_receipt",
        new=mock_receipt,
    ), patch.object(
        pte,
        "_finalize_native_openai_responses_legacy_affinity",
        new_callable=AsyncMock,
    ):
        await pte._finalize_native_openai_responses_owner_wire_disposition(
            request=mock_request,
            disposition=OpenAIResponsesWireDisposition.COMPLETED,
            trace=None,
        )

    assert len(rebind_calls) == 1, f"rebind not called once: {rebind_calls}"
    assert rebind_calls[0]["session_identity"] == "sess-p11r1"
    assert rebind_calls[0]["source_owner_id"] == "owner-src"
    assert rebind_calls[0]["authorization"] == "codex_oauth_portable_account_failover"
    assert rebind_calls[0]["failover_ordinal"] == 1
    assert not ordinary_calls, (
        "ordinary finalize_session_owner_lease_on_wire_disposition was called"
    )
    mock_receipt.assert_called_once()
    assert mock_receipt.call_args.kwargs["phase"] == "owner_finalize"
    assert mock_receipt.call_args.kwargs["source"] == "wire_terminal"
    assert mock_receipt.call_args.kwargs["outcome"] == "promoted"


@pytest.mark.asyncio
async def test_p11r1_no_staged_transition_uses_ordinary_refresh() -> None:
    """P11-R1: without a staged transition, ordinary refresh still runs normally."""
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesWireDisposition,
    )

    ordinary_calls: list[dict[str, Any]] = []

    async def _record_ordinary(request=None, **kwargs: Any) -> MagicMock:
        ordinary_calls.append({"disposition": kwargs.get("disposition")})
        result = MagicMock()
        result.outcome = sa.SessionOwnerMutationOutcome.RELEASED
        return result

    mock_request = MagicMock(spec=Request)
    mock_request.state = SimpleNamespace()

    mock_lease = MagicMock()
    mock_lease.released = False
    mock_lease.promoted = False
    mock_lease.wire_disposition = None
    mock_lease.wire_terminal_pending = True

    with patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=mock_lease,
    ), patch.object(
        sa,
        "finalize_session_owner_lease_on_wire_disposition",
        side_effect=_record_ordinary,
    ), patch.object(
        sa,
        "session_owner_lease_is_release_only",
        return_value=False,
    ), patch.object(
        sa,
        "_session_owner_lease_release_invariant",
        return_value=None,
    ), patch.object(
        pte,
        "_finalize_native_openai_responses_legacy_affinity",
        new_callable=AsyncMock,
    ):
        await pte._finalize_native_openai_responses_owner_wire_disposition(
            request=mock_request,
            disposition=OpenAIResponsesWireDisposition.COMPLETED,
            trace=None,
        )

    assert len(ordinary_calls) == 1, f"ordinary not called exactly once: {ordinary_calls}"


@pytest.mark.asyncio
async def test_p11r1_non_completed_disposition_always_uses_ordinary_refresh() -> None:
    """P11-R1: FAILED disposition always uses ordinary refresh, even with staged transition."""
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesWireDisposition,
    )

    ordinary_calls: list[dict[str, Any]] = []

    async def _record_ordinary(request=None, **kwargs: Any) -> MagicMock:
        ordinary_calls.append({"disposition": kwargs.get("disposition")})
        result = MagicMock()
        result.outcome = sa.SessionOwnerMutationOutcome.RELEASED
        return result

    mock_request = MagicMock(spec=Request)
    mock_request.state = SimpleNamespace()
    staged_transition: dict[str, Any] = {
        "session_identity": "sess-p11r1",
        "source_owner_id": "owner-src",
        "source_attributes": {
            "provider": "openai",
            "model": "gpt-5.6-sol",
            "route_family": "codex_oauth",
            "endpoint_contract": "openai_responses",
            "state_format": "openai_responses",
            "account_hash": "acct-src",
            "account_label": "source",
            "account_lane": "lane-a",
        },
        "destination_attributes": {
            "provider": "openai",
            "model": "gpt-5.6-sol",
            "route_family": "codex_oauth",
            "endpoint_contract": "openai_responses",
            "state_format": "openai_responses",
            "account_hash": "acct-dst",
            "account_label": "destination",
            "account_lane": "lane-a",
        },
        "authorization": "codex_oauth_portable_account_failover",
        "failover_ordinal": 1,
    }
    setattr(
        mock_request.state,
        "_aawm_native_openai_responses_affinity_commitment",
        {"canonical_owner_transition": staged_transition},
    )

    mock_lease = MagicMock()

    with patch.object(
        sa,
        "get_request_session_owner_lease",
        return_value=mock_lease,
    ), patch.object(
        sa,
        "finalize_session_owner_lease_on_wire_disposition",
        side_effect=_record_ordinary,
    ), patch.object(
        sa,
        "session_owner_lease_is_release_only",
        return_value=False,
    ), patch.object(
        pte,
        "_finalize_native_openai_responses_legacy_affinity",
        new_callable=AsyncMock,
    ):
        await pte._finalize_native_openai_responses_owner_wire_disposition(
            request=mock_request,
            disposition=OpenAIResponsesWireDisposition.FAILED,
            trace=None,
        )

    assert len(ordinary_calls) == 1, (
        f"ordinary not called exactly once for FAILED: {ordinary_calls}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("failures", "provider_tools"), [(1, False), (3, False), (1, True)])
async def test_precommit_read_timeout_uses_bounded_transport_retry(monkeypatch, failures, provider_tools):
    class TimeoutStream(_ClosableAsyncByteStream):
        async def __aiter__(self):
            yield _responses_event("response.created", 0, response={
                "id": "resp_timed_out", "status": "in_progress", "output": [],
                "access_programs": None,
            })
            raise httpx.ReadTimeout("upstream socket idle")

    ordinary_sleep = AsyncMock()
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._passthrough_hidden_retry_sleep",
        ordinary_sleep,
    )
    streams = [TimeoutStream([]) for _ in range(failures)]
    if failures == 1:
        streams.append(_ClosableAsyncByteStream(_replacement_success_stream_chunks()))
    body = {"model": "gpt-5.4", "input": "continue"}
    if provider_tools:
        body["tools"] = [{"type": "web_search"}]
    result, client, sends, used = await _start_openai_responses_stream(
        monkeypatch, streams, custom_body=body,
    )
    try:
        from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
        pte.OpenAIAlphaCapacityRetryCoordinator.sleep_with_wakeup.assert_not_awaited()
        assert len(sends) == (1 if provider_tools else 2 if failures == 1 else 3)
        if provider_tools:
            assert isinstance(result, ProxyException)
            ordinary_sleep.assert_not_awaited()
        elif failures == 1:
            assert not isinstance(result, Exception)
            payloads = _responses_sse_payloads(
                b"".join([bytes(chunk) async for chunk in result.body_iterator])
            )
            assert sum(p.get("type") == "response.completed" for p in payloads) == 1
            assert not any(p.get("type") == "response.failed" for p in payloads)
            assert not any(p.get("response", {}).get("id") == "resp_timed_out" for p in payloads)
        else:
            assert isinstance(result, ProxyException)
        assert all(stream.close_calls == 1 for stream in used[:failures])
    finally:
        for stream in used:
            await stream.aclose()
        await client.aclose()


def _rejected_setup_stream_frames(case: str, success: bool) -> list[bytes]:
    setup = {
        "id": "resp_replacement", "status": "in_progress", "output": [],
    }
    if case.startswith("unknown"):
        key = "private_token_identifier" if case == "unknown_identifier" else "private/" + "秘密" * 500 + "\nkey"
        setup[key] = "private_payload_value"
    elif case == "invalid_type":
        setup["output"] = "private_payload_value"
    elif case == "invalid_value":
        setup["access_programs"] = {}
    elif case == "nonzero_usage":
        setup["tool_usage"] = {
            "image_gen": {
                "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                "input_tokens_details": {"text_tokens": 0, "image_tokens": 0},
                "output_tokens_details": {"text_tokens": 0, "image_tokens": 0},
            },
            "web_search": {"num_requests": 1},
        }
    elif case == "missing_field":
        setup["tool_usage"] = {"web_search": {"num_requests": 0}}

    frames = [_responses_event("response.created", 0, response=setup)]
    if success:
        frames += _replacement_success_stream_chunks()[1:]
    else:
        # A later failure is terminal for this diagnostic-only test.  Its
        # provider metadata remains opaque to replay admission.
        failed = {"id": "resp_replacement", "status": "failed", "output": [],
                  "moderation": {"private_payload_value": True},
                  "error": {"code": "invalid_request_error", "type": "invalid_request_error", "message": "The upstream rejected the request."}}
        frames.append(_responses_event("response.failed", 1, response=failed))
    return frames


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "success", "broken_capture", "expected_field", "expected_reason"),
    [
        ("invalid_type", False, False, "$.response.output", "invalid_type"),
        ("unknown_identifier", True, False, None, None),
        ("safe", True, False, None, None),
    ],
)
async def test_setup_rejection_diagnostic_follows_final_outcome(
    monkeypatch, case, success, broken_capture, expected_field, expected_reason,
):
    """Real send and ASGI finalization export the first safe diagnostic only."""
    from litellm.proxy.pass_through_endpoints import streaming_handler as sh

    emitted = []
    monkeypatch.setattr(sh, "_emit_aawm_terminal_error", lambda context, **_kw: emitted.append(dict(context)) or True)
    success_callback = AsyncMock(return_value="success")
    monkeypatch.setattr(sh.PassThroughStreamingHandler, "_dispatch_streaming_success_callbacks", success_callback)
    if broken_capture:
        monkeypatch.setattr(sh, "record_responses_replay_rejection", MagicMock(side_effect=RuntimeError("capture unavailable")))
    result, client, sends, used = await _start_openai_responses_stream(
        monkeypatch, [_ClosableAsyncByteStream([b"".join(_rejected_setup_stream_frames(case, success))])],
    )
    body = []

    async def send(message):
        if message["type"] == "http.response.body":
            body.append(message.get("body", b""))

    try:
        assert not isinstance(result, Exception)
        await result({"type": "http", "asgi": {"spec_version": "2.4"}}, AsyncMock(), send)
        assert len(sends) == 1
        payloads = _responses_sse_payloads(b"".join(body))
        assert sum(p.get("type") == ("response.completed" if success else "response.failed") for p in payloads) == 1
        if success:
            success_callback.assert_awaited_once()
            context = success_callback.await_args.kwargs["kwargs"]["litellm_params"]["metadata"]
        else:
            assert len(emitted) == 1
            context = emitted[0]
            if expected_field is not None:
                assert context["replay_commitment_reason"] == "unknown_semantics"
                assert context["replay_commitment_event_type"] == "response.created"
        diagnostic = {k: context[k] for k in ("replay_rejected_field", "replay_rejection_reason") if k in context}
        assert diagnostic == ({} if expected_field is None else {
            "replay_rejected_field": expected_field,
            "replay_rejection_reason": expected_reason,
        })
        encoded = json.dumps(diagnostic).encode("ascii")
        assert len(encoded) <= 256
        assert b"private" not in encoded
        if diagnostic:
            assert len(expected_field) <= 128
            assert len(expected_field.split(".")) <= 8
    finally:
        for stream in used:
            await stream.aclose()
        await client.aclose()


@pytest.mark.parametrize("event_type", ["response.created", "response.in_progress"])
def test_additive_response_fields_remain_replay_safe(event_type):
    """Provider metadata additions do not block a lifecycle replay decision."""
    pipeline = ResponsesEventPipeline()
    event = pipeline.adopt_event(
        {
            "type": event_type,
            "sequence_number": 0,
            "response": {
                "id": "resp_extension",
                "status": "in_progress",
                "output": [],
                "provider_response_state": "opaque",
            },
        },
        event_type=event_type,
    )
    rejection = {}

    assert PassThroughStreamingHandler._inspect_responses_events(
        event, rejection
    ) == ("lifecycle", None, None, None)
    assert rejection == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", ["client_disconnect", "client_send_error", "task_cancelled"])
async def test_responses_asgi_disconnect_preserves_transport_origin(abort):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesStreamingResponse,
        OpenAIResponsesWireCoordinator,
        OpenAIResponsesWireTrace,
    )

    body_sent = asyncio.Event()
    source_closed = asyncio.Event()
    stopped = asyncio.Event()
    snapshots = []

    async def source():
        try:
            yield _response_event("response.created", 0, response_id="resp_disconnect", status="in_progress")
            await stopped.wait()
        finally:
            source_closed.set()

    trace = OpenAIResponsesWireTrace()
    coordinator = OpenAIResponsesWireCoordinator(source(), trace=trace)
    trace._finalize_transport = coordinator.finalize_transport

    async def record(snapshot):
        snapshots.append(snapshot)

    trace.register_post_finalization_callback(record)
    response = OpenAIResponsesStreamingResponse(coordinator, wire_trace=trace)

    async def receive():
        await body_sent.wait()
        if abort == "client_disconnect":
            return {"type": "http.disconnect"}
        await stopped.wait()

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            body_sent.set()
            if abort == "client_send_error":
                raise BrokenPipeError("peer closed the response socket")

    spec = "2.4" if abort == "client_send_error" else "2.3"
    task = asyncio.create_task(response({"type": "http", "asgi": {"spec_version": spec}}, receive, send))
    await asyncio.wait_for(body_sent.wait(), timeout=2)
    if abort == "task_cancelled":
        task.cancel()
    if abort == "client_disconnect":
        await asyncio.wait_for(task, timeout=2)
    elif abort == "client_send_error":
        from starlette.requests import ClientDisconnect
        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(task, timeout=2)
    else:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
    assert source_closed.is_set()
    assert len(snapshots) == 1
    assert snapshots[0]["disposition"] == ("cancelled" if abort == "task_cancelled" else "disconnected")
    assert snapshots[0]["cancellation_origin"] == abort
    assert snapshots[0]["terminal_sent"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("commitment", "provider"),
    [
        ("before_start", "xai"),
        ("after_start_before_terminal", "xai"),
        ("after_delivered_completion", "xai"),
        ("after_delivered_completion", "opencode_go"),
    ],
)
async def test_deferred_owner_renewal_failure_respects_response_commitment(
    monkeypatch,
    commitment,
    provider,
):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesStreamingResponse,
        wrap_openai_responses_stream,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    renewal = asyncio.get_running_loop().create_future()

    def fail_renewal():
        renewal.set_exception(
            sa.SessionOwnerLeaseRenewalError(
                session_identity="session-renewal",
                reason="reservation renewal failed",
            )
        )

    async def source():
        yield _response_event(
            "response.created",
            1,
            response_id="resp_owner_renewal",
            status="in_progress",
        )
        if commitment == "after_start_before_terminal":
            fail_renewal()
            await asyncio.Event().wait()
        if commitment == "after_delivered_completion":
            yield _response_event(
                "response.completed",
                2,
                response_id="resp_owner_renewal",
                status="completed",
            )

    processed_chunks, trace = wrap_openai_responses_stream(source())
    delivered = AsyncMock()
    trace.register_post_finalization_callback(delivered)
    response = OpenAIResponsesStreamingResponse(
        processed_chunks,
        wire_trace=trace,
        media_type="text/event-stream",
    )
    if commitment == "after_delivered_completion":
        response._aawm_responses_validation_state = {
            "complete": True,
            "valid": True,
            "terminal_seen": True,
            "terminal_status": "completed",
        }
    request = _responses_request({"model": "gpt-5.4"})
    request.state.aawm_openai_candidate_context = {
        "provider": provider,
        "route_family": (
            "codex_grok_native_responses_adapter"
            if provider == "xai"
            else "codex_opencode_go_adapter"
        ),
    }
    lease = sa.SessionOwnerLease(
        session_identity="session-renewal",
        cache_key="owner-renewal",
        reservation_token="reservation-token",
        held_reservation=True,
        decision=sa.SessionOwnerGuardDecision.UNOWNED_RESERVED.value,
        attributes=request.state.aawm_openai_candidate_context,
    )
    released = sa.SessionOwnerMutationResult(
        outcome=sa.SessionOwnerMutationOutcome.RELEASED,
        session_identity=lease.session_identity,
        cache_key=lease.cache_key,
        reservation_token=lease.reservation_token,
    )
    release = AsyncMock(return_value=released)
    success_finalizer = AsyncMock()
    monkeypatch.setattr(sa, "start_session_owner_lease_renewal", lambda _: renewal)
    monkeypatch.setattr(sa, "finalize_session_owner_lease_on_failure", release)
    monkeypatch.setattr(
        sa,
        "_emit_session_owner_redispatch_observability",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        sa,
        "_register_session_owner_inbound_access_log_replacement",
        lambda _request: None,
    )
    assert sa.bind_deferred_session_owner_lease_to_streaming_response(
        response,
        request=request,
        lease=lease,
        success_finalizer=success_finalizer,
    )
    messages = []

    async def send(message):
        messages.append(message)
        body = message.get("body", b"")
        if commitment == "after_delivered_completion" and b"event: response.completed" in body:
            fail_renewal()

    if commitment == "before_start":
        fail_renewal()
    error = None
    try:
        await asyncio.wait_for(
            response({"type": "http", "asgi": {"spec_version": "2.4"}}, AsyncMock(), send),
            timeout=2,
        )
    except HTTPException as exc:
        error = exc

    body = b"".join(message.get("body", b"") for message in messages)
    starts = [
        message for message in messages if message["type"] == "http.response.start"
    ]
    success_finalizer.assert_not_awaited()
    release.assert_awaited_once()
    if commitment == "before_start":
        assert isinstance(error, HTTPException)
        assert error.status_code == 409
        assert error.detail["error"]["code"] == (
            "aawm_session_owner_redispatch_required"
        )
        assert starts == []
        assert body == b""
        return

    assert error is None
    assert len(starts) == 1
    delivered.assert_awaited_once()
    snapshot = delivered.await_args.args[0]
    assert snapshot["terminal_sent"] and snapshot["done_sent"]
    assert snapshot["disposition"] == (
        "failed" if commitment == "after_start_before_terminal" else "completed"
    )
    payloads = _responses_sse_payloads(body)
    terminals = [
        payload
        for payload in payloads
        if payload.get("type")
        in {"response.completed", "response.failed", "response.incomplete"}
    ]
    assert body.count(b"data: [DONE]") == 1
    if commitment == "after_start_before_terminal":
        assert [payload["type"] for payload in terminals] == ["response.failed"]
        assert terminals[0]["response"]["error"]["code"] == (
            "aawm_session_owner_redispatch_required"
        )
        return

    assert [payload["type"] for payload in terminals] == ["response.completed"]
    assert trace.disposition.value == "completed"
    assert trace.metadata["session_owner_finalization_failure"] == (
        "session_owner_reservation_renewal"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix", "split"),
    [
        (b": keepalive\n\n", False),
        (": ping 東京\r\n\r\n".encode(), True),
        (b"\n\n", False),
    ],
)
async def test_transport_only_frames_preserve_capacity_recovery(monkeypatch, prefix, split):
    """Transport frames preserve retry, original framing, and exactly-once output."""
    failed = prefix + b"".join(_failed_lifecycle_stream())
    recovered = prefix + b"".join(_replacement_success_stream_chunks())
    chunks = [failed[index:index + 1] for index in range(len(failed))] if split else [failed]
    result, client, sends, used = await _start_openai_responses_stream(
        monkeypatch,
        [_ClosableAsyncByteStream(chunks), _ClosableAsyncByteStream([recovered])],
    )
    try:
        assert not isinstance(result, Exception)
        body = b"".join([bytes(chunk) async for chunk in result.body_iterator])
        assert len(sends) == 2
        assert body.startswith(prefix + _replacement_success_stream_chunks()[0])
        if prefix.startswith(b":"):
            assert body.count(prefix) == 1
        payloads = _responses_sse_payloads(body)
        assert sum(p.get("type") == "response.completed" for p in payloads) == 1
        assert sum(p.get("type") == "response.output_text.delta" and p.get("delta") == "Recovered 東京" for p in payloads) == 1
        assert not any(p.get("type") in {"response.failed", "error"} for p in payloads)
        assert not any(p.get("response", {}).get("id") == "resp_failed" for p in payloads)
    finally:
        for stream in used:
            await stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix", "event_type", "field", "reason"),
    [
        (b": private_frame_value\xff\n\n", "unknown_event", "$", "malformed_frame"),
        (b"id: private_frame_value\n\n", "unknown_event", "$.type", "missing_event_type"),
        (_sse("private_frame_value", {"type": "private_frame_value"}), "unknown_event", "$.type", "unsupported_event"),
    ],
)
async def test_unknown_commitment_diagnostics_preserve_replay_guard(
    monkeypatch, tmp_path, prefix, event_type, field, reason,
):
    """JSONL terminal diagnostics identify the first cause without raw values."""
    from litellm._logging import AawmErrorLogFileHandler
    from litellm.proxy.pass_through_endpoints import streaming_handler as sh

    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "keepalive-test")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
    handler = AawmErrorLogFileHandler()
    sh.verbose_proxy_logger.addHandler(handler)
    result, client, sends, used = await _start_openai_responses_stream(
        monkeypatch, [_ClosableAsyncByteStream([prefix + b"".join(_failed_lifecycle_stream())])],
    )

    async def send(_message):
        pass

    try:
        assert not isinstance(result, Exception)
        await result({"type": "http", "asgi": {"spec_version": "2.4"}}, AsyncMock(), send)
        assert len(sends) == 1
        handler.flush()
        logged = (tmp_path / "keepalive-test-error.jsonl").read_text()
        records = [json.loads(line) for line in logged.splitlines()]
        records = [r for r in records if r["message"].startswith("AAWM_TERMINAL_ERROR:")]
        assert len(records) == 1
        context = records[0]["context"]
        assert context["replay_commitment_reason"] == "unknown_semantics"
        assert context["replay_commitment_event_type"] == event_type
        assert context["replay_rejected_field"] == field
        assert context["replay_rejection_reason"] == reason
        assert "private_frame_value" not in logged
    finally:
        sh.verbose_proxy_logger.removeHandler(handler)
        handler.close()
        for stream in used:
            await stream.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("frame", [
    b" \n\n", b" : keepalive\n\n", b"id: 1\n\n", b"retry: 1\n\n",
    b"event: response.metadata\n\n", b"data:\n\n", b"data: {invalid}\n\n",
    b": invalid\xff\n\n", b": incomplete tail",
    b": comment\n" + _sse("response.output_text.delta", {"type": "response.output_text.delta", "delta": "visible"}),
])
async def test_transport_exemption_keeps_other_frames_committed(frame):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        ProviderCallReplayBlocked, ensure_openai_wire_replay_allowed,
    )
    request = _responses_request({"model": "gpt-5.4"})
    response = httpx.Response(200, stream=_ClosableAsyncByteStream([frame]))
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response, request=request, provider_bound_body={"model": "gpt-5.4"},
    )
    try:
        assert failure is None
        with pytest.raises(ProviderCallReplayBlocked):
            ensure_openai_wire_replay_allowed(request)
        _ = b"".join([chunk async for chunk in peeked.aiter_bytes()])
    finally:
        await peeked.aclose()
        await response.aclose()


@pytest.mark.asyncio
async def test_provider_capacity_retry_can_cross_provisional_execution_commitment():
    """A provider-confirmed pre-first-byte capacity failure gets one retry."""

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        authorize_capacity_recovery_replay,
        ensure_openai_wire_replay_allowed,
        get_or_create_openai_provider_call_ledger,
        get_request_openai_wire_commitment,
        is_openai_wire_replay_prohibited,
        publish_responses_replay_commitment,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.pre_commit_retry import (
        OpenAIAlphaCapacityRetryCoordinator,
    )

    request = _responses_request({"model": "gpt-5.4"})
    target = "https://api.openai.com/v1/responses"
    candidate_context = {
        "provider": "openai",
        "model": "gpt-5.4",
        "account_hash": "account-hash",
        "lane_key": "codex-oauth:account1:account-hash",
    }
    ledger = get_or_create_openai_provider_call_ledger(
        request,
        custom_llm_provider="openai",
        target=target,
    )
    assert ledger is not None
    ledger.reserve(
        target=target,
        candidate_context=candidate_context,
        prior_response_closed=True,
    )
    coordinator = OpenAIAlphaCapacityRetryCoordinator(
        target_identity=target,
        account_context=candidate_context,
    )
    authorize_capacity_recovery_replay(request)
    assert ledger.authorize_capacity_retry(
        target=target,
        candidate_context=candidate_context,
        deadline_at_monotonic=coordinator.deadline_at_monotonic,
    )
    publish_responses_replay_commitment(
        request,
        reason="provider_execution_possible",
    )
    commitment = get_request_openai_wire_commitment(request)
    assert is_openai_wire_replay_prohibited(commitment)
    assert not is_openai_wire_replay_prohibited(commitment, ledger=ledger)
    # A typed provider-confirmed capacity handoff or ledger permit may cross
    # the provisional latch; the subsequent reservation consumes the permit
    # before the retry send.
    ensure_openai_wire_replay_allowed(request, ledger=ledger)

    failure = ResponsesStreamPreCommitFailure(
        error_class="server_overloaded",
        classification="transient_capacity",
        retryable=True,
        status_code=429,
        provider_returned=True,
        message="upstream capacity",
    )
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise failure
        return "recovered"

    async def run_operation(operation, request):
        return await operation()

    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.await_with_client_disconnect",
        side_effect=run_operation,
    ), patch.object(coordinator, "next_wait_seconds", return_value=0.0), patch.object(
        coordinator,
        "sleep_with_wakeup",
        new=AsyncMock(return_value="timer"),
    ):
        result = await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation=operation,
            operation_name="stream_pre_first_byte",
            caller_managed_hidden_retry=False,
            request=request,
            url=httpx.URL(target),
            custom_llm_provider="openai",
            openai_capacity_coordinator=coordinator,
        )

    assert result == "recovered"
    assert calls == 2
    assert coordinator.retry_count == 1


def test_provisional_execution_commitment_still_blocks_without_capacity_grant():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        ProviderCallReplayBlocked,
        ensure_openai_wire_replay_allowed,
        publish_responses_replay_commitment,
    )

    request = _responses_request({"model": "gpt-5.4"})
    publish_responses_replay_commitment(
        request,
        reason="provider_execution_possible",
    )
    with pytest.raises(ProviderCallReplayBlocked):
        ensure_openai_wire_replay_allowed(request)


@pytest.mark.asyncio
async def test_unconfirmed_capacity_failure_keeps_provisional_commitment_terminal():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        publish_responses_replay_commitment,
    )

    request = _responses_request({"model": "gpt-5.4"})
    publish_responses_replay_commitment(
        request,
        reason="provider_execution_possible",
    )
    failure = ResponsesStreamPreCommitFailure(
        error_class="server_overloaded",
        classification="transient_capacity",
        retryable=True,
        provider_returned=False,
        message="provider outcome unknown",
    )
    coordinator = MagicMock()
    coordinator.deadline_seconds = 60.0
    coordinator.remaining_seconds = 60.0
    coordinator.elapsed_seconds = 0.0
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise failure

    async def run_operation(operation, request):
        return await operation()

    with patch(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints.await_with_client_disconnect",
        side_effect=run_operation,
    ), pytest.raises(ResponsesStreamPreCommitFailure) as raised:
        await _execute_passthrough_pre_first_byte_with_hidden_retries(
            kwargs={},
            operation=operation,
            operation_name="stream_pre_first_byte",
            caller_managed_hidden_retry=False,
            request=request,
            url=httpx.URL("https://api.openai.com/v1/responses"),
            custom_llm_provider="openai",
            openai_capacity_coordinator=coordinator,
        )
    assert raised.value is failure
    assert calls == 1


def test_first_semantic_commitment_survives_dispatch_latch_separately():
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_request_openai_wire_commitment,
        get_responses_first_semantic_commitment,
        publish_responses_replay_commitment,
        record_responses_first_semantic_commitment,
    )

    request = _responses_request({"model": "gpt-5.4"})
    publish_responses_replay_commitment(
        request,
        reason="provider_execution_possible",
    )
    record_responses_first_semantic_commitment(
        request,
        reason="assistant_output",
        event_type="response.output_text.delta",
    )

    commitment = get_request_openai_wire_commitment(request)
    assert commitment["precommit_commitment_reason"] == "provider_execution_possible"
    assert commitment["precommit_commitment_event_type"] == "provider_dispatch"
    assert get_responses_first_semantic_commitment(request) == {
        "reason": "assistant_output",
        "event_type": "response.output_text.delta",
    }

def test_adopted_event_without_payload_cannot_claim_transport_exemption():
    event = ResponsesEventPipeline().adopt_event(None, wire_event=b": keepalive\n\n")
    assert PassThroughStreamingHandler._inspect_responses_events(event)[0] == "substantive"


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["provider_execution_possible", "unknown_semantics"])
async def test_earlier_commitment_cannot_acquire_later_rejection_detail(reason):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_responses_replay_rejection, publish_responses_replay_commitment,
    )
    request = _responses_request({"model": "gpt-5.4"})
    publish_responses_replay_commitment(request, reason=reason)
    response = httpx.Response(200, stream=_ClosableAsyncByteStream([b"data: {invalid}\n\n"]))
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response, request=request, provider_bound_body={"model": "gpt-5.4"},
    )
    try:
        assert failure is None
        assert get_responses_replay_rejection(request) == {}
        _ = b"".join([chunk async for chunk in peeked.aiter_bytes()])
    finally:
        await peeked.aclose()
        await response.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["event_count", "event_bytes"])
async def test_transport_frames_retain_admission_bounds(limit):
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_request_openai_wire_commitment,
    )
    options = {"max_stream_events": 1} if limit == "event_count" else {"max_event_bytes": 12}
    pipeline = ResponsesEventPipeline(retain_events=True, **options)
    prefix = b": ok\n\n"
    rejected = b": " + b"x" * 20 + b"\n\n"
    request = _responses_request({"model": "gpt-5.4"})
    response = httpx.Response(200, stream=_ClosableAsyncByteStream([prefix + rejected]))
    peeked, failure = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
        response, request=request, provider_bound_body={"model": "gpt-5.4"}, event_pipeline=pipeline,
    )
    emitted = []
    try:
        assert failure is None
        assert get_request_openai_wire_commitment(request)["precommit_commitment_reason"] == "event_limit"
        iterator = peeked.aiter_bytes()
        try:
            with pytest.raises(ResponsesBoundFailure):
                async for chunk in iterator:
                    emitted.append(bytes(chunk))
        finally:
            await iterator.aclose()
        rendered = b"".join(emitted)
        assert rendered.startswith(prefix)
        assert (prefix + rejected).startswith(rendered)
        if limit == "event_bytes":
            assert len(rendered) <= len(prefix) + options["max_event_bytes"]
    finally:
        await peeked.aclose()
        await response.aclose()
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("error_code", ["server_overloaded", "rate_limit_exceeded"])
async def test_alpha_retries_response_failed_capacity_without_output(error_code):
    """Omitted output on a provider overload must not terminate the turn."""
    first_stream = _ClosableAsyncByteStream(
        [
            _responses_event(
                "response.failed",
                1,
                response={
                    "id": "resp_overloaded",
                    "object": "response",
                    "status": "failed",
                    "error": {
                        "type": "service_unavailable_error",
                        "code": error_code,
                        "message": "Try again.",
                    },
                },
            )
        ]
    )
    monkeypatch = pytest.MonkeyPatch()
    result, client, sent_requests, upstream_streams = await _start_openai_responses_stream(
        monkeypatch,
        [first_stream, _ClosableAsyncByteStream(_replacement_success_stream_chunks())],
    )
    try:
        assert not isinstance(result, BaseException)
        assert len(sent_requests) == 2
        rendered = b"".join([bytes(chunk) async for chunk in result.body_iterator])
        assert b"Recovered \xe6\x9d\xb1\xe4\xba\xac" in rendered
        assert b"response.failed" not in rendered
    finally:
        for upstream_stream in upstream_streams:
            await upstream_stream.aclose()
        if not isinstance(result, BaseException):
            close_iterator = getattr(result.body_iterator, "aclose", None)
            if callable(close_iterator):
                await close_iterator()
        await client.aclose()
        monkeypatch.undo()
