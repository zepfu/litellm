"""OC-009: Zen alias streams commit only after one valid first Responses event."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.requests import Request

from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_candidate_calls,
    sse as sse_mod,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.failure_vocabulary import (
    ZenFailure,
)


class _SharedSession:
    def __init__(self) -> None:
        self.close_calls = 0
        self.aclose_calls = 0

    def close(self) -> None:
        self.close_calls += 1

    async def aclose(self) -> None:
        self.aclose_calls += 1


class _CandidateStream:
    """Upstream completion stream. Closing it must not close the shared session."""

    def __init__(self, events: list[Any], *, fail_at: int | None = None) -> None:
        self._events = list(events)
        self._fail_at = fail_at
        self._index = 0
        self.close_calls = 0
        self.aclose_calls = 0
        self.logging_obj = SimpleNamespace(model_call_details={})

    def __aiter__(self) -> "_CandidateStream":
        return self

    async def __anext__(self) -> Any:
        if self._fail_at is not None and self._index == self._fail_at:
            self._index += 1
            raise RuntimeError("zen upstream failed")
        if self._index >= len(self._events):
            raise StopAsyncIteration
        event = self._events[self._index]
        self._index += 1
        return event

    async def aclose(self) -> None:
        self.aclose_calls += 1

    def close(self) -> None:
        self.close_calls += 1


def _sse(event_type: str, **extra: Any) -> str:
    payload = {"type": event_type, **extra}
    return (
        f"event: {event_type}\ndata: "
        + json.dumps(payload, separators=(",", ":"))
        + "\n\n"
    )


def _request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [],
            "query_string": b"",
        }
    )


def _normalized(body: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        request_body=body,
        request_input=[],
        responses_api_request={},
        litellm_metadata={},
        completion_kwargs={"model": body["model"], "messages": [], "stream": True},
    )


async def _collect(response: Any) -> list[Any]:
    chunks: list[Any] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    return chunks


def _install(
    *,
    completion_response: _CandidateStream,
    shared_session: _SharedSession,
    responses_events: list[Any],
    use_shipped_sse: bool = False,
) -> dict[str, Any]:
    body = {"model": "opencode_zen/big-pickle", "stream": True}
    normalized = _normalized(body)

    def _responses_sse(iterator: Any, **kwargs: Any) -> Any:
        del iterator, kwargs

        async def _gen() -> Any:
            for event in responses_events:
                if isinstance(event, BaseException):
                    raise event
                yield event
            yield "data: [DONE]\n\n"

        return _gen()

    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "json": json,
        "httpx": __import__("httpx"),
        "cast": lambda typ, val: val,
        "ResponsesAPIOptionalRequestParams": dict,
        "StreamingResponse": __import__(
            "fastapi.responses", fromlist=["StreamingResponse"]
        ).StreamingResponse,
        "_annotate_request_scope_for_adapted_access_log": MagicMock(),
        "_emit_adapted_route_access_log": MagicMock(),
        "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
        "_consume_opencode_zen_tools_mode_header": MagicMock(
            side_effect=lambda request, prepared, probe: prepared
        ),
        "_prepare_opencode_zen_direct_observability_metadata": MagicMock(
            return_value=(body, None)
        ),
        "_get_anthropic_opencode_zen_normalization_runtime": MagicMock(
            return_value=object()
        ),
        "_anthropic_opencode_zen_normalization": MagicMock(
            normalize_codex_request=AsyncMock(return_value=normalized)
        ),
        "_get_opencode_zen_target_base": MagicMock(return_value="https://opencode.example"),
        "_join_opencode_zen_passthrough_url": MagicMock(
            return_value="https://opencode.example/v1/chat/completions"
        ),
        "_load_opencode_zen_api_key_for_candidate": AsyncMock(return_value="sk-test"),
        "_load_codex_auto_agent_opencode_zen_api_key": AsyncMock(return_value="sk-test"),
        "BaseOpenAIPassThroughHandler": MagicMock(
            _assemble_headers=MagicMock(return_value={"Authorization": "Bearer sk-test"})
        ),
        "HttpPassThroughEndpointHelpers": MagicMock(
            validate_outgoing_egress=MagicMock()
        ),
        "_get_proxy_shared_aiohttp_session": MagicMock(return_value=shared_session),
        "_build_opencode_zen_completion_call_kwargs": MagicMock(
            side_effect=lambda **kwargs: {
                **kwargs["completion_kwargs"],
                "shared_session": shared_session,
            }
        ),
        "_perform_opencode_zen_completion_call": AsyncMock(
            return_value=completion_response
        ),
        "_responses_sse_from_iterator": (
            sse_mod._responses_sse_from_iterator
            if use_shipped_sse
            else _responses_sse
        ),
        "_record_adapted_completed_route_rollup_turn": MagicMock(),
        "litellm": SimpleNamespace(
            acompletion=AsyncMock(return_value=completion_response),
            LlmProviders=SimpleNamespace(OPENAI=SimpleNamespace(value="openai")),
        ),
    }
    codex_candidate_calls.install(host)
    host["_perform_opencode_zen_completion_call"] = AsyncMock(
        return_value=completion_response
    )
    if not use_shipped_sse:
        host["_responses_sse_from_iterator"] = _responses_sse
    host["_get_proxy_shared_aiohttp_session"] = MagicMock(return_value=shared_session)
    return host


async def _drive(
    *,
    responses_events: list[Any],
    fail_at: int | None = None,
) -> tuple[Any, _CandidateStream, _SharedSession]:
    shared = _SharedSession()
    upstream = _CandidateStream([], fail_at=fail_at)
    host = _install(
        completion_response=upstream,
        shared_session=shared,
        responses_events=responses_events,
    )
    response = await host["_handle_codex_opencode_zen_adapter_route"](
        endpoint="/v1/responses",
        request=_request(),
        fastapi_response=MagicMock(),
        user_api_key_dict=MagicMock(),
        prepared_request_body={"model": "opencode_zen/big-pickle", "stream": True},
        adapter_model="opencode_zen/big-pickle",
        use_alias_candidate_probe=True,
    )
    return response, upstream, shared


def _tracker(response: Any) -> Any:
    return response._aawm_opencode_zen_alias_stream_tracker


class _FailingResponsesIterator:
    """Responses iterator that raises before any event. Uses the shipped SSE path."""

    def __init__(self) -> None:
        self.closed = 0

    def __aiter__(self) -> "_FailingResponsesIterator":
        return self

    async def __anext__(self) -> Any:
        raise RuntimeError("zen upstream failed before first event")

    async def aclose(self) -> None:
        self.closed += 1


@pytest.mark.asyncio
async def test_pre_first_exception_releases_and_stays_fallback_eligible() -> None:
    shared = _SharedSession()
    upstream = _CandidateStream([])
    failing_iterator = _FailingResponsesIterator()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            codex_candidate_calls,
            "_build_opencode_zen_streaming_iterator",
            lambda **kwargs: failing_iterator,
        )
        host = _install(
            completion_response=upstream,
            shared_session=shared,
            responses_events=[],
            use_shipped_sse=True,
        )
        with pytest.raises(RuntimeError, match="before first event") as exc_info:
            await host["_handle_codex_opencode_zen_adapter_route"](
                endpoint="/v1/responses",
                request=_request(),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                prepared_request_body={"model": "opencode_zen/big-pickle", "stream": True},
                adapter_model="opencode_zen/big-pickle",
                use_alias_candidate_probe=True,
            )
    failure = getattr(exc_info.value, "_aawm_zen_failure", None)
    assert isinstance(failure, ZenFailure)
    assert failure.route == "alias"
    assert failure.fallback is True
    assert getattr(exc_info.value, "attempted_provider_call", None) is True
    assert upstream.aclose_calls == 1
    assert failing_iterator.closed == 1
    assert shared.close_calls == 0
    assert shared.aclose_calls == 0


@pytest.mark.asyncio
async def test_first_event_response_failed_does_not_commit() -> None:
    shared = _SharedSession()
    upstream = _CandidateStream([])
    host = _install(
        completion_response=upstream,
        shared_session=shared,
        responses_events=[_sse("response.failed", response={"status": "failed"})],
    )
    with pytest.raises(RuntimeError, match="failed before commit") as exc_info:
        await host["_handle_codex_opencode_zen_adapter_route"](
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(),
            user_api_key_dict=MagicMock(),
            prepared_request_body={"model": "opencode_zen/big-pickle", "stream": True},
            adapter_model="opencode_zen/big-pickle",
            use_alias_candidate_probe=True,
        )
    failure = getattr(exc_info.value, "_aawm_zen_failure", None)
    assert isinstance(failure, ZenFailure)
    assert failure.route == "alias"
    assert failure.fallback is True
    assert upstream.aclose_calls == 1
    assert shared.close_calls == 0
    assert shared.aclose_calls == 0


@pytest.mark.asyncio
async def test_valid_first_event_defers_commit_and_replays_once() -> None:
    created = _sse("response.created", response={"status": "in_progress"})
    delta = _sse("response.output_text.delta", delta="hi")
    completed = _sse("response.completed", response={"status": "completed"})
    response, upstream, shared = await _drive(
        responses_events=[created, delta, completed]
    )
    assert response._aawm_session_owner_promotion_deferred is True
    chunks = await _collect(response)
    rendered = [str(chunk) for chunk in chunks]
    assert rendered[0] == created
    assert rendered.count(created) == 1
    assert rendered.count(delta) == 1
    assert rendered.count(completed) == 1
    assert sum(1 for chunk in rendered if "data: [DONE]" in chunk) == 1
    tracker = _tracker(response)
    assert tracker.replay_count == 1
    assert tracker.terminal_event_count == 1
    assert tracker.done_count == 1
    assert tracker.close_count == 1
    assert tracker.cancellation_count == 0
    assert upstream.aclose_calls == 0
    assert shared.close_calls == 0
    assert shared.aclose_calls == 0


@pytest.mark.asyncio
async def test_post_commit_failure_does_not_raise_from_handler() -> None:
    created = _sse("response.created", response={"status": "in_progress"})
    response, _upstream, shared = await _drive(
        responses_events=[created, RuntimeError("after first event")]
    )
    assert response._aawm_session_owner_promotion_deferred is True
    tracker = _tracker(response)
    assert tracker.replay_count == 1
    with pytest.raises(RuntimeError, match="after first event"):
        await _collect(response)
    assert tracker.cancellation_count == 1
    assert tracker.close_count == 1
    assert shared.close_calls == 0
    assert shared.aclose_calls == 0


@pytest.mark.asyncio
async def test_two_event_stream_counts_replay_terminal_done_and_close() -> None:
    created = _sse("response.created", response={"status": "in_progress"})
    completed = _sse("response.completed", response={"status": "completed"})
    response, upstream, shared = await _drive(
        responses_events=[created, completed]
    )
    chunks = [str(chunk) for chunk in await _collect(response)]
    assert chunks == [created, completed, "data: [DONE]\n\n"]
    tracker = _tracker(response)
    assert tracker.replay_count == 1
    assert tracker.terminal_event_count == 1
    assert tracker.done_count == 1
    assert tracker.close_count == 1
    assert tracker.cancellation_count == 0
    assert upstream.aclose_calls == 0
    assert shared.close_calls == 0
    assert shared.aclose_calls == 0


def test_direct_terminalizer_and_sse_iterator_are_unchanged_symbols() -> None:
    assert (
        codex_candidate_calls._opencode_zen_direct_stream_terminal_error.__module__
        == codex_candidate_calls.__name__
    )
    assert sse_mod._responses_sse_from_iterator.__module__ == sse_mod.__name__
