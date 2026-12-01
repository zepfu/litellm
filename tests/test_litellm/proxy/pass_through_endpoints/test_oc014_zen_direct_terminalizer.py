"""OC-014: one outer terminalizer owns direct Zen post-first stream failures.

Drives ``_handle_codex_opencode_zen_adapter_route`` with
``use_alias_candidate_probe=False``. The completion call is mocked. Failure
classification and SSE formatting stay on the shipped path.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from starlette.requests import Request
from starlette.responses import StreamingResponse

import litellm
from litellm.proxy._types import ProxyException
from litellm.responses.litellm_completion_transformation import (
    streaming_iterator as completion_streaming_iterator,
)
from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_candidate_calls,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import sse as sse_mod
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.failure_vocabulary import (
    ZenFailure,
)


def _provider_error(
    status_code: int,
    *,
    message: str,
    error_type: str = "upstream_error",
    code: str = "upstream_error",
) -> Exception:
    exc = RuntimeError(message)
    exc.status_code = status_code  # type: ignore[attr-defined]
    exc._aawm_provider_returned = True  # type: ignore[attr-defined]
    exc.attempted_provider_call = True  # type: ignore[attr-defined]
    exc.body = {  # type: ignore[attr-defined]
        "error": {"message": message, "type": error_type, "code": code}
    }
    return exc


def _request() -> Request:
    scope: dict[str, Any] = {
        "type": "http",
        "method": "POST",
        "path": "/v1/responses",
        "headers": [],
        "query_string": b"",
        "client": ("127.0.0.1", 9),
        "http_version": "1.1",
    }
    request = Request(scope)
    request._url = httpx.URL("http://127.0.0.1:4001/v1/responses")  # type: ignore[attr-defined]
    return request


class _ScriptedWrapper:
    """Completion stream that yields scripted chunks, then an optional error."""

    def __init__(
        self,
        chunks: list[Any],
        error: Optional[BaseException] = None,
        *,
        close_log: list[str],
    ) -> None:
        self._chunks = list(chunks)
        self._error = error
        self._close_log = close_log
        self.logging_obj = SimpleNamespace(model_call_details={})

    def __aiter__(self) -> "_ScriptedWrapper":
        return self

    async def __anext__(self) -> Any:
        if self._chunks:
            return self._chunks.pop(0)
        if self._error is not None:
            error = self._error
            self._error = None
            raise error
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self._close_log.append("wrapper")


class _ScriptedResponsesIterator:
    """Responses iterator the route's streaming iterator is replaced with."""

    def __init__(
        self,
        events: list[dict[str, Any]],
        error: Optional[BaseException] = None,
        *,
        close_log: list[str],
        cancel_after: Optional[int] = None,
        hold: Optional[asyncio.Event] = None,
    ) -> None:
        self._events = list(events)
        self._error = error
        self._close_log = close_log
        self._cancel_after = cancel_after
        self._hold = hold
        self._held = False
        self._yielded = 0
        self._armed = False
        self.close_calls = 0
        self.litellm_custom_stream_wrapper = SimpleNamespace(
            aclose=self._close_wrapper,
            close_calls=0,
        )

    async def _close_wrapper(self) -> None:
        self.litellm_custom_stream_wrapper.close_calls += 1
        self._close_log.append("wrapper")

    def __aiter__(self) -> "_ScriptedResponsesIterator":
        return self

    async def __anext__(self) -> dict[str, Any]:
        if (
            self._armed
            and self._cancel_after is not None
            and self._yielded >= self._cancel_after
        ):
            raise asyncio.CancelledError()
        if self._hold is not None and self._yielded > 0 and not self._held:
            self._held = True
            await self._hold.wait()
        if self._events:
            self._yielded += 1
            return self._events.pop(0)
        if self._error is not None:
            error = self._error
            self._error = None
            raise error
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_calls += 1
        self._close_log.append("iterator")


def _text_chunk(text: str = "hello") -> SimpleNamespace:
    delta = SimpleNamespace(content=text, tool_calls=None, reasoning_content=None)
    choice = SimpleNamespace(delta=delta, finish_reason=None)
    return SimpleNamespace(choices=[choice], model="big-pickle", id="chatcmpl-oc014")


def _install_route(
    monkeypatch: pytest.MonkeyPatch,
    *,
    completion: Any,
    responses_iterator: Optional[_ScriptedResponsesIterator] = None,
    rollup_calls: Optional[list[str]] = None,
    failure_rollups: Optional[list[dict[str, Any]]] = None,
) -> None:
    host = lpe._handle_codex_opencode_zen_adapter_route.__globals__
    normalized = MagicMock()
    normalized.request_body = {
        "model": "opencode_zen/big-pickle",
        "stream": True,
        "litellm_metadata": {
            "aawm_route_rollup_context": {
                "group_header_label": "Codex",
                "incoming_endpoint": "/v1/responses",
                "outgoing_target": "opencode.ai/zen/v1/chat/completions",
                "model_label": "big-pickle",
                "reasoning_effort": "none",
            }
        },
    }
    normalized.request_input = []
    normalized.responses_api_request = {}
    normalized.litellm_metadata = dict(
        normalized.request_body["litellm_metadata"]
    )
    normalized.completion_kwargs = {
        "model": "big-pickle",
        "messages": [{"role": "user", "content": "test"}],
        "stream": True,
        "metadata": normalized.litellm_metadata,
    }
    mock_norm = MagicMock()
    mock_norm.normalize_codex_request = AsyncMock(return_value=normalized)
    host["_anthropic_opencode_zen_normalization"] = mock_norm
    host["_get_anthropic_opencode_zen_normalization_runtime"] = lambda: MagicMock()
    host["_load_opencode_zen_api_key_for_candidate"] = AsyncMock(return_value="test-key")
    host["_get_opencode_zen_target_base"] = lambda: "https://opencode.ai/zen"
    host["_join_opencode_zen_passthrough_url"] = (
        lambda *, base_target_url, endpoint: f"{base_target_url.rstrip('/')}{endpoint}"
    )
    host["BaseOpenAIPassThroughHandler"] = SimpleNamespace(
        _assemble_headers=lambda **_kwargs: {}
    )
    host["HttpPassThroughEndpointHelpers"] = SimpleNamespace(
        validate_outgoing_egress=lambda **_kwargs: None
    )
    host["_annotate_request_scope_for_adapted_access_log"] = lambda *_a, **_k: None
    host["_emit_adapted_route_access_log"] = lambda **_kwargs: None
    host["_get_proxy_shared_aiohttp_session"] = lambda: MagicMock()
    host["ProxyException"] = ProxyException

    def _record_success(rollup_kwargs: dict[str, Any], **_kwargs: Any) -> None:
        if rollup_calls is not None:
            rollup_calls.append("success")
        metadata = (rollup_kwargs.get("litellm_params") or {}).get("metadata")
        if isinstance(metadata, dict):
            metadata["aawm_route_rollup_turn_recorded"] = True

    host["_record_adapted_completed_route_rollup_turn"] = _record_success
    monkeypatch.setattr(litellm, "acompletion", completion)

    if failure_rollups is not None:
        from litellm.proxy.pass_through_endpoints import streaming_handler

        original = (
            streaming_handler.PassThroughStreamingHandler._record_post_first_byte_stream_terminal_rollup
        )

        def _capture(**kwargs: Any) -> None:
            failure_rollups.append(
                {
                    "failure_context": dict(kwargs.get("failure_context") or {}),
                    "exc": kwargs.get("exc"),
                }
            )
            return original(**kwargs)

        monkeypatch.setattr(
            streaming_handler.PassThroughStreamingHandler,
            "_record_post_first_byte_stream_terminal_rollup",
            staticmethod(_capture),
        )

    if responses_iterator is not None:
        class _Factory:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def __aiter__(self) -> _ScriptedResponsesIterator:
                return responses_iterator

        monkeypatch.setattr(
            completion_streaming_iterator,
            "LiteLLMCompletionStreamingIterator",
            _Factory,
        )


def _decode(chunks: list[Any]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, bytes):
            parts.append(chunk.decode("utf-8"))
        else:
            parts.append(str(chunk))
    return "".join(parts)


def _failed_payloads(rendered: str) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for block in rendered.split("\n\n"):
        if "event: response.failed" not in block:
            continue
        data_line = next(
            line for line in block.splitlines() if line.startswith("data: ")
        )
        payloads.append(json.loads(data_line.removeprefix("data: ")))
    return payloads


async def _drive(
    monkeypatch: pytest.MonkeyPatch,
    *,
    events: list[dict[str, Any]],
    error: Optional[BaseException] = None,
    cancel_after: Optional[int] = None,
    completion_error: Optional[BaseException] = None,
) -> tuple[str, list[str], list[str], list[dict[str, Any]], _ScriptedResponsesIterator]:
    close_log: list[str] = []
    rollup_calls: list[str] = []
    failure_rollups: list[dict[str, Any]] = []
    iterator = _ScriptedResponsesIterator(
        events,
        error,
        close_log=close_log,
        cancel_after=cancel_after,
    )

    async def _completion(**_kwargs: Any) -> _ScriptedWrapper:
        if completion_error is not None:
            raise completion_error
        return _ScriptedWrapper([], close_log=close_log)

    _install_route(
        monkeypatch,
        completion=_completion,
        responses_iterator=iterator,
        rollup_calls=rollup_calls,
        failure_rollups=failure_rollups,
    )
    response = await lpe._handle_codex_opencode_zen_adapter_route(
        endpoint="/v1/responses",
        request=_request(),
        fastapi_response=MagicMock(),
        user_api_key_dict=MagicMock(),
        prepared_request_body={"model": "opencode_zen/big-pickle", "stream": True},
        adapter_model="big-pickle",
        use_alias_candidate_probe=False,
    )
    assert isinstance(response, StreamingResponse)
    original_aclose = response.body_iterator.aclose

    async def _counted_aclose() -> None:
        close_log.append("continuation")
        await original_aclose()

    response.body_iterator.aclose = _counted_aclose  # type: ignore[method-assign]
    chunks = [chunk async for chunk in response.body_iterator]
    return _decode(chunks), rollup_calls, close_log, failure_rollups, iterator


def _assert_single_failure(
    rendered: str,
    *,
    rollup_calls: list[str],
    failure_rollups: list[dict[str, Any]],
    close_log: list[str],
    class_name: str,
    public_status_code: int,
) -> None:
    failed = _failed_payloads(rendered)
    assert len(failed) == 1, (rendered, rollup_calls, failure_rollups, close_log)
    assert rendered.count("data: [DONE]") == 1
    assert "event: response.completed" not in rendered
    payload = failed[0]
    error = payload["response"]["error"]
    assert error["code"] == f"opencode_zen_{class_name}"
    assert error["message"]
    assert payload["response"]["status"] == "failed"
    if public_status_code == 429:
        assert error["type"] == "rate_limit_error"
    else:
        assert error["type"] == "upstream_error"
    assert rollup_calls == []
    assert len(failure_rollups) == 1, (rendered, failure_rollups, rollup_calls)
    assert failure_rollups[0]["failure_context"]["failure_kind"] == class_name
    assert failure_rollups[0]["failure_context"]["status_code"] == public_status_code
    # The direct peek closes the continuation once. That close settles the
    # inner iterator; it must not close a second time.
    assert close_log.count("iterator") + close_log.count("continuation") == 1
    assert rendered.endswith("data: [DONE]\n\n")


@pytest.mark.asyncio
async def test_post_first_capacity_terminalizes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered, rollups, closes, failures, _iterator = await _drive(
        monkeypatch,
        events=[{"type": "response.created", "response": {"id": "resp_cap"}}],
        error=_provider_error(
            503,
            message="model_at_capacity upstream_busy",
            code="model_at_capacity",
        ),
    )
    _assert_single_failure(
        rendered,
        rollup_calls=rollups,
        failure_rollups=failures,
        close_log=closes,
        class_name="capacity",
        public_status_code=429,
    )
    assert rendered.count("event: response.created") == 1


@pytest.mark.asyncio
async def test_post_first_rate_terminalizes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered, rollups, closes, failures, _iterator = await _drive(
        monkeypatch,
        events=[{"type": "response.created", "response": {"id": "resp_rate"}}],
        error=_provider_error(429, message="too many requests", code="rate_limit"),
    )
    _assert_single_failure(
        rendered,
        rollup_calls=rollups,
        failure_rollups=failures,
        close_log=closes,
        class_name="rate",
        public_status_code=429,
    )


@pytest.mark.asyncio
async def test_post_first_usage_quota_terminalizes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered, rollups, closes, failures, _iterator = await _drive(
        monkeypatch,
        events=[{"type": "response.created", "response": {"id": "resp_quota"}}],
        error=_provider_error(
            429,
            message="FreeUsageLimitError quota_exceeded",
            error_type="FreeUsageLimitError",
            code="quota_exceeded",
        ),
    )
    _assert_single_failure(
        rendered,
        rollup_calls=rollups,
        failure_rollups=failures,
        close_log=closes,
        class_name="quota",
        public_status_code=429,
    )


@pytest.mark.asyncio
async def test_post_first_timeout_terminalizes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered, rollups, closes, failures, _iterator = await _drive(
        monkeypatch,
        events=[{"type": "response.created", "response": {"id": "resp_timeout"}}],
        error=_provider_error(504, message="upstream timed out", code="timeout"),
    )
    _assert_single_failure(
        rendered,
        rollup_calls=rollups,
        failure_rollups=failures,
        close_log=closes,
        class_name="timeout",
        public_status_code=504,
    )


@pytest.mark.asyncio
async def test_post_first_generic_terminalizes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered, rollups, closes, failures, _iterator = await _drive(
        monkeypatch,
        events=[{"type": "response.output_text.delta", "delta": "partial"}],
        error=RuntimeError("unclassified adapter failure"),
    )
    _assert_single_failure(
        rendered,
        rollup_calls=rollups,
        failure_rollups=failures,
        close_log=closes,
        class_name="terminal",
        public_status_code=502,
    )


@pytest.mark.asyncio
async def test_clean_completion_emits_completed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered, rollups, closes, failures, _iterator = await _drive(
        monkeypatch,
        events=[
            {
                "type": "response.completed",
                "response": {"id": "resp_ok", "status": "completed", "output": []},
            }
        ],
    )
    assert rendered.count("event: response.completed") == 1
    assert rendered.count("data: [DONE]") == 1
    assert "event: response.failed" not in rendered
    assert rollups == ["success"]
    assert failures == []
    assert closes.count("iterator") + closes.count("continuation") == 1
    assert rendered.endswith("data: [DONE]\n\n")


@pytest.mark.asyncio
async def test_cancellation_closes_once_without_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close_log: list[str] = []
    rollup_calls: list[str] = []
    failure_rollups: list[dict[str, Any]] = []
    hold = asyncio.Event()
    iterator = _ScriptedResponsesIterator(
        [{"type": "response.created", "response": {"id": "resp_cancel"}}],
        close_log=close_log,
        hold=hold,
    )

    async def _completion(**_kwargs: Any) -> _ScriptedWrapper:
        return _ScriptedWrapper([], close_log=close_log)

    _install_route(
        monkeypatch,
        completion=_completion,
        responses_iterator=iterator,
        rollup_calls=rollup_calls,
        failure_rollups=failure_rollups,
    )
    response = await lpe._handle_codex_opencode_zen_adapter_route(
        endpoint="/v1/responses",
        request=_request(),
        fastapi_response=MagicMock(),
        user_api_key_dict=MagicMock(),
        prepared_request_body={"model": "opencode_zen/big-pickle", "stream": True},
        adapter_model="big-pickle",
        use_alias_candidate_probe=False,
    )
    assert isinstance(response, StreamingResponse)
    agen = response.body_iterator
    original_aclose = agen.aclose

    async def _counted_aclose() -> None:
        close_log.append("continuation")
        await original_aclose()

    agen.aclose = _counted_aclose  # type: ignore[method-assign]
    first = await agen.__anext__()
    rendered_first = first.decode("utf-8") if isinstance(first, bytes) else str(first)
    assert "response.created" in rendered_first
    pending = asyncio.create_task(agen.__anext__())
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    hold.set()
    body = rendered_first
    assert body.count("event: response.created") == 1
    assert "event: response.failed" not in body
    assert "event: response.completed" not in body
    assert "data: [DONE]" not in body
    assert rollup_calls == []
    assert failure_rollups == []
    assert close_log.count("continuation") == 1


@pytest.mark.asyncio
async def test_pre_first_failure_is_bounded_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ProxyException) as raised:
        await _drive(
            monkeypatch,
            events=[],
            error=_provider_error(429, message="too many requests", code="rate_limit"),
        )
    exc = raised.value
    assert int(exc.code) == 429
    assert getattr(exc, "status_code", None) == 429
    failure = getattr(exc, "_aawm_zen_failure", None)
    assert isinstance(failure, ZenFailure)
    assert failure.class_name == "rate"
    body = json.dumps(getattr(exc, "detail", {}))
    assert "response.completed" not in body
    assert "[DONE]" not in body


@pytest.mark.asyncio
async def test_inner_iterator_reraises_and_outer_emits_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inner SSE iterator must not itself yield failed or [DONE]."""
    error = _provider_error(429, message="too many requests", code="rate_limit")
    close_log: list[str] = []
    iterator = _ScriptedResponsesIterator(
        [{"type": "response.created", "response": {"id": "resp_inner"}}],
        error,
        close_log=close_log,
    )
    collected: list[str] = []
    with pytest.raises(RuntimeError) as raised:
        async for chunk in sse_mod._responses_sse_from_iterator(
            iterator,
            terminalize_errors=True,
            on_stream_error=lpe._opencode_zen_direct_stream_terminal_error,
        ):
            collected.append(chunk)
    assert raised.value is error
    rendered = "".join(collected)
    assert "event: response.created" in rendered
    assert "event: response.failed" not in rendered
    assert "data: [DONE]" not in rendered
    assert close_log.count("iterator") == 1

    outer: list[str] = []
    iterator = _ScriptedResponsesIterator(
        [{"type": "response.created", "response": {"id": "resp_outer"}}],
        error,
        close_log=close_log,
    )
    rollups: list[dict[str, Any]] = []

    def _rollup(rollup_kwargs: dict[str, Any], exc: BaseException) -> None:
        rollups.append({"kwargs": rollup_kwargs, "exc": exc})

    host = lpe._terminalize_opencode_zen_direct_sse.__globals__
    monkeypatch.setitem(
        host,
        "_record_opencode_zen_direct_stream_failure_rollup",
        _rollup,
    )
    async for chunk in lpe._terminalize_opencode_zen_direct_sse(
        iterator,
        rollup_kwargs={"litellm_params": {"metadata": {}}},
    ):
        outer.append(chunk)
    outer_rendered = "".join(outer)
    assert outer_rendered.count("event: response.failed") == 1
    assert outer_rendered.count("data: [DONE]") == 1
    assert len(rollups) == 1
    assert rollups[0]["exc"] is error
