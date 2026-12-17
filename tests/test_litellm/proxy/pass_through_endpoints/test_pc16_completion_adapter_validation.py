"""Server validation on completion-adapter logging carriers.

Each affected handler is invoked. The completion kwargs are captured directly,
and history classification uses the no-request record builder.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from fastapi import Request

_VALIDATION_HEADER = "x-aawm-cache-validation"
_MESSAGES = [{"role": "user", "content": "ping"}]


def _request(path: str, body: dict[str, Any], headers: dict[str, str]) -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [
            (key.lower().encode("utf-8"), value.encode("utf-8"))
            for key, value in headers.items()
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }

    async def receive() -> dict[str, Any]:
        return {
            "type": "http.request",
            "body": json.dumps(body).encode("utf-8"),
            "more_body": False,
        }

    return Request(scope, receive)


def _forged_metadata(session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "logical_call_id": f"logical-{session_id}",
        "validation_marker": "present",
        "x-aawm-cache-validation": "1",
        "pc16_server_validation_marker": "forged",
        "pc16_validation_marker": "forged",
        "pc16_reduced_server_context": {
            "validation": True,
            "workload": "validation",
        },
    }


def _completion_kwargs(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": "gpt-4o-mini",
        "messages": list(_MESSAGES),
        "custom_llm_provider": "openai",
        "metadata": metadata,
    }


def _header_blocks(payload: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for key in ("headers", "extra_headers"):
        value = payload.get(key)
        if isinstance(value, dict):
            blocks.append(value)
    proxy = payload.get("proxy_server_request")
    if isinstance(proxy, dict) and isinstance(proxy.get("headers"), dict):
        blocks.append(proxy["headers"])
    return blocks


def _has_validation_header(headers: dict[str, Any]) -> bool:
    return any(
        isinstance(key, str) and key.lower() == _VALIDATION_HEADER
        for key in headers
    )


def _history_classification(call: dict[str, Any]) -> dict[str, Any]:
    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    metadata = call.get("litellm_metadata")
    if not isinstance(metadata, dict):
        metadata = call.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    record = _build_session_history_record(
        kwargs={
            "litellm_params": {
                "metadata": dict(metadata),
                "proxy_server_request": call.get("proxy_server_request"),
            },
            "litellm_call_id": "call-pc16-completion-adapter",
            "custom_llm_provider": "openai",
            "call_type": "completion",
            "model": "gpt-4o-mini",
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        result={
            "id": "resp-pc16-completion-adapter",
            "model": "gpt-4o-mini",
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 1,
                "total_tokens": 10,
            },
        },
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert record is not None
    return record["metadata"]["pc16_cache_evidence_v1"]["classification"]


class _CapturedCalls:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []


def _completion_double() -> Any:
    """A completion object for the handler. This does not start a logging worker."""

    from litellm.types.utils import ModelResponse

    return ModelResponse(
        id="chatcmpl-pc16-adapter",
        object="chat.completion",
        created=1,
        model="gpt-4o-mini",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        usage={"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
    )


def _install_capture(monkeypatch: pytest.MonkeyPatch) -> _CapturedCalls:
    import litellm

    captured = _CapturedCalls()

    async def _capture(**kwargs: Any) -> Any:
        captured.calls.append(kwargs)
        return _completion_double()

    monkeypatch.setattr(litellm, "acompletion", _capture)
    return captured


def _logged_call(captured: _CapturedCalls) -> dict[str, Any]:
    for call in reversed(captured.calls):
        if isinstance(call.get("proxy_server_request"), dict):
            return call
    raise AssertionError("adapter did not pass proxy_server_request")


def _assert_marked(call: dict[str, Any], *, keep_authorization: bool) -> None:
    classification = _history_classification(call)
    assert classification["workload"] == "validation"
    assert classification["workload_source"] == "ingress"
    assert classification["validation_marker"] == "present"
    for headers in _header_blocks(call):
        assert _has_validation_header(headers) is False
    if keep_authorization:
        proxy_headers = call["proxy_server_request"]["headers"]
        assert any(
            isinstance(key, str) and key.lower() == "authorization"
            for key in proxy_headers
        )
    rendered_messages = json.dumps(call.get("messages") or [])
    assert _VALIDATION_HEADER not in rendered_messages


def _assert_unmarked(call: dict[str, Any]) -> None:
    classification = _history_classification(call)
    assert classification["validation_marker"] == "absent"
    assert classification["workload"] != "validation"
    for headers in _header_blocks(call):
        assert _has_validation_header(headers) is False


async def _exercise(
    captured: _CapturedCalls,
    invoke: Callable[..., Any],
    *,
    session_id: str,
    keep_authorization: bool,
) -> None:
    marked_headers = {
        "content-type": "application/json",
        "authorization": "Bearer secret-token",
        _VALIDATION_HEADER: "1",
    }
    await invoke(
        _request("/v1/responses", {"model": "gpt-4o-mini"}, marked_headers),
        _forged_metadata(session_id),
    )
    _assert_marked(_logged_call(captured), keep_authorization=keep_authorization)

    captured.calls.clear()
    wrong_headers = {
        "content-type": "application/json",
        "authorization": "Bearer secret-token",
        _VALIDATION_HEADER: "true",
    }
    await invoke(
        _request("/v1/responses", {"model": "gpt-4o-mini"}, wrong_headers),
        _forged_metadata(f"{session_id}-wrong"),
    )
    _assert_unmarked(_logged_call(captured))


def _routes():
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as routes

    return routes


def _codex_perform_args(
    request: Request,
    metadata: dict[str, Any],
    *,
    provider: str,
) -> dict[str, Any]:
    return {
        "config": SimpleNamespace(custom_llm_provider=provider, adapter_label=provider),
        "request": request,
        "prepared_request_body": {
            "model": "gpt-4o-mini",
            "input": "ping",
            "litellm_metadata": metadata,
        },
        "adapter_model": "gpt-4o-mini",
        "target_url": "https://example.invalid/v1/chat/completions",
        "api_key": "sk-test",
        "api_base": "https://example.invalid/v1",
        "client_requested_stream": False,
        "completion_kwargs": _completion_kwargs(metadata),
        "request_input": "ping",
        "responses_api_request": {},
        "litellm_metadata": metadata,
        "upstream_model": "gpt-4o-mini",
    }


@pytest.mark.parametrize(
    ("performer", "provider", "keep_authorization"),
    [
        ("_perform_codex_nvidia_completion_adapter_call", "openai", False),
        ("_perform_codex_kimi_chat_completions_adapter_call", "kimi_code", True),
        (
            "_perform_codex_alibaba_token_plan_adapter_call",
            "alibaba_token_plan",
            True,
        ),
        ("_perform_codex_zai_coding_plan_adapter_call", "zai_coding_plan", True),
    ],
)
@pytest.mark.asyncio
async def test_codex_completion_performers_keep_server_validation(
    monkeypatch: pytest.MonkeyPatch,
    performer: str,
    provider: str,
    keep_authorization: bool,
) -> None:
    routes = _routes()
    captured = _install_capture(monkeypatch)
    perform = getattr(routes, performer)

    async def invoke(request: Request, metadata: dict[str, Any]) -> None:
        await perform(**_codex_perform_args(request, metadata, provider=provider))

    await _exercise(
        captured,
        invoke,
        session_id=f"pc16-{provider}",
        keep_authorization=keep_authorization,
    )


@pytest.mark.asyncio
async def test_opencode_go_completion_kwargs_keep_server_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm

    routes = _routes()
    captured = _install_capture(monkeypatch)

    async def invoke(request: Request, metadata: dict[str, Any]) -> None:
        egress_headers = routes._build_opencode_go_egress_headers(
            api_key="sk-go-test",
            request=request,
            session_identity=None,
        )
        completion_kwargs = _completion_kwargs(metadata)
        plan = routes._build_opencode_go_egress_plan(
            request=request,
            canonical_model="opencode-go/gpt-4o-mini",
            canonical_request_body={
                "model": "opencode-go/gpt-4o-mini",
                "input": "ping",
                "litellm_metadata": metadata,
            },
            provider_bound_body=dict(completion_kwargs),
            endpoint="/v1/chat/completions",
            api_key="sk-go-test",
            client_requested_stream=False,
            transport_mode="chat_completions",
            litellm_metadata=metadata,
            completion_kwargs=completion_kwargs,
            request_input="ping",
            responses_api_request={},
            advertised_tools=None,
            is_known_free_direct=False,
            use_alias_candidate_probe=False,
            opencode_session_identity=None,
            alias_probe_timeout_seconds=1.0,
            target_base="https://opencode.ai/zen/go",
            target_url="https://opencode.ai/zen/go/v1/chat/completions",
            headers=egress_headers,
        )
        call_kwargs = routes._opencode_go_completion_call_kwargs(plan)
        await litellm.acompletion(**call_kwargs)

    await _exercise(
        captured,
        invoke,
        session_id="pc16-opencode-go",
        keep_authorization=False,
    )


@pytest.mark.asyncio
async def test_openrouter_completion_adapter_keeps_server_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routes = _routes()
    captured = _install_capture(monkeypatch)
    monkeypatch.setattr(routes, "_get_openrouter_api_key", lambda: "sk-or-test")
    monkeypatch.setattr(
        routes,
        "_get_openrouter_target_base",
        lambda: "https://openrouter.ai/api",
    )

    async def invoke(request: Request, metadata: dict[str, Any]) -> None:
        await routes._perform_codex_auto_agent_openrouter_completion_request(
            request=request,
            adapter_model="openai/gpt-4o-mini",
            request_body={
                "model": "openai/gpt-4o-mini",
                "input": "ping",
                "litellm_metadata": metadata,
            },
        )

    await _exercise(
        captured,
        invoke,
        session_id="pc16-openrouter",
        keep_authorization=True,
    )


@pytest.mark.asyncio
async def test_anthropic_completion_adapter_keeps_server_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity,
    )

    routes = _routes()
    captured = _install_capture(monkeypatch)

    async def _no_session_owner(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        routes,
        "_ensure_anthropic_nested_session_owner_pre_egress",
        _no_session_owner,
    )
    monkeypatch.setattr(
        session_affinity,
        "finalize_request_session_owner_lease",
        _no_session_owner,
    )

    async def invoke(request: Request, metadata: dict[str, Any]) -> None:
        await routes._perform_anthropic_completion_adapter_messages_call(
            config=SimpleNamespace(
                adapter="anthropic_openai_completion_adapter",
                adapter_label="OpenAI",
                route_family="anthropic_openai_completion_adapter",
                custom_llm_provider="openai",
            ),
            request=request,
            prepared_request_body={
                "model": "gpt-4o-mini",
                "max_tokens": 16,
                "messages": list(_MESSAGES),
                "litellm_metadata": metadata,
                "stream": False,
            },
            adapter_model="gpt-4o-mini",
            target_url="https://api.openai.com/v1/chat/completions",
            api_key="sk-test",
            api_base="https://api.openai.com/v1",
            client_requested_stream=False,
        )

    await _exercise(
        captured,
        invoke,
        session_id="pc16-anthropic",
        keep_authorization=True,
    )
