"""D1-833: direct Codex adapter failures leave as attributed HTTP errors.

Dec25 alpha lost 383 Z.AI provider 429s and Dec27/29 lost 19 Alibaba transport
failures to ``Error in ASGI Framework`` with statusless history rows. Each case
enters through the shipped ``try_dispatch_codex_request`` with the real model
resolver, replaces only the provider handlers, and asserts the mapped exception
is translated at the existing direct-adapter error boundary.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from fastapi import HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler

import litellm
from litellm.litellm_core_utils.exception_mapping_utils import exception_type
from litellm.proxy.pass_through_endpoints import (
    llm_passthrough_endpoints as lpe,
)

_ENDPOINT = "/v1/responses"
_PROVIDER_HANDLERS = (
    "_handle_codex_opencode_zen_adapter_route",
    "_handle_codex_opencode_go_adapter_route",
    "_handle_codex_nous_chat_completions_adapter_route",
    "_handle_codex_kimi_chat_completions_adapter_route",
    "_handle_codex_alibaba_token_plan_adapter_route",
    "_handle_codex_zai_coding_plan_adapter_route",
    "_handle_codex_nvidia_completion_adapter_route",
    "_handle_codex_auto_agent_alias_route",
)


def _request() -> Request:
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": _ENDPOINT,
            "raw_path": _ENDPOINT.encode(),
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 0),
            "server": ("test", 80),
        }
    )


def _mapped_openai_failure(
    *,
    provider: str,
    model: str,
    message: str,
    status_code: int,
    body: dict[str, Any] | None = None,
) -> Exception:
    """Run a real upstream failure through LiteLLM's provider mapping."""

    upstream_response = httpx.Response(
        status_code,
        request=httpx.Request(
            "POST",
            "https://provider.example/v1/chat/completions",
        ),
        json=body if body is not None else {"error": {"message": message, "type": "provider_error"}},
    )
    openai_cls = {
        429: openai.RateLimitError,
        500: openai.InternalServerError,
    }[status_code]
    try:
        raise openai_cls(message, response=upstream_response, body=None)
    except openai.APIStatusError as openai_exc:
        with pytest.raises(Exception) as mapped:
            exception_type(
                model=model,
                custom_llm_provider=provider,
                original_exception=openai_exc,
            )
        return mapped.value
    raise AssertionError("LiteLLM did not map the upstream failure")


def _mapped_timeout(*, provider: str, model: str) -> litellm.Timeout:
    """Map a real ``openai.APITimeoutError`` the way ``acompletion`` does."""

    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    try:
        raise openai.APITimeoutError(request=request)
    except openai.APITimeoutError as openai_exc:
        try:
            exception_type(
                model=model,
                custom_llm_provider=provider,
                original_exception=openai_exc,
            )
        except litellm.Timeout as mapped:
            return mapped
    raise AssertionError("LiteLLM did not map the upstream timeout")


async def _dispatch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str,
    failing_handler: str,
    exc: Exception,
    client_stream: bool,
) -> tuple[Any, dict[str, int]]:
    counts: dict[str, int] = {}

    async def _failing(**_kwargs: Any) -> Response:
        counts[failing_handler] = counts.get(failing_handler, 0) + 1
        raise exc

    for name in _PROVIDER_HANDLERS:
        monkeypatch.setattr(
            lpe,
            name,
            _failing if name == failing_handler else _counting_handler(counts, name),
        )
    body: dict[str, Any] = {"model": model, "input": "d1-833"}
    if client_stream:
        body["stream"] = True
    try:
        result = await lpe.try_dispatch_codex_request(
            endpoint=_ENDPOINT,
            request=_request(),
            request_body=body,
            prepared_request_body=body,
            fastapi_response=Response(),
            user_api_key_dict=SimpleNamespace(),
            target_url="https://chatgpt.com/backend-api/codex/responses",
            api_key=None,
            forward_headers=False,
        )
    except HTTPException as raised:
        return raised, counts
    return result, counts


def _counting_handler(counts: dict[str, int], name: str):
    async def _handle(**_kwargs: Any) -> Response:
        counts[name] = counts.get(name, 0) + 1
        return Response(content=b"{}", media_type="application/json")

    return _handle


def _only_expected_handler(counts: dict[str, int], name: str) -> None:
    assert counts == {name: 1}


async def _rendered_error(request: Request, exc: HTTPException) -> dict[str, Any]:
    response = await http_exception_handler(request, exc)
    return {
        "status_code": response.status_code,
        "body": json.loads(response.body),
        "raw": response.body.decode(),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("client_stream", [False, True])
@pytest.mark.parametrize(
    ("upstream_code", "expected_code", "expected_message"),
    [
        pytest.param(
            "1308",
            "rate_limit_exceeded",
            "Z.AI Coding Plan rate limit exceeded.",
            id="five-hour-limit",
        ),
        pytest.param(
            "1309",
            "rate_limit_exceeded",
            "Z.AI Coding Plan rate limit exceeded.",
            id="monthly-limit",
        ),
    ],
)
async def test_direct_zai_rate_limit_returns_attributed_http_429(
    monkeypatch: pytest.MonkeyPatch,
    client_stream: bool,
    upstream_code: str,
    expected_code: str,
    expected_message: str,
) -> None:
    """The Dec25 Z.AI 429 leaves as 429 with provider attribution intact."""

    model = "zai_coding_plan/glm-5.3"
    exc = _mapped_openai_failure(
        provider="zai_coding_plan",
        model="glm-5.3",
        message=f"Usage limit reached for 5 hour. Your limit will reset at 2026-12-25 13:53:51 ({upstream_code})",
        status_code=429,
        body={
            "error": {
                "code": upstream_code,
                "message": "Usage limit reached for 5 hour. Your limit will reset at 2026-12-25 13:53:51",
            }
        },
    )
    assert isinstance(exc, litellm.RateLimitError)

    raised, counts = await _dispatch(
        monkeypatch,
        model=model,
        failing_handler="_handle_codex_zai_coding_plan_adapter_route",
        exc=exc,
        client_stream=client_stream,
    )
    assert isinstance(raised, HTTPException)
    assert raised.status_code == 429
    detail = raised.detail
    assert detail["error"]["type"] == "rate_limit_error"
    assert detail["error"]["code"] == expected_code
    assert detail["error"]["message"] == expected_message
    # The provider message carries reset semantics that alias selection reads.
    # It must stay off the client-facing body.
    request = _request()
    rendered = await _rendered_error(request, raised)
    assert "2026-12-25 13:53:51" not in rendered["raw"]
    assert getattr(raised, "attempted_provider_call", False) is True
    _only_expected_handler(counts, "_handle_codex_zai_coding_plan_adapter_route")


@pytest.mark.asyncio
@pytest.mark.parametrize("client_stream", [False, True])
async def test_direct_alibaba_timeout_returns_attributed_http_504(
    monkeypatch: pytest.MonkeyPatch,
    client_stream: bool,
) -> None:
    """The Dec29 Alibaba ``litellm.Timeout`` leaves as 504, not an ASGI 500."""

    exc = _mapped_timeout(provider="alibaba_token_plan", model="qwen3.8-max")
    raised, counts = await _dispatch(
        monkeypatch,
        model="alibaba_token_plan/qwen3.8-max",
        failing_handler="_handle_codex_alibaba_token_plan_adapter_route",
        exc=exc,
        client_stream=client_stream,
    )
    assert isinstance(raised, HTTPException)
    assert raised.status_code == 504
    detail = raised.detail
    assert detail["error"]["type"] == "timeout_error"
    assert detail["error"]["code"] == "upstream_timeout"
    assert detail["error"]["message"] == "Alibaba Token Plan request timed out."
    assert getattr(raised, "attempted_provider_call", False) is True
    _only_expected_handler(counts, "_handle_codex_alibaba_token_plan_adapter_route")


@pytest.mark.asyncio
@pytest.mark.parametrize("client_stream", [False, True])
@pytest.mark.parametrize(
    ("openai_status", "expected_type", "expected_code", "expected_message"),
    [
        pytest.param(
            500,
            "upstream_error",
            "upstream_connection_error",
            "Alibaba Token Plan upstream connection failed.",
            id="internal-server-error",
        ),
    ],
)
async def test_direct_alibaba_transport_failure_returns_attributed_http_502(
    monkeypatch: pytest.MonkeyPatch,
    client_stream: bool,
    openai_status: int,
    expected_type: str,
    expected_code: str,
    expected_message: str,
) -> None:
    """The Dec27/29 Alibaba aiohttp connection failures leave as 502."""

    exc = _mapped_openai_failure(
        provider="alibaba_token_plan",
        model="qwen3.8-max",
        message="Connection error.",
        status_code=openai_status,
    )
    raised, counts = await _dispatch(
        monkeypatch,
        model="alibaba_token_plan/qwen3.8-max",
        failing_handler="_handle_codex_alibaba_token_plan_adapter_route",
        exc=exc,
        client_stream=client_stream,
    )
    assert isinstance(raised, HTTPException)
    assert raised.status_code == 502
    detail = raised.detail
    assert detail["error"]["type"] == expected_type
    assert detail["error"]["code"] == expected_code
    assert detail["error"]["message"] == expected_message
    assert getattr(raised, "attempted_provider_call", False) is True
    _only_expected_handler(counts, "_handle_codex_alibaba_token_plan_adapter_route")


@pytest.mark.asyncio
async def test_unrelated_direct_handler_failure_is_not_translated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the evidenced mapped classes are translated; the rest keep behavior."""

    exc = ValueError("local adapter bug")
    with pytest.raises(ValueError, match="local adapter bug"):
        await _dispatch(
            monkeypatch,
            model="alibaba_token_plan/qwen3.8-max",
            failing_handler="_handle_codex_alibaba_token_plan_adapter_route",
            exc=exc,
            client_stream=False,
        )
