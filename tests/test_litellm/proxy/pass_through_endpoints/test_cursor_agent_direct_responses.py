"""Direct Cursor Agent Responses dispatch through the public proxy route."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, Response
from starlette.requests import Request

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as host
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import codex_oauth, session_affinity

_CURSOR_ROUTE_FAMILY = "codex_cursor_agent_aiserver_adapter"


@pytest.mark.parametrize(
    "model",
    [
        "cursor_agent/composer-2.5",
        "cursor_agent/cursor-grok-4.7-high",
    ],
)
@pytest.mark.parametrize("codex_inventory", [False, True])
@pytest.mark.asyncio
async def test_direct_cursor_responses_uses_cursor_adapter(
    model: str,
    codex_inventory: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {"model": model, "input": "hello", "stream": True}
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/responses",
            "headers": [(b"x-codex-thread-id", b"stock-thread")],
            "query_string": b"",
        }
    )
    native_response = Response(content=b"native Cursor")
    native = AsyncMock(return_value=native_response)

    if codex_inventory:
        monkeypatch.setenv("LITELLM_CODEX_OAUTH_INVENTORY", "{}")
    else:
        monkeypatch.delenv("LITELLM_CODEX_OAUTH_INVENTORY", raising=False)
    monkeypatch.setattr(host, "get_request_body", AsyncMock(return_value=body))
    monkeypatch.setattr(
        host,
        "_aresolve_auto_agent_alias_route_host_attribution",
        AsyncMock(return_value={}),
    )
    for operation in (
        "select_and_bind_direct_codex_oauth_inventory",
        "_load_bound_codex_oauth_auth",
    ):
        monkeypatch.setattr(
            codex_oauth,
            operation,
            AsyncMock(side_effect=AssertionError("Direct Cursor cannot select OpenAI credentials")),
        )
    credentials = MagicMock(side_effect=AssertionError("Direct Cursor cannot select OpenAI API keys"))
    monkeypatch.setattr(host.passthrough_endpoint_router, "get_credentials", credentials)
    monkeypatch.setattr(
        session_affinity,
        "get_session_owner_record",
        AsyncMock(return_value=(None, "stock-thread", None)),
    )
    guard = AsyncMock()
    monkeypatch.setattr(session_affinity, "ensure_session_owner_guard_for_request", guard)
    monkeypatch.setattr(
        host,
        "_perform_codex_auto_agent_cursor_agent_request",
        native,
    )
    monkeypatch.setattr(
        host,
        "create_pass_through_route",
        AsyncMock(side_effect=AssertionError("Direct Cursor cannot reach the OpenAI handler")),
    )

    response = await host.openai_proxy_route("responses", request, Response(), UserAPIKeyAuth())

    assert response is native_response
    native.assert_awaited_once()
    assert native.await_args.kwargs["candidate"] == {
        "provider": "cursor_agent",
        "model": model,
        "route_family": _CURSOR_ROUTE_FAMILY,
    }
    metadata = native.await_args.kwargs["candidate_body"]["litellm_metadata"]
    assert metadata["passthrough_route_family"] == _CURSOR_ROUTE_FAMILY
    assert metadata["codex_auto_agent_selected_provider"] == "cursor_agent"
    assert metadata["codex_auto_agent_selected_model"] == model
    assert metadata["codex_auto_agent_selected_route_family"] == _CURSOR_ROUTE_FAMILY
    from litellm.integrations.aawm_agent_identity import _normalize_session_history_provider

    assert _normalize_session_history_provider("openai", model, metadata) == "cursor_agent"
    codex_oauth.select_and_bind_direct_codex_oauth_inventory.assert_not_awaited()
    codex_oauth._load_bound_codex_oauth_auth.assert_not_awaited()
    credentials.assert_not_called()
    host.create_pass_through_route.assert_not_awaited()
    guard.assert_awaited_once()
    assert guard.await_args.kwargs["requested_attributes"]["provider"] == "cursor_agent"
    assert guard.await_args.kwargs["requested_attributes"]["route_family"] == _CURSOR_ROUTE_FAMILY
    assert guard.await_args.kwargs["alias_model"] == model


@pytest.mark.asyncio
async def test_cursor_responses_subpath_fails_closed_before_credential_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {"model": "cursor_agent/composer-2.5", "input": "hello"}
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/responses/compact",
            "headers": [(b"x-codex-thread-id", b"stock-thread")],
            "query_string": b"",
        }
    )
    # Inventory makes every explicit Responses model an OpenAI credential
    # candidate, which is exactly the leak this guard must precede.
    monkeypatch.setenv("LITELLM_CODEX_OAUTH_INVENTORY", "{}")
    monkeypatch.setattr(host, "get_request_body", AsyncMock(return_value=body))
    inventory = AsyncMock(side_effect=AssertionError("Unsupported Cursor operation cannot bind OpenAI credentials"))
    monkeypatch.setattr(codex_oauth, "select_and_bind_direct_codex_oauth_inventory", inventory)
    credentials = MagicMock(side_effect=AssertionError("Unsupported Cursor operation cannot select OpenAI API keys"))
    monkeypatch.setattr(host.passthrough_endpoint_router, "get_credentials", credentials)
    native = AsyncMock(side_effect=AssertionError("Unsupported Cursor operation cannot reach the Cursor adapter"))
    monkeypatch.setattr(host, "_perform_codex_auto_agent_cursor_agent_request", native)

    with pytest.raises(HTTPException) as exc_info:
        await host.openai_proxy_route("responses/compact", request, Response(), UserAPIKeyAuth())

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["error"]["code"] == "aawm_cursor_agent_unsupported_responses_operation"
    inventory.assert_not_awaited()
    credentials.assert_not_called()
    native.assert_not_awaited()


def test_direct_cursor_resolution_is_exact_and_responses_only() -> None:
    resolve = host._resolve_codex_cursor_agent_adapter_model

    assert resolve({"model": "cursor_agent/composer-2.5"}, endpoint="/v1/responses") == "cursor_agent/composer-2.5"
    assert (
        resolve({"model": "cursor_agent/cursor-grok-4.7-high"}, endpoint="responses")
        == "cursor_agent/cursor-grok-4.7-high"
    )
    assert resolve({"model": "cursor_agent/unknown"}, endpoint="/v1/responses") is None
    assert resolve({"model": "cursor_agent/"}, endpoint="/v1/responses") is None
    assert resolve({"model": "cursor_agent/composer-2.5"}, endpoint="/v1/chat/completions") is None
    assert resolve({"model": "cursor_agent/composer-2.5"}, endpoint="responses/compact") is not None
