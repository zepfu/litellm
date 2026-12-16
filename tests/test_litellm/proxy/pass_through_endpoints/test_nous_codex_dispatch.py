"""Stubbed Codex passthrough dispatch for direct Nous inference.

HTTP is stubbed. No live Nous, OpenRouter, or Hermes file reads.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import Response
from starlette.requests import Request

from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_candidate_calls,
    model_resolution,
    response_utils,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_compiler import (
    compile_yaml,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    error_signals,
    snapshot_select,
)

_ADAPTER_MODEL = "stealth/ox-alpha"
_LONGCAT_ADAPTER_MODEL = "meituan/longcat-2.0:free"
_CODEX_NOUS_ROUTE_FAMILY = "codex_nous_chat_completions_adapter"
_NOUS_CHAT_COMPLETIONS_URL = (
    "https://inference-api.nousresearch.com/v1/chat/completions"
)
_FIXTURE_JWT = "fixture-nous-invoke-jwt-do-not-leak"


def _request() -> MagicMock:
    request = MagicMock()
    request.headers = {}
    request.scope = {}
    request.state = MagicMock()
    return request


def _openai_responses_endpoint(endpoint: str) -> bool:
    normalized = endpoint.strip()
    if not normalized.startswith("/"):
        normalized = f"/{normalized}"
    return normalized in {"/v1/responses", "/responses"} or normalized.startswith(
        "/v1/responses/"
    )


@pytest.mark.asyncio
async def test_direct_nous_uses_native_adapter_with_codex_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.aawm_agent_identity import _build_session_history_record
    from litellm.integrations.aawm_agent_identity.provider_normalize import (
        _normalize_session_history_provider,
    )
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as host,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        codex_oauth,
        session_affinity,
    )

    body = {"model": "nous/upstage/solar-mini-4-5:free", "input": "hello"}
    monkeypatch.setenv("LITELLM_CODEX_OAUTH_INVENTORY", "{}")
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
            AsyncMock(
                side_effect=AssertionError("Direct Nous cannot select OpenAI auth")
            ),
        )
    credentials = MagicMock(
        side_effect=AssertionError("Direct Nous cannot select OpenAI API keys")
    )
    monkeypatch.setattr(
        host.passthrough_endpoint_router, "get_credentials", credentials
    )
    monkeypatch.setattr(
        session_affinity,
        "get_session_owner_record",
        AsyncMock(return_value=(None, "stock-thread", None)),
    )
    guard = AsyncMock()
    monkeypatch.setattr(
        session_affinity, "ensure_session_owner_guard_for_request", guard
    )
    native_response = Response(content=b"native Nous")
    native = AsyncMock(return_value=native_response)
    monkeypatch.setattr(
        host, "_handle_codex_nous_chat_completions_adapter_route", native
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/responses",
            "headers": [(b"x-codex-thread-id", b"stock-thread")],
            "query_string": b"",
        }
    )

    response = await host.openai_proxy_route(
        "responses", request, Response(), UserAPIKeyAuth()
    )

    assert response is native_response
    native.assert_awaited_once()
    assert native.await_args.kwargs["adapter_model"] == "upstage/solar-mini-4-5:free"
    metadata = native.await_args.kwargs["prepared_request_body"]["litellm_metadata"]
    assert metadata["passthrough_route_family"] == _CODEX_NOUS_ROUTE_FAMILY
    assert _normalize_session_history_provider("openai", body["model"], metadata) == (
        "nous"
    )
    history_record = _build_session_history_record(
        kwargs={
            "model": native.await_args.kwargs["adapter_model"],
            "custom_llm_provider": "openai",
            "call_type": "acompletion",
            "litellm_call_id": "direct-nous-trace",
            "litellm_params": {
                "metadata": metadata,
            },
        },
        result={
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
        },
        start_time=None,
        end_time=None,
    )
    assert history_record is not None
    assert history_record["session_id"] == "stock-thread"
    assert history_record["provider"] == "nous"
    assert history_record["model"] == body["model"]
    assert history_record["response_cost_usd"] == 0
    codex_oauth.select_and_bind_direct_codex_oauth_inventory.assert_not_awaited()
    codex_oauth._load_bound_codex_oauth_auth.assert_not_awaited()
    credentials.assert_not_called()


def test_should_resolve_prefixed_direct_nous_models_on_responses() -> None:
    assert not hasattr(
        model_resolution, "_resolve_anthropic_nous_completion_adapter_model"
    )
    assert (
        "_resolve_anthropic_nous_completion_adapter_model"
        not in model_resolution._HOST_FUNCTION_NAMES
    )

    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as lpe,
    )

    production_resolver = lpe._resolve_codex_nous_chat_completions_adapter_model
    assert production_resolver is not None

    host: dict[str, Any] = {
        "_is_openai_responses_endpoint": _openai_responses_endpoint,
        "_NOUS_PROVIDER": "nous",
    }
    model_resolution.install(host)
    resolve = host["_resolve_codex_nous_chat_completions_adapter_model"]

    assert (
        resolve({"model": "nous/stealth/ox-alpha"}, endpoint="/v1/responses")
        == _ADAPTER_MODEL
    )
    assert (
        resolve(
            {"model": "nous/upstage/solar-pro4:free"},
            endpoint="v1/responses",
        )
        == "upstage/solar-pro4:free"
    )
    assert resolve({"model": "stealth/ox-alpha"}, endpoint="/v1/responses") is None
    assert (
        resolve(
            {"model": "openrouter/stealth/ox-alpha"},
            endpoint="/v1/responses",
        )
        is None
    )
    assert (
        resolve({"model": "nous/stealth/ox-alpha"}, endpoint="/v1/chat/completions")
        is None
    )

    assert production_resolver.__name__ == (
        "_resolve_codex_nous_chat_completions_adapter_model"
    )


@pytest.mark.asyncio
async def test_should_reject_nous_alias_probe_stock_codex_contract_before_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy._types import ProxyException
    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as lpe,
    )
    from litellm.secret_managers import hermes_nous_auth

    jwt_loader = MagicMock(
        side_effect=AssertionError("Nous JWT must not load for incompatible probe")
    )
    completion = AsyncMock(
        side_effect=AssertionError(
            "Nous provider must not run for incompatible probe"
        )
    )
    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", jwt_loader)
    monkeypatch.setattr(litellm, "acompletion", completion)

    with pytest.raises(ProxyException) as exc_info:
        await lpe._handle_codex_nous_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": f"nous/{_ADAPTER_MODEL}",
                "input": "run date",
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "name": "exec_command",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "name": "exec_command",
                },
            },
            adapter_model=_ADAPTER_MODEL,
            use_alias_candidate_probe=True,
        )

    raised = exc_info.value
    assert raised.code == "400"
    assert raised.type == "invalid_request_error"
    assert raised.code != "429"
    assert raised.type != "rate_limit_error"
    assert raised.detail["error"]["code"] == (
        "aawm_codex_auto_agent_candidate_ineligible"
    )
    assert raised.candidate_status == "ineligible"
    assert raised.ineligibility_reason == "contract_incompatible"
    assert raised.failure_phase == "candidate_preflight"
    assert raised.attempted_provider_call is False
    assert "rate_limit_error" not in json.dumps(raised.detail)
    failure_class = error_signals._classify_codex_auto_agent_retryable_exhaustion(
        raised,
        candidate={
            "provider": "nous",
            "model": _ADAPTER_MODEL,
            "route_family": _CODEX_NOUS_ROUTE_FAMILY,
        },
    )
    assert failure_class == "candidate_deterministically_ineligible"
    assert (
        error_signals._get_codex_auto_agent_candidate_cooldown_scope(
            failure_class,
            candidate={
                "provider": "nous",
                "model": _ADAPTER_MODEL,
                "route_family": _CODEX_NOUS_ROUTE_FAMILY,
            },
        )
        == "none"
    )
    jwt_loader.assert_not_called()
    completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_should_accept_nous_alias_probe_longcat_tool_choice_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as lpe,
    )
    from litellm.secret_managers import hermes_nous_auth

    provider_error = RuntimeError("Nous provider reached after adapted preflight")
    jwt_loader = MagicMock(return_value=_FIXTURE_JWT)
    completion = AsyncMock(side_effect=provider_error)
    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", jwt_loader)
    monkeypatch.setattr(litellm, "acompletion", completion)
    monkeypatch.setattr(
        lpe,
        "_nous_catalog_capability_info",
        MagicMock(
            return_value={
                "supports_function_calling": True,
                "supports_native_streaming": True,
                "supports_tool_choice": True,
            }
        ),
    )
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_assemble_headers",
        MagicMock(return_value={"Authorization": f"Bearer {_FIXTURE_JWT}"}),
    )
    monkeypatch.setattr(
        lpe.HttpPassThroughEndpointHelpers,
        "validate_outgoing_egress",
        MagicMock(),
    )
    monkeypatch.setattr(
        lpe,
        "_annotate_request_scope_for_adapted_access_log",
        MagicMock(),
    )
    monkeypatch.setattr(lpe, "_emit_adapted_route_access_log", MagicMock())

    with pytest.raises(RuntimeError) as exc_info:
        await lpe._handle_codex_nous_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": f"nous/{_LONGCAT_ADAPTER_MODEL}",
                "input": "run date",
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "name": "exec_command",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
                "tool_choice": "required",
            },
            adapter_model=_LONGCAT_ADAPTER_MODEL,
            use_alias_candidate_probe=True,
        )

    assert type(exc_info.value) is RuntimeError
    assert str(exc_info.value) == str(provider_error)
    jwt_loader.assert_called_once_with()
    completion.assert_awaited_once()


@pytest.mark.asyncio
async def test_should_preserve_direct_nous_stream_request_provider_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as lpe,
    )
    from litellm.secret_managers import hermes_nous_auth

    provider_error = RuntimeError("Nous provider rejected the request")
    jwt_loader = MagicMock(return_value=_FIXTURE_JWT)
    completion = AsyncMock(side_effect=provider_error)
    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", jwt_loader)
    monkeypatch.setattr(litellm, "acompletion", completion)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_assemble_headers",
        MagicMock(
            return_value={"Authorization": f"Bearer {_FIXTURE_JWT}"}
        ),
    )
    monkeypatch.setattr(
        lpe.HttpPassThroughEndpointHelpers,
        "validate_outgoing_egress",
        MagicMock(),
    )
    monkeypatch.setattr(
        lpe,
        "_annotate_request_scope_for_adapted_access_log",
        MagicMock(),
    )
    monkeypatch.setattr(lpe, "_emit_adapted_route_access_log", MagicMock())

    with pytest.raises(RuntimeError) as exc_info:
        await lpe._handle_codex_nous_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": f"nous/{_ADAPTER_MODEL}",
                "input": "run date",
                "stream": True,
            },
            adapter_model=_ADAPTER_MODEL,
            use_alias_candidate_probe=False,
        )

    assert type(exc_info.value) is RuntimeError
    assert str(exc_info.value) == str(provider_error)
    jwt_loader.assert_called_once_with()
    completion.assert_awaited_once()


@pytest.mark.asyncio
async def test_should_post_to_nous_inference_chat_completions(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.secret_managers import hermes_nous_auth

    captured: dict[str, Any] = {}

    def _close_logging_coroutine(async_coroutine, metadata=None):
        _ = metadata
        close = getattr(async_coroutine, "close", None)
        if callable(close):
            close()

    monkeypatch.setattr(
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        _close_logging_coroutine,
    )
    monkeypatch.setattr(
        hermes_nous_auth, "load_nous_invoke_jwt", lambda: _FIXTURE_JWT
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
        captured["completion"] = kwargs
        return {
            "id": "chatcmpl-nous",
            "object": "chat.completion",
            "created": 1,
            "model": _ADAPTER_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
        }

    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)

    def _validate_outgoing_egress(
        *, url, headers, credential_family, expected_target_family, **kwargs
    ):
        captured["url"] = str(url)
        captured["headers"] = headers
        captured["credential_family"] = credential_family
        captured["expected_target_family"] = expected_target_family
        captured["egress_kwargs"] = kwargs

    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "litellm": litellm,
        "httpx": httpx,
        "Response": Response,
        "HttpPassThroughEndpointHelpers": MagicMock(
            validate_outgoing_egress=_validate_outgoing_egress
        ),
        "_annotate_request_scope_for_adapted_access_log": MagicMock(),
        "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
        "_emit_adapted_route_access_log": MagicMock(),
        "_add_route_family_logging_metadata": lambda body, family: body,
        "_build_responses_response_from_adapter_response": (
            response_utils._build_responses_response_from_adapter_response
        ),
        "_get_proxy_shared_aiohttp_session": lambda: None,
        "BaseOpenAIPassThroughHandler": MagicMock(
            _assemble_headers=MagicMock(
                return_value={"Authorization": f"Bearer {_FIXTURE_JWT}"}
            )
        ),
    }
    codex_candidate_calls.install(host)
    host["HttpPassThroughEndpointHelpers"] = MagicMock(
        validate_outgoing_egress=_validate_outgoing_egress
    )

    bound_handler = host["_handle_codex_nous_chat_completions_adapter_route"]
    try:
        response = await bound_handler(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": f"nous/{_ADAPTER_MODEL}",
                "input": "hello from openai_passthrough",
                "stream": False,
            },
            adapter_model=_ADAPTER_MODEL,
            use_alias_candidate_probe=True,
        )
    finally:
        await GLOBAL_LOGGING_WORKER.stop()
        await litellm.close_litellm_async_clients()

    target_url = captured.get("url") or ""
    completion_kwargs = captured.get("completion") or {}
    api_base = str(completion_kwargs.get("api_base") or "")
    joined = target_url or api_base
    assert _NOUS_CHAT_COMPLETIONS_URL in joined or joined.rstrip("/").endswith(
        "/v1/chat/completions"
    )
    assert "inference-api.nousresearch.com" in joined
    assert completion_kwargs.get("model") == _ADAPTER_MODEL
    assert captured.get("credential_family") == "nous"
    assert captured.get("expected_target_family") == "nous"

    auth_header = ""
    headers = captured.get("headers") or {}
    if isinstance(headers, dict):
        auth_header = str(
            headers.get("Authorization") or headers.get("authorization") or ""
        )
    if not auth_header:
        auth_header = str(completion_kwargs.get("api_key") or "")
    assert "Authorization" in (headers or {}) or auth_header.startswith("Bearer ")
    assert _FIXTURE_JWT in auth_header

    response_body = json.loads(response.body)
    assert response_body["object"] == "response"


@pytest.mark.asyncio
async def test_nous_wire_pairs_codex_commentary_with_tool_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.llms.nous.chat.transformation import NousChatConfig
    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as lpe,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )
    from litellm.secret_managers import hermes_nous_auth

    captured: dict[str, Any] = {}

    def _close_logging_coroutine(async_coroutine, metadata=None):
        _ = metadata
        close = getattr(async_coroutine, "close", None)
        if callable(close):
            close()

    monkeypatch.setattr(
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        _close_logging_coroutine,
    )
    monkeypatch.setattr(
        hermes_nous_auth, "load_nous_invoke_jwt", lambda: _FIXTURE_JWT
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_assemble_headers",
        MagicMock(return_value={"Authorization": f"Bearer {_FIXTURE_JWT}"}),
    )
    monkeypatch.setattr(
        lpe.HttpPassThroughEndpointHelpers,
        "validate_outgoing_egress",
        MagicMock(),
    )
    monkeypatch.setattr(
        lpe,
        "_annotate_request_scope_for_adapted_access_log",
        MagicMock(),
    )
    monkeypatch.setattr(lpe, "_emit_adapted_route_access_log", MagicMock())

    async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
        captured["completion"] = kwargs
        return {
            "id": "chatcmpl-nous",
            "object": "chat.completion",
            "created": 1,
            "model": _ADAPTER_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
        }

    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
    call_ids = ["call_first", "call_second"]
    input_items: list[dict[str, Any]] = [
        {"role": "user", "content": "inspect both files"},
        *[
            {
                "type": "function_call",
                "call_id": call_id,
                "name": "read_file",
                "arguments": json.dumps({"path": path}),
            }
            for call_id, path in zip(call_ids, ("first.py", "second.py"))
        ],
        {"role": "assistant", "content": "Both files are available."},
        *[
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": f"contents of {path}",
            }
            for call_id, path in zip(call_ids, ("first.py", "second.py"))
        ],
    ]
    try:
        await lpe._handle_codex_nous_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": f"nous/{_ADAPTER_MODEL}",
                "input": input_items,
                "stream": False,
            },
            adapter_model=_ADAPTER_MODEL,
        )
    finally:
        await GLOBAL_LOGGING_WORKER.stop()
        await litellm.close_litellm_async_clients()

    wire_request = NousChatConfig().transform_request(
        model=_ADAPTER_MODEL,
        messages=captured["completion"]["messages"],
        optional_params={},
        litellm_params={},
        headers={},
    )
    wire_messages = wire_request["messages"]
    assert [message["role"] for message in wire_messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [tool_call["id"] for tool_call in wire_messages[1]["tool_calls"]] == (
        call_ids
    )
    assert wire_messages[1]["content"] == "Both files are available."
    assert [message["tool_call_id"] for message in wire_messages[2:]] == call_ids
    assert [message["content"] for message in wire_messages[2:]] == [
        "contents of first.py",
        "contents of second.py",
    ]

    ordinary_input = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "continue"},
        {
            "type": "function_call",
            "call_id": "call_null",
            "name": "read_file",
            "arguments": json.dumps({"path": "null.py"}),
        },
        {
            "role": "assistant",
            "content": "Keep this assistant message.",
            "reasoning_content": "Already ordered.",
        },
        {
            "type": "function_call_output",
            "call_id": "call_null",
            "output": "null file contents",
        },
        {
            "type": "function_call",
            "call_id": "call_omitted",
            "name": "read_file",
            "arguments": json.dumps({"path": "omitted.py"}),
        },
        {
            "type": "function_call_output",
            "call_id": "call_omitted",
            "output": "omitted file contents",
        },
    ]
    ordinary_messages = (
        LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=ordinary_input,
            responses_api_request={},
        )
    )
    ordinary_messages[4]["reasoning_content"] = "Already ordered."
    ordinary_messages[6].pop("content")
    ordinary_wire_request = NousChatConfig().transform_request(
        model=_ADAPTER_MODEL,
        messages=ordinary_messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert [message["role"] for message in ordinary_wire_request["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert ordinary_wire_request["messages"][3]["content"] is None
    assert ordinary_wire_request["messages"][4]["content"] == (
        "Keep this assistant message."
    )
    assert ordinary_wire_request["messages"][4]["reasoning_content"] == (
        "Already ordered."
    )
    assert "content" not in ordinary_wire_request["messages"][6]
    assert ordinary_wire_request["messages"] == ordinary_messages


def test_nous_commentary_fold_preserves_supported_assistant_content() -> None:
    from litellm.llms.nous.chat.transformation import NousChatConfig

    def _tool_call(call_id: str) -> dict[str, Any]:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": "read_file", "arguments": "{}"},
        }

    messages = [
        {
            "role": "assistant",
            "content": "Existing text. ",
            "tool_calls": [_tool_call("call_existing")],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Commentary text."}],
        },
        {
            "role": "assistant",
            "content": "Additional string commentary.",
        },
        {
            "role": "tool",
            "content": "file contents",
            "tool_call_id": "call_existing",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("call_null")],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Null-content commentary."}],
        },
        {
            "role": "tool",
            "content": "other file contents",
            "tool_call_id": "call_null",
        },
    ]

    normalized = NousChatConfig._pair_codex_tool_results_with_commentary(messages)

    assert normalized[0]["content"] == [
        {"type": "text", "text": "Existing text. "},
        {"type": "text", "text": "Commentary text."},
        {"type": "text", "text": "Additional string commentary."},
    ]
    assert normalized[2]["content"] == [
        {"type": "text", "text": "Null-content commentary."}
    ]

    noncommentary_messages = [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Keep this reasoning.",
            "tool_calls": [_tool_call("call_reasoning")],
        },
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Do not discard this noncommentary message.",
        },
        {
            "role": "tool",
            "content": "reasoning file contents",
            "tool_call_id": "call_reasoning",
        },
    ]

    assert (
        NousChatConfig._pair_codex_tool_results_with_commentary(
            noncommentary_messages
        )
        == noncommentary_messages
    )


@pytest.mark.asyncio
async def test_alias_candidate_provider_handler_dispatches_nous() -> None:
    sentinel = Response(content=b"nous", status_code=200)
    captured: dict[str, Any] = {}

    async def _handle_nous(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return sentinel

    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "_CODEX_AUTO_AGENT_NOUS_PROVIDER": "nous",
        "_CODEX_AUTO_AGENT_OPENROUTER_PROVIDER": "openrouter",
        "_CODEX_AUTO_AGENT_OPENCODE_PROVIDER": "opencode_zen",
        "_CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER": "opencode_go",
        "_CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER": "kimi_code",
        "_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER": "alibaba_token_plan",
        "_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER": "zai_coding_plan",
        "_CODEX_AUTO_AGENT_XAI_PROVIDER": "xai",
        "_CODEX_AUTO_AGENT_COHERE_PROVIDER": "cohere",
        "_CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER": "cursor_agent",
        "_handle_codex_openrouter_completion_adapter_route": AsyncMock(
            side_effect=AssertionError("openrouter must not win")
        ),
        "_handle_codex_alibaba_token_plan_adapter_route": AsyncMock(
            side_effect=AssertionError("alibaba must not win")
        ),
        "_handle_codex_kimi_chat_completions_adapter_route": AsyncMock(
            side_effect=AssertionError("kimi must not win")
        ),
        "_handle_codex_opencode_zen_adapter_route": AsyncMock(
            side_effect=AssertionError("opencode zen must not win")
        ),
        "_perform_codex_auto_agent_native_openai_request": AsyncMock(
            side_effect=AssertionError("native openai must not win")
        ),
        "_dispatch_auto_agent_alias_candidate_request": None,
    }

    async def _dispatch(*, candidate, provider_handlers, **kwargs: Any) -> Response:
        handler = provider_handlers[candidate["provider"]]
        return await handler()

    host["_dispatch_auto_agent_alias_candidate_request"] = _dispatch
    codex_candidate_calls.install(host)
    host["_handle_codex_nous_chat_completions_adapter_route"] = _handle_nous

    result = await host["_perform_codex_auto_agent_alias_candidate_request"](
        endpoint="/v1/responses",
        request=MagicMock(),
        fastapi_response=MagicMock(),
        user_api_key_dict=MagicMock(),
        candidate={
            "provider": "nous",
            "model": _ADAPTER_MODEL,
            "route_family": _CODEX_NOUS_ROUTE_FAMILY,
        },
        candidate_body={"model": _ADAPTER_MODEL},
        target_url="https://chatgpt.com/backend-api/codex/responses",
        api_key=None,
        forward_headers=False,
    )

    assert result is sentinel
    assert captured["adapter_model"] == _ADAPTER_MODEL
    assert captured["use_alias_candidate_probe"] is True

    with pytest.raises(ValueError, match="codex_nous_chat_completions_adapter"):
        await host["_perform_codex_auto_agent_alias_candidate_request"](
            endpoint="/v1/responses",
            request=MagicMock(),
            fastapi_response=MagicMock(),
            user_api_key_dict=MagicMock(),
            candidate={
                "provider": "nous",
                "model": _ADAPTER_MODEL,
                "route_family": "codex_openrouter_completion_adapter",
            },
            candidate_body={"model": _ADAPTER_MODEL},
            target_url="https://chatgpt.com/backend-api/codex/responses",
            api_key=None,
            forward_headers=False,
        )


def test_direct_anthropic_nous_model_fails_closed() -> None:
    from litellm.proxy.pass_through_endpoints import (
        llm_passthrough_endpoints as lpe,
    )

    assert not hasattr(lpe, "_resolve_anthropic_nous_completion_adapter_model")
    assert not hasattr(
        model_resolution, "_resolve_anthropic_nous_completion_adapter_model"
    )
    assert (
        "_resolve_anthropic_nous_completion_adapter_model"
        not in model_resolution._HOST_FUNCTION_NAMES
    )

    resolved = None
    handler_cls = getattr(lpe, "BaseAnthropicMessagesPassThroughHandler", None)
    generic_resolver = getattr(handler_cls, "_resolve_anthropic_adapter_model", None)
    if callable(generic_resolver):
        try:
            resolved = generic_resolver(
                {"model": "nous/stealth/ox-alpha"},
                endpoint="/v1/messages",
            )
        except Exception:
            resolved = None
    openrouter_resolver = getattr(
        lpe, "_resolve_anthropic_openrouter_completion_adapter_model", None
    )
    if callable(openrouter_resolver):
        try:
            openrouter_resolved = openrouter_resolver(
                {"model": "nous/stealth/ox-alpha"},
                "/v1/messages",
            )
        except TypeError:
            openrouter_resolved = openrouter_resolver(
                {"model": "nous/stealth/ox-alpha"},
                endpoint="/v1/messages",
            )
        if resolved is None:
            resolved = openrouter_resolved
        elif openrouter_resolved is not None:
            resolved = openrouter_resolved
    assert resolved is None or resolved == "nous/stealth/ox-alpha"
    if isinstance(resolved, str):
        assert not resolved.startswith("openrouter/")
        assert resolved != "openrouter/stealth/ox-alpha"


def test_anthropic_snapshot_omits_codex_only_nous_candidate() -> None:
    raw = """\
defaults: {}
aliases:
  - name: mixed-ox-alpha
    candidates:
      - provider: nous
        model: stealth/ox-alpha
        route_family: codex_nous_chat_completions_adapter
        priority: 97
      - provider: openrouter
        model: openrouter/stealth/ox-alpha
        route_family: codex_openrouter_completion_adapter
        anthropic_route_family: anthropic_openrouter_completion_adapter
        priority: 95
"""
    snapshot = compile_yaml(raw)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        selected = snapshot_select._select_snapshot_candidates(
            "mixed-ox-alpha",
            ingress="anthropic",
        )
    finally:
        snapshot_select.set_active_routing_snapshot(previous)
    providers = [candidate["provider"] for candidate in selected]
    models = [candidate["model"] for candidate in selected]
    assert "nous" not in providers
    assert "stealth/ox-alpha" not in models or all(
        candidate["provider"] != "nous" for candidate in selected
    )
    assert "openrouter" in providers
    assert "openrouter/stealth/ox-alpha" in models


@pytest.mark.asyncio
async def test_capacity_and_upstream_errors_keep_status_and_redact_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.secret_managers import hermes_nous_auth

    handler = getattr(
        codex_candidate_calls,
        "_handle_codex_nous_chat_completions_adapter_route",
        None,
    )
    assert handler is not None

    def _close_logging_coroutine(async_coroutine, metadata=None):
        _ = metadata
        close = getattr(async_coroutine, "close", None)
        if callable(close):
            close()

    monkeypatch.setattr(
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        _close_logging_coroutine,
    )
    monkeypatch.setattr(
        hermes_nous_auth, "load_nous_invoke_jwt", lambda: _FIXTURE_JWT
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    def _install_host() -> Any:
        def _validate_outgoing_egress(**_kwargs: Any) -> None:
            return None

        host: dict[str, Any] = {
            "__builtins__": __builtins__,
            "litellm": litellm,
            "httpx": httpx,
            "Response": Response,
            "HttpPassThroughEndpointHelpers": MagicMock(
                validate_outgoing_egress=_validate_outgoing_egress
            ),
            "_annotate_request_scope_for_adapted_access_log": MagicMock(),
            "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
            "_emit_adapted_route_access_log": MagicMock(),
            "_add_route_family_logging_metadata": lambda body, family: body,
            "_get_proxy_shared_aiohttp_session": lambda: None,
            "BaseOpenAIPassThroughHandler": MagicMock(
                _assemble_headers=MagicMock(
                    return_value={"Authorization": f"Bearer {_FIXTURE_JWT}"}
                )
            ),
        }
        codex_candidate_calls.install(host)
        host["HttpPassThroughEndpointHelpers"] = MagicMock(
            validate_outgoing_egress=_validate_outgoing_egress
        )
        return host.get(
            "_handle_codex_nous_chat_completions_adapter_route",
            handler,
        )

    async def _run_status(status_code: int) -> tuple[int, str]:
        async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            error = httpx.HTTPStatusError(
                f"upstream failed access_token={_FIXTURE_JWT}",
                request=httpx.Request(
                    "POST", _NOUS_CHAT_COMPLETIONS_URL
                ),
                response=httpx.Response(
                    status_code,
                    text=f"denied token={_FIXTURE_JWT}",
                    request=httpx.Request("POST", _NOUS_CHAT_COMPLETIONS_URL),
                ),
            )
            error.status_code = status_code  # type: ignore[attr-defined]
            error.detail = f"denied token={_FIXTURE_JWT}"  # type: ignore[attr-defined]
            raise error

        monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
        bound_handler = _install_host()
        try:
            response = await bound_handler(
                endpoint="/v1/responses",
                request=_request(),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=MagicMock(),
                prepared_request_body={
                    "model": f"nous/{_ADAPTER_MODEL}",
                    "input": "hello",
                    "stream": False,
                },
                adapter_model=_ADAPTER_MODEL,
                use_alias_candidate_probe=True,
            )
            body = (
                response.body.decode("utf-8")
                if isinstance(response.body, (bytes, bytearray))
                else str(response.body)
            )
            return int(response.status_code), body
        except Exception as exc:
            status = int(getattr(exc, "status_code", 0) or 0)
            detail = str(getattr(exc, "detail", "") or exc)
            if status == 0:
                raise
            return status, detail
        finally:
            await GLOBAL_LOGGING_WORKER.stop()
            await litellm.close_litellm_async_clients()

    for expected_status in (401, 403, 429, 500):
        status, text = await _run_status(expected_status)
        assert status == expected_status
        assert _FIXTURE_JWT not in text


def _nous_missing_auth_text(exc: BaseException) -> str:
    parts = [str(exc), str(getattr(exc, "message", "") or "")]
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        parts.append(json.dumps(detail))
        error = detail.get("error")
        if isinstance(error, dict):
            parts.append(str(error.get("message") or ""))
            parts.append(str(error.get("code") or ""))
    elif detail is not None:
        parts.append(str(detail))
    return "\n".join(parts)


def _assert_nous_jwt_failure_is_candidate_unavailable(exc: BaseException) -> None:
    from litellm.proxy._types import ProxyException

    assert isinstance(exc, ProxyException)
    assert str(getattr(exc, "code", "") or "") == "429"
    assert getattr(exc, "type", None) == "rate_limit_error"
    detail = getattr(exc, "detail", None)
    assert isinstance(detail, dict), f"expected detail dict, got {detail!r}"
    error = detail.get("error")
    assert isinstance(error, dict)
    assert error.get("code") == "aawm_codex_auto_agent_candidate_unavailable"
    text = _nous_missing_auth_text(exc)
    assert "/root/.hermes" not in text
    assert "/root/" not in text
    assert ".hermes/auth.json" not in text
    assert "No such file or directory" not in text


async def _run_nous_jwt_load_failure(
    monkeypatch: pytest.MonkeyPatch,
    *,
    jwt_error: BaseException,
) -> None:
    import litellm
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.proxy._types import ProxyException
    from litellm.secret_managers import hermes_nous_auth

    handler = getattr(
        codex_candidate_calls,
        "_handle_codex_nous_chat_completions_adapter_route",
        None,
    )
    assert handler is not None, "missing _handle_codex_nous_chat_completions_adapter_route"

    def _close_logging_coroutine(async_coroutine, metadata=None):
        _ = metadata
        close = getattr(async_coroutine, "close", None)
        if callable(close):
            close()

    def _raise_jwt_error(**kwargs: Any) -> str:
        _ = kwargs
        raise jwt_error

    acompletion_calls: list[dict[str, Any]] = []

    async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
        acompletion_calls.append(kwargs)
        raise AssertionError("litellm.acompletion must not run when Nous JWT is missing")

    monkeypatch.setattr(
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        _close_logging_coroutine,
    )
    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", _raise_jwt_error)
    monkeypatch.setattr(
        "litellm.secret_managers.hermes_nous_auth.load_nous_invoke_jwt",
        _raise_jwt_error,
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)

    def _validate_outgoing_egress(**kwargs: Any) -> None:
        raise AssertionError(
            "validate_outgoing_egress must not run when Nous JWT is missing"
        )

    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "litellm": litellm,
        "httpx": httpx,
        "Response": Response,
        "HttpPassThroughEndpointHelpers": MagicMock(
            validate_outgoing_egress=_validate_outgoing_egress
        ),
        "_annotate_request_scope_for_adapted_access_log": MagicMock(),
        "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
        "_emit_adapted_route_access_log": MagicMock(),
        "_add_route_family_logging_metadata": lambda body, family: body,
        "_get_proxy_shared_aiohttp_session": lambda: None,
        "BaseOpenAIPassThroughHandler": MagicMock(
            _assemble_headers=MagicMock(
                return_value={"Authorization": f"Bearer {_FIXTURE_JWT}"}
            )
        ),
    }
    codex_candidate_calls.install(host)
    host["HttpPassThroughEndpointHelpers"] = MagicMock(
        validate_outgoing_egress=_validate_outgoing_egress
    )
    bound_handler = host.get(
        "_handle_codex_nous_chat_completions_adapter_route",
        handler,
    )
    try:
        try:
            result = await bound_handler(
                endpoint="/v1/responses",
                request=_request(),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=MagicMock(),
                prepared_request_body={
                    "model": "nous/stealth/ox-alpha",
                    "input": "Reply with exactly the word PONG.",
                    "stream": False,
                },
                adapter_model=_ADAPTER_MODEL,
                use_alias_candidate_probe=True,
            )
        except ProxyException as exc:
            _assert_nous_jwt_failure_is_candidate_unavailable(exc)
        except FileNotFoundError as exc:
            raise AssertionError(
                "FileNotFoundError escaped unwrapped from "
                "_handle_codex_nous_chat_completions_adapter_route"
            ) from exc
        except RuntimeError as exc:
            raise AssertionError(
                "RuntimeError escaped unwrapped from "
                "_handle_codex_nous_chat_completions_adapter_route"
            ) from exc
        else:
            status_code = getattr(result, "status_code", None)
            assert status_code != 500, (
                "missing Nous Hermes JWT must not return HTTP 500; "
                f"got {result!r}"
            )
            raise AssertionError(
                "missing Nous Hermes JWT must raise ProxyException "
                f"(candidate unavailable), got {result!r}"
            )
        assert acompletion_calls == []
    finally:
        await GLOBAL_LOGGING_WORKER.stop()
        await litellm.close_litellm_async_clients()


@pytest.mark.asyncio
async def test_nous_missing_hermes_auth_is_candidate_unavailable_not_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _run_nous_jwt_load_failure(
        monkeypatch,
        jwt_error=FileNotFoundError(
            "[Errno 2] No such file or directory: '/root/.hermes/auth.json'"
        ),
    )


@pytest.mark.asyncio
async def test_nous_missing_jwt_runtimeerror_is_candidate_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _run_nous_jwt_load_failure(
        monkeypatch,
        jwt_error=RuntimeError(
            "Nous Portal invoke JWT is missing from Hermes auth"
        ),
    )


@pytest.mark.asyncio
async def test_nous_credential_preflight_is_not_a_provider_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import ProxyException
    from litellm.secret_managers.hermes_nous_auth import NousCredentialPreflightError

    import litellm
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.secret_managers import hermes_nous_auth

    handler = codex_candidate_calls._handle_codex_nous_chat_completions_adapter_route

    def _close_logging_coroutine(async_coroutine, metadata=None):
        _ = metadata
        close = getattr(async_coroutine, "close", None)
        if callable(close):
            close()

    acompletion_calls: list[dict[str, Any]] = []

    async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
        acompletion_calls.append(kwargs)
        raise AssertionError("provider completion must not run for local preflight")

    def _raise_preflight(**kwargs: Any) -> str:
        _ = kwargs
        raise NousCredentialPreflightError(
            "Nous credential file is missing.",
            phase="credential_file_missing",
        )

    monkeypatch.setattr(
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        _close_logging_coroutine,
    )
    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", _raise_preflight)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "litellm": litellm,
        "httpx": httpx,
        "Response": Response,
        "HttpPassThroughEndpointHelpers": MagicMock(),
        "_annotate_request_scope_for_adapted_access_log": MagicMock(),
        "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
        "_emit_adapted_route_access_log": MagicMock(),
        "_add_route_family_logging_metadata": lambda body, family: body,
        "_get_proxy_shared_aiohttp_session": lambda: None,
        "BaseOpenAIPassThroughHandler": MagicMock(
            _assemble_headers=MagicMock(return_value={})
        ),
    }
    codex_candidate_calls.install(host)
    bound_handler = host.get(
        "_handle_codex_nous_chat_completions_adapter_route",
        handler,
    )
    with pytest.raises(ProxyException) as exc_info:
        await bound_handler(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "nous/stealth/ox-alpha",
                "input": "Reply with exactly the word PONG.",
                "stream": False,
            },
            adapter_model=_ADAPTER_MODEL,
            use_alias_candidate_probe=True,
        )
    raised = exc_info.value
    assert str(raised.code) == "400"
    assert raised.type == "invalid_request_error"
    assert raised.failure_phase == "credential_file_missing"
    assert raised.attempted_provider_call is False
    assert raised.provider_cooldown is False
    assert raised.provider_attempt_charge is False
    assert acompletion_calls == []
    rendered = json.dumps(raised.detail)
    assert "429" not in str(raised.code)
    assert "auth.json" not in rendered
    await GLOBAL_LOGGING_WORKER.stop()
    await litellm.close_litellm_async_clients()


def _nous_auth_env(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    for name in (
        "AAWM_NOUS_OAUTH_AUTH_FILE",
        "LITELLM_NOUS_OAUTH_AUTH_FILE",
        "LITELLM_HERMES_AUTH_FILE",
        "AAWM_HERMES_AUTH_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(path))


@pytest.mark.asyncio
async def test_expired_nous_token_is_local_preflight_on_the_live_route(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The handler must load the auth file itself. A stubbed loader hides the 429."""

    import litellm
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.proxy._types import ProxyException

    handler = codex_candidate_calls._handle_codex_nous_chat_completions_adapter_route
    token = "fixture-expired-nous-access-token"
    now = datetime.now(timezone.utc)
    documents = {
        "expired": (now - timedelta(hours=1)).isoformat(),
        "near-expiry": (now + timedelta(seconds=30)).isoformat(),
    }

    def _close_logging_coroutine(async_coroutine, metadata=None):
        _ = metadata
        close = getattr(async_coroutine, "close", None)
        if callable(close):
            close()

    acompletion_calls: list[dict[str, Any]] = []

    async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
        acompletion_calls.append(kwargs)
        raise AssertionError("expired Nous token must not reach provider completion")

    monkeypatch.setattr(
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        _close_logging_coroutine,
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "litellm": litellm,
        "httpx": httpx,
        "Response": Response,
        "HttpPassThroughEndpointHelpers": MagicMock(),
        "_annotate_request_scope_for_adapted_access_log": MagicMock(),
        "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
        "_emit_adapted_route_access_log": MagicMock(),
        "_add_route_family_logging_metadata": lambda body, family: body,
        "_get_proxy_shared_aiohttp_session": lambda: None,
        "BaseOpenAIPassThroughHandler": MagicMock(
            _assemble_headers=MagicMock(return_value={})
        ),
    }
    codex_candidate_calls.install(host)
    bound_handler = host.get(
        "_handle_codex_nous_chat_completions_adapter_route",
        handler,
    )
    try:
        for name, expires_at in documents.items():
            auth_path = tmp_path / f"{name}.json"
            auth_path.write_text(
                json.dumps(
                    {
                        "providers": {
                            "nous": {
                                "access_token": token,
                                "expires_at": expires_at,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            _nous_auth_env(monkeypatch, auth_path)
            before = len(acompletion_calls)
            with pytest.raises(ProxyException) as exc_info:
                await bound_handler(
                    endpoint="/v1/responses",
                    request=_request(),
                    fastapi_response=MagicMock(spec=Response),
                    user_api_key_dict=MagicMock(),
                    prepared_request_body={
                        "model": "nous/stealth/ox-alpha",
                        "input": "Reply with exactly the word PONG.",
                        "stream": False,
                    },
                    adapter_model=_ADAPTER_MODEL,
                    use_alias_candidate_probe=True,
                )
            raised = exc_info.value
            assert str(raised.code) == "400", name
            assert raised.type == "invalid_request_error", name
            assert raised.failure_phase == "credential_expiry", name
            assert raised.attempted_provider_call is False, name
            assert raised.provider_cooldown is False, name
            assert raised.provider_attempt_charge is False, name
            assert len(acompletion_calls) == before, name
            rendered = json.dumps(raised.detail)
            assert token not in rendered
            assert str(auth_path) not in rendered
            assert "429" not in str(raised.code)
    finally:
        await GLOBAL_LOGGING_WORKER.stop()
        await litellm.close_litellm_async_clients()
