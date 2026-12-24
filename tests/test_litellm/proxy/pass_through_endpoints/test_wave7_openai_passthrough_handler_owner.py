"""Wave 7 owner tests: openai_passthrough_handler module.

Focused module-local tests for the extracted
``BaseOpenAIPassThroughHandler`` body now owned by
``aawm_adapter_runtime/openai_passthrough_handler.py``.

Covers:
- OpenAIPassThroughHandlerRuntime frozen-dataclass contract
- Pure utility methods (_join_url_paths, _normalize_endpoint_for_target)
- _assemble_headers / _append_openai_beta_header DI delegation
- _prepare_openai_oa_xai_context parity (success, None, fail-closed)
- _prepare_openai_grok_native_oauth_context parity (success, None, fail-closed)
- _base_openai_pass_through_handler GET/POST dispatch parity
- Unconfigured-runtime RuntimeError
- No module-scope god-module import (AST structural pin)
- build_runtime_from_host fail-closed on missing host attributes

Write-only surface: this file. No production edits.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

import litellm
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy import pass_through_endpoints as pass_through_package
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.request_metadata import (
    _aresolve_auto_agent_alias_route_host_attribution,
)

from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_passthrough_handler import (
    BaseOpenAIPassThroughHandler,
    OpenAIPassThroughHandlerRuntime,
    build_runtime_from_host,
    install_runtime,
)

MODULE_PATH = Path(
    __import__(
        "litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_passthrough_handler",
        fromlist=["__file__"],
    ).__file__
).resolve()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_runtime(**overrides: Any) -> OpenAIPassThroughHandlerRuntime:
    """Build a runtime with no-op defaults; override individual seams."""
    defaults: dict[str, Any] = dict(
        prepare_oa_xai_passthrough_request_fn=AsyncMock(
            return_value=(False, None, None)
        ),
        is_openai_responses_endpoint_fn=lambda ep: "/responses" in ep,
        to_xai_native_passthrough_model_fn=lambda m: m,
        get_openai_passthrough_route_family_fn=lambda ep: "responses",
        merge_litellm_metadata_fn=lambda body, **kw: body,
        prepare_grok_native_oauth_passthrough_request_fn=AsyncMock(
            return_value=(False, None, {}, {})
        ),
        join_grok_passthrough_url_fn=lambda **kw: "https://grok.test/v1/responses",
        request_uses_codex_native_auth_fn=lambda req: False,
        resolve_codex_auto_agent_alias_model_fn=lambda body, **kw: None,
        resolve_auto_agent_alias_route_host_attribution_fn=AsyncMock(
            return_value={
                "client_ip": None,
                "client_ip_source": None,
                "host_name": None,
                "host_name_source": None,
            }
        ),
        add_route_family_logging_metadata_fn=lambda body, fam: body,
        apply_codex_tool_description_patches_fn=lambda body: (body, []),
        drop_unsupported_codex_hosted_tools_fn=lambda body: (body, []),
        drop_unsupported_codex_request_params_fn=lambda body: (body, []),
        drop_unsupported_codex_input_items_fn=lambda body: (body, []),
        is_oa_xai_request_body_fn=lambda body: False,
        is_grok_native_oauth_request_body_fn=lambda body: False,
        drop_tool_choice_without_tools_fn=lambda body: (body, []),
        add_codex_request_breakout_logging_metadata_fn=lambda body: body,
        prepare_request_body_for_passthrough_observability_fn=lambda **kw: kw.get(
            "request_body", {}
        ),
        safe_set_request_parsed_body_fn=MagicMock(),
        get_request_body_fn=AsyncMock(return_value={}),
        create_pass_through_route_fn=MagicMock(),
        try_dispatch_codex_request_fn=AsyncMock(return_value=None),
        validate_codex_auto_agent_responses_payload_fn=AsyncMock(
            side_effect=lambda response, **kwargs: response
        ),
        is_assistants_api_request_fn=lambda req: False,
    )
    defaults.update(overrides)
    return OpenAIPassThroughHandlerRuntime(**defaults)


def _fake_request(method: str = "GET") -> MagicMock:
    req = MagicMock()
    req.method = method
    req.url = httpx.URL("http://localhost:4000/v1/responses")
    req.headers = {}
    return req


def _synthetic_host() -> ModuleType:
    """Return a complete host publication without importing the god module."""
    host = ModuleType(
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
    )
    callbacks: dict[str, Any] = {
        "_prepare_oa_xai_passthrough_request": AsyncMock(
            return_value=(False, None, None)
        ),
        "_is_openai_responses_endpoint": lambda ep: "/responses" in ep,
        "_to_xai_native_passthrough_model": lambda model: model,
        "_get_openai_passthrough_route_family": lambda ep: "responses",
        "_merge_litellm_metadata": lambda body, **kwargs: body,
        "_prepare_grok_native_oauth_passthrough_request": AsyncMock(
            return_value=(False, None, {}, {})
        ),
        "_join_grok_passthrough_url": (
            lambda **kwargs: "https://grok.test/v1/responses"
        ),
        "_request_uses_codex_native_auth": lambda request: False,
        "_resolve_codex_auto_agent_alias_model": (
            lambda body, **kwargs: None
        ),
        "_resolve_codex_kimi_chat_completions_adapter_model": (
            lambda body, **kwargs: None
        ),
        "_aresolve_auto_agent_alias_route_host_attribution": AsyncMock(
            return_value={
                "client_ip": None,
                "client_ip_source": None,
                "host_name": None,
                "host_name_source": None,
            }
        ),
        "_add_route_family_logging_metadata": lambda body, family: body,
        "_adapt_codex_custom_tools_to_functions_from_request_body": (
            lambda body: (body, [])
        ),
        "_adapt_codex_namespace_tools_to_functions_from_request_body": (
            lambda body: (body, [])
        ),
        "_apply_codex_tool_description_patches_to_request_body": (
            lambda body: (body, [])
        ),
        "_drop_unsupported_codex_hosted_tools_from_request_body": (
            lambda body: (body, [])
        ),
        "_drop_unsupported_codex_request_params_from_request_body": (
            lambda body: (body, [])
        ),
        "_drop_unsupported_codex_input_items_from_request_body": (
            lambda body: (body, [])
        ),
        "_is_oa_xai_request_body": lambda body: False,
        "_is_grok_native_oauth_request_body": lambda body: False,
        "_drop_tool_choice_without_tools_from_request_body": (
            lambda body: (body, [])
        ),
        "_add_codex_request_breakout_logging_metadata": lambda body: body,
        "_prepare_request_body_for_passthrough_observability": (
            lambda **kwargs: kwargs["request_body"]
        ),
        "_safe_set_request_parsed_body": MagicMock(),
        "get_request_body": AsyncMock(return_value={}),
        "create_pass_through_route": MagicMock(
            return_value=AsyncMock(return_value="synthetic-response")
        ),
        "try_dispatch_codex_request": AsyncMock(return_value=None),
        "_validate_codex_auto_agent_responses_payload": AsyncMock(
            side_effect=lambda response, **kwargs: response
        ),
    }
    for name, callback in callbacks.items():
        setattr(host, name, callback)
    return host


@contextmanager
def _synthetic_host_publication(host: ModuleType):
    """Publish a synthetic god module through both import resolution paths."""
    module_name = (
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
    )
    with (
        patch.dict(sys.modules, {module_name: host}),
        patch.object(
            pass_through_package,
            "llm_passthrough_endpoints",
            host,
            create=True,
        ),
    ):
        yield


@pytest.fixture(autouse=True)
def _clean_runtime():
    """Ensure runtime is cleared before and after each test."""
    BaseOpenAIPassThroughHandler._runtime = None
    yield
    BaseOpenAIPassThroughHandler._runtime = None


# ---------------------------------------------------------------------------
# Frozen dataclass contract
# ---------------------------------------------------------------------------


class TestRuntimeDataclass:
    def test_is_frozen_dataclass(self):
        assert dataclasses.is_dataclass(OpenAIPassThroughHandlerRuntime)
        params = OpenAIPassThroughHandlerRuntime.__dataclass_params__  # type: ignore[attr-defined]
        assert params.frozen is True

    def test_expected_field_names(self):
        names = {
            f.name for f in dataclasses.fields(OpenAIPassThroughHandlerRuntime)
        }
        expected = {
            "prepare_oa_xai_passthrough_request_fn",
            "is_openai_responses_endpoint_fn",
            "to_xai_native_passthrough_model_fn",
            "get_openai_passthrough_route_family_fn",
            "merge_litellm_metadata_fn",
            "prepare_grok_native_oauth_passthrough_request_fn",
            "join_grok_passthrough_url_fn",
            "request_uses_codex_native_auth_fn",
            "resolve_codex_auto_agent_alias_model_fn",
            "resolve_codex_kimi_chat_completions_adapter_model_fn",
            "resolve_auto_agent_alias_route_host_attribution_fn",
            "add_route_family_logging_metadata_fn",
            "adapt_codex_custom_tools_to_functions_fn",
            "adapt_codex_namespace_tools_to_functions_fn",
            "apply_codex_tool_description_patches_fn",
            "drop_unsupported_codex_hosted_tools_fn",
            "drop_unsupported_codex_request_params_fn",
            "drop_unsupported_codex_input_items_fn",
            "is_oa_xai_request_body_fn",
            "is_grok_native_oauth_request_body_fn",
            "drop_tool_choice_without_tools_fn",
            "add_codex_request_breakout_logging_metadata_fn",
            "prepare_request_body_for_passthrough_observability_fn",
            "safe_set_request_parsed_body_fn",
            "get_request_body_fn",
            "create_pass_through_route_fn",
            "try_dispatch_codex_request_fn",
            "validate_codex_auto_agent_responses_payload_fn",
            "is_assistants_api_request_fn",
        }
        assert names == expected

    def test_immutable(self):
        rt = _make_runtime()
        with pytest.raises(dataclasses.FrozenInstanceError):
            rt.is_openai_responses_endpoint_fn = lambda ep: True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Unconfigured runtime
# ---------------------------------------------------------------------------


class TestUnconfiguredRuntime:
    def test_get_runtime_raises_when_unconfigured(self):
        with pytest.raises(RuntimeError, match="not configured"):
            BaseOpenAIPassThroughHandler._get_runtime()

    def test_assemble_headers_raises_when_unconfigured(self):
        with pytest.raises(RuntimeError, match="not configured"):
            BaseOpenAIPassThroughHandler._assemble_headers(
                api_key="sk-test", request=_fake_request()
            )

    def test_base_handler_raises_when_unconfigured(self):
        with pytest.raises(RuntimeError, match="not configured"):
            asyncio.run(
                BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                    endpoint="/v1/chat/completions",
                    request=_fake_request(),
                    fastapi_response=MagicMock(),
                    user_api_key_dict=MagicMock(),
                    base_target_url="https://api.openai.com",
                    api_key="sk-test",
                    custom_llm_provider=litellm.LlmProviders.OPENAI,
                )
            )


# ---------------------------------------------------------------------------
# Pure utility methods (no DI)
# ---------------------------------------------------------------------------


class TestJoinUrlPaths:
    def test_no_base_path(self):
        result = BaseOpenAIPassThroughHandler._join_url_paths(
            httpx.URL("https://api.openai.com"),
            "/v1/chat/completions",
            litellm.LlmProviders.OPENAI.value,
        )
        assert "api.openai.com/v1/chat/completions" in result

    def test_with_base_path(self):
        result = BaseOpenAIPassThroughHandler._join_url_paths(
            httpx.URL("https://api.openai.com/backend-api"),
            "/codex/responses",
            litellm.LlmProviders.OPENAI.value,
        )
        assert "/backend-api/codex/responses" in result

    def test_openai_v1_insertion(self):
        result = BaseOpenAIPassThroughHandler._join_url_paths(
            httpx.URL("https://api.openai.com"),
            "/chat/completions",
            litellm.LlmProviders.OPENAI,
        )
        assert "api.openai.com/v1/chat/completions" in result

    def test_non_openai_no_v1_insertion(self):
        result = BaseOpenAIPassThroughHandler._join_url_paths(
            httpx.URL("https://api.x.ai"),
            "/chat/completions",
            litellm.LlmProviders.XAI,
        )
        assert "/v1/" not in result


class TestNormalizeEndpointForTarget:
    def test_plain_endpoint(self):
        result = BaseOpenAIPassThroughHandler._normalize_endpoint_for_target(
            "/v1/chat/completions", "https://api.openai.com"
        )
        assert result == "/v1/chat/completions"

    def test_chatgpt_codex_strips_v1(self):
        result = BaseOpenAIPassThroughHandler._normalize_endpoint_for_target(
            "/v1/responses",
            "https://chatgpt.com/backend-api/codex",
        )
        assert result == "/responses"

    def test_base_v1_strips_v1_prefix(self):
        result = BaseOpenAIPassThroughHandler._normalize_endpoint_for_target(
            "/v1/responses",
            "https://api.example.com/v1",
        )
        assert result == "/responses"

    def test_adds_leading_slash(self):
        result = BaseOpenAIPassThroughHandler._normalize_endpoint_for_target(
            "v1/chat", "https://api.example.com"
        )
        assert result.startswith("/")


# ---------------------------------------------------------------------------
# _assemble_headers / _append_openai_beta_header
# ---------------------------------------------------------------------------


class TestAssembleHeaders:
    def test_with_api_key(self):
        install_runtime(_make_runtime())
        headers = BaseOpenAIPassThroughHandler._assemble_headers(
            api_key="sk-abc", request=_fake_request()
        )
        assert headers["authorization"] == "Bearer sk-abc"
        assert headers["api-key"] == "sk-abc"

    def test_without_api_key(self):
        install_runtime(_make_runtime())
        headers = BaseOpenAIPassThroughHandler._assemble_headers(
            api_key=None, request=_fake_request()
        )
        assert "authorization" not in headers

    def test_extra_headers_merged(self):
        install_runtime(_make_runtime())
        headers = BaseOpenAIPassThroughHandler._assemble_headers(
            api_key="sk-abc",
            request=_fake_request(),
            extra_headers={"x-custom": "val"},
        )
        assert headers["x-custom"] == "val"

    def test_assistants_beta_header_appended(self):
        install_runtime(
            _make_runtime(is_assistants_api_request_fn=lambda req: True)
        )
        headers = BaseOpenAIPassThroughHandler._assemble_headers(
            api_key=None, request=_fake_request()
        )
        assert headers["OpenAI-Beta"] == "assistants=v2"

    def test_assistants_beta_header_not_duplicated(self):
        install_runtime(
            _make_runtime(is_assistants_api_request_fn=lambda req: True)
        )
        headers = BaseOpenAIPassThroughHandler._assemble_headers(
            api_key=None,
            request=_fake_request(),
            extra_headers={"OpenAI-Beta": "assistants=v1"},
        )
        assert headers["OpenAI-Beta"] == "assistants=v1"


# ---------------------------------------------------------------------------
# _prepare_openai_oa_xai_context
# ---------------------------------------------------------------------------


class TestPrepareOaXaiContext:
    def test_returns_none_when_not_prepared(self):
        install_runtime(_make_runtime())
        result = asyncio.run(
            BaseOpenAIPassThroughHandler._prepare_openai_oa_xai_context(
                request=_fake_request("POST"),
                endpoint="/v1/responses",
                request_body={"model": "test"},
            )
        )
        assert result is None

    @pytest.mark.parametrize("failure", [None, ValueError("xAI OAuth credential file not found")])
    def test_fail_closed_on_missing_credential(self, failure):
        install_runtime(
            _make_runtime(
                prepare_oa_xai_passthrough_request_fn=AsyncMock(
                    return_value=(True, None, None), side_effect=failure
                )
            )
        )
        with pytest.raises(HTTPException, match="managed xAI OAuth credential") as caught:
            asyncio.run(
                BaseOpenAIPassThroughHandler._prepare_openai_oa_xai_context(
                    request=_fake_request("POST"),
                    endpoint="/v1/responses",
                    request_body={"model": "test"},
                )
            )

        assert caught.value.status_code == 503
        assert caught.value.detail["attempted_provider_call"] is False
        assert caught.value.detail["failure_phase"] == "credential_readiness"

    def test_success_returns_tuple(self):
        install_runtime(
            _make_runtime(
                prepare_oa_xai_passthrough_request_fn=AsyncMock(
                    return_value=(True, "https://api.x.ai", "xai-key-123")
                ),
                to_xai_native_passthrough_model_fn=lambda m: f"xai-{m}",
            )
        )
        result = asyncio.run(
            BaseOpenAIPassThroughHandler._prepare_openai_oa_xai_context(
                request=_fake_request("POST"),
                endpoint="/v1/responses",
                request_body={"model": "grok-3"},
            )
        )
        assert result is not None
        base_url, api_key, body, url = result
        assert base_url == "https://api.x.ai"
        assert api_key == "xai-key-123"
        assert "api.x.ai" in url


# ---------------------------------------------------------------------------
# _prepare_openai_grok_native_oauth_context
# ---------------------------------------------------------------------------


class TestPrepareGrokNativeContext:
    def test_returns_none_when_not_prepared(self):
        install_runtime(_make_runtime())
        result = asyncio.run(
            BaseOpenAIPassThroughHandler._prepare_openai_grok_native_oauth_context(
                endpoint="/v1/responses",
                request=_fake_request(),
                request_body={"model": "test"},
                extra_headers=None,
            )
        )
        assert result is None

    def test_fail_closed_on_missing_base_url(self):
        install_runtime(
            _make_runtime(
                prepare_grok_native_oauth_passthrough_request_fn=AsyncMock(
                    return_value=(True, None, {}, {})
                )
            )
        )
        with pytest.raises(Exception, match="Grok target base URL"):
            asyncio.run(
                BaseOpenAIPassThroughHandler._prepare_openai_grok_native_oauth_context(
                    endpoint="/v1/responses",
                    request=_fake_request(),
                    request_body={"model": "test"},
                    extra_headers=None,
                )
            )

    def test_success_merges_headers(self):
        install_runtime(
            _make_runtime(
                prepare_grok_native_oauth_passthrough_request_fn=AsyncMock(
                    return_value=(
                        True,
                        "https://grok.api",
                        {"x-grok": "yes"},
                        {"model": "grok-3"},
                    )
                )
            )
        )
        result = asyncio.run(
            BaseOpenAIPassThroughHandler._prepare_openai_grok_native_oauth_context(
                endpoint="/v1/responses",
                request=_fake_request(),
                request_body={"model": "test"},
                extra_headers={"x-extra": "val"},
            )
        )
        assert result is not None
        base_url, headers, body, url = result
        assert base_url == "https://grok.api"
        assert headers["x-grok"] == "yes"
        assert headers["x-extra"] == "val"
        assert "grok.test" in url


# ---------------------------------------------------------------------------
# _base_openai_pass_through_handler dispatch parity
# ---------------------------------------------------------------------------


class TestBaseHandlerDispatch:
    def _run_handler(self, **overrides: Any) -> Any:
        endpoint_func = AsyncMock(return_value="passthrough-response")
        rt_kwargs: dict[str, Any] = dict(
            create_pass_through_route_fn=MagicMock(
                return_value=endpoint_func
            ),
        )
        rt_kwargs.update(overrides)
        install_runtime(_make_runtime(**rt_kwargs))
        return asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/chat/completions",
                request=_fake_request("GET"),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-test",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
            )
        )

    def test_get_request_creates_passthrough(self):
        result = self._run_handler()
        assert result == "passthrough-response"

    def test_codex_dispatch_short_circuits(self):
        dispatched = MagicMock(name="dispatched-response")
        install_runtime(
            _make_runtime(
                request_uses_codex_native_auth_fn=lambda req: True,
                try_dispatch_codex_request_fn=AsyncMock(
                    return_value=dispatched
                ),
                create_pass_through_route_fn=MagicMock(
                    return_value=AsyncMock()
                ),
            )
        )
        result = asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/responses",
                request=_fake_request("POST"),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-test",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
            )
        )
        assert result is dispatched

    @pytest.mark.parametrize("codex_client", [False, True])
    def test_xai_context_overrides_provider(self, codex_client, monkeypatch):
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity,
        )

        endpoint_func = AsyncMock(return_value="xai-ok")
        create_fn = MagicMock(return_value=endpoint_func)
        reasoning = {"type": "reasoning", "encrypted_content": "issued"}
        body = {"model": "oa_xai/grok-4.7", "input": [reasoning]}

        if codex_client:
            body["client_metadata"] = {"thread_id": "managed-codex-thread"}
            monkeypatch.setattr(
                session_affinity, "ensure_session_owner_guard_for_request", AsyncMock()
            )

        async def prepare_managed(received, **kwargs):
            assert received["input"] == [reasoning]
            received["input"] = []
            return True, "https://api.x.ai", "xai-key"

        install_runtime(
            _make_runtime(
                get_request_body_fn=AsyncMock(return_value=body),
                is_oa_xai_request_body_fn=lambda body: True,
                request_uses_codex_native_auth_fn=lambda req: codex_client,
                drop_unsupported_codex_input_items_fn=lambda data: ({**data, "input": []}, []),
                prepare_oa_xai_passthrough_request_fn=prepare_managed,
                create_pass_through_route_fn=create_fn,
            )
        )
        asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/responses",
                request=_fake_request("POST"),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-test",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
            )
        )
        call_kwargs = create_fn.call_args
        assert call_kwargs.kwargs["responses_wire_owned"] is codex_client
        assert call_kwargs.kwargs.get("egress_credential_family") == "xai_oauth"
        assert call_kwargs.kwargs.get("expected_target_family") == "xai_oauth_api"
        assert call_kwargs.kwargs["_forward_headers"] is False
        assert call_kwargs.kwargs["custom_llm_provider"] == (
            litellm.LlmProviders.XAI.value
        )
        assert call_kwargs.kwargs["custom_headers"]["authorization"] == (
            "Bearer xai-key"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_direct_managed_oa_xai_restores_canonical_namespace_and_ids(
        self,
        stream: bool,
    ):
        from fastapi.responses import Response, StreamingResponse
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as lpe,
        )

        item_id = "fc_685c42deefc0819a822b6936faaa30be0c76bc1491ab6619"
        call_id = "call_direct_oa_xai_spawn"
        request_body = {
            "model": "oa_xai/grok-4.6",
            "stream": stream,
            "previous_response_id": "resp_direct_oa_xai_continuation",
            "tools": [
                {
                    "type": "namespace",
                    "name": "collaboration",
                    "tools": [
                        {
                            "type": "function",
                            "name": "spawn_agent",
                            "description": "Spawn an agent.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "message": {"type": "string"},
                                    "task_name": {"type": "string"},
                                },
                                "required": ["task_name", "message"],
                            },
                        }
                    ],
                }
            ],
            "input": [
                {
                    "type": "function_call",
                    "id": "fc_direct_continuation",
                    "call_id": "call_direct_continuation",
                    "namespace": "collaboration",
                    "name": "spawn_agent",
                    "arguments": json.dumps({
                        "task_name": "review",
                        "message": json.dumps({"cfg047": 1, "encoding": "text", "text": "continue"}),
                    }),
                },
                {
                    "type": "function_call_output",
                    "id": "fco_direct_continuation",
                    "call_id": "call_direct_continuation",
                    "output": "continued",
                },
            ],
        }
        canonical_snapshot = deepcopy(request_body)
        response_body = {
            "id": "resp_direct_oa_xai_result",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "xai/grok-4.6",
            "output": [
                {
                    "type": "function_call",
                    "id": item_id,
                    "call_id": call_id,
                    "name": "spawn_agent",
                    "arguments": json.dumps({
                        "task_name": "review",
                        "message": json.dumps({"cfg047": 1, "encoding": "text", "text": "inspect"}),
                    }),
                }
            ],
        }
        if stream:
            upstream_response = StreamingResponse(
                lpe._responses_sse_from_repaired_response_body(response_body),
                media_type="text/event-stream",
            )
        else:
            upstream_response = Response(
                content=json.dumps(response_body),
                media_type="application/json",
            )
        endpoint_func = AsyncMock(return_value=upstream_response)

        async def prepare_managed_xai(body, **kwargs):
            body["model"] = "xai/grok-4.6"
            return True, "https://api.x.ai", "xai-key"

        install_runtime(
            _make_runtime(
                get_request_body_fn=AsyncMock(return_value=request_body),
                is_oa_xai_request_body_fn=lambda body: True,
                adapt_codex_custom_tools_to_functions_fn=(
                    lpe._adapt_codex_custom_tools_to_functions_from_request_body
                ),
                adapt_codex_namespace_tools_to_functions_fn=(
                    lpe._adapt_codex_namespace_tools_to_functions_from_request_body
                ),
                apply_codex_tool_description_patches_fn=(
                    lpe._apply_codex_tool_description_patches_to_request_body
                ),
                drop_unsupported_codex_hosted_tools_fn=(
                    lpe._drop_unsupported_codex_hosted_tools_from_request_body
                ),
                drop_unsupported_codex_request_params_fn=(
                    lpe._drop_unsupported_codex_request_params_from_request_body
                ),
                drop_unsupported_codex_input_items_fn=(
                    lpe._drop_unsupported_codex_input_items_from_request_body
                ),
                prepare_oa_xai_passthrough_request_fn=prepare_managed_xai,
                to_xai_native_passthrough_model_fn=(
                    lpe._to_xai_native_passthrough_model
                ),
                create_pass_through_route_fn=MagicMock(
                    return_value=endpoint_func
                ),
                validate_codex_auto_agent_responses_payload_fn=(
                    lpe._validate_codex_auto_agent_responses_payload
                ),
            )
        )

        result = await BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
            endpoint="/v1/responses",
            request=_fake_request("POST"),
            fastapi_response=MagicMock(),
            user_api_key_dict=MagicMock(),
            base_target_url="https://api.openai.com",
            api_key="sk-test",
            custom_llm_provider=litellm.LlmProviders.OPENAI,
        )

        assert request_body == canonical_snapshot
        provider_body = endpoint_func.await_args.kwargs["custom_body"]
        assert provider_body["model"] == "grok-4.6"
        assert provider_body["tools"][0]["type"] == "function"
        assert provider_body["tools"][0]["name"] == "spawn_agent"
        assert "namespace" not in provider_body["input"][0]
        assert provider_body["input"][0]["id"] == "fc_direct_continuation"
        assert provider_body["input"][0]["call_id"] == "call_direct_continuation"
        assert provider_body["input"][1] == canonical_snapshot["input"][1]

        if isinstance(result, StreamingResponse):
            chunks = [chunk async for chunk in result.body_iterator]
            rendered = "".join(
                chunk.decode() if isinstance(chunk, bytes) else str(chunk)
                for chunk in chunks
            )
            payloads = [
                json.loads(line.removeprefix("data: "))
                for line in rendered.splitlines()
                if line.startswith("data: {")
            ]
            restored_item = next(
                payload["item"]
                for payload in payloads
                if isinstance(payload.get("item"), dict)
                and payload["item"].get("type") == "function_call"
            )
        else:
            restored_item = json.loads(result.body)["output"][0]

        assert restored_item["namespace"] == "collaboration"
        assert restored_item["id"] == item_id
        assert restored_item["call_id"] == call_id

    def test_grok_responses_has_priority_over_codex_dispatch(self):
        dispatch = AsyncMock(return_value=MagicMock())
        adapt_custom = MagicMock(side_effect=lambda body: (body, []))
        adapt_namespace = MagicMock(side_effect=lambda body: (body, []))
        validate_response = AsyncMock(side_effect=lambda response, **kwargs: response)
        endpoint_func = AsyncMock(return_value="grok-ok")
        create_fn = MagicMock(return_value=endpoint_func)
        install_runtime(
            _make_runtime(
                request_uses_codex_native_auth_fn=lambda request: True,
                is_grok_native_oauth_request_body_fn=lambda body: True,
                prepare_grok_native_oauth_passthrough_request_fn=AsyncMock(
                    return_value=(
                        True,
                        "https://grok.api",
                        {"x-grok-auth": "oauth"},
                        {"model": "grok-native"},
                    )
                ),
                adapt_codex_custom_tools_to_functions_fn=adapt_custom,
                adapt_codex_namespace_tools_to_functions_fn=adapt_namespace,
                validate_codex_auto_agent_responses_payload_fn=validate_response,
                try_dispatch_codex_request_fn=dispatch,
                create_pass_through_route_fn=create_fn,
            )
        )

        result = asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/responses",
                request=_fake_request("POST"),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-original",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
                forward_headers=True,
            )
        )

        assert result == "grok-ok"
        dispatch.assert_not_awaited()
        route_kwargs = create_fn.call_args.kwargs
        assert route_kwargs["_forward_headers"] is False
        assert route_kwargs["custom_llm_provider"] == (
            litellm.LlmProviders.XAI.value
        )
        assert route_kwargs["custom_headers"] == {"x-grok-auth": "oauth"}
        assert route_kwargs["egress_credential_family"] == "xai_grok_oidc"
        adapt_custom.assert_not_called()
        adapt_namespace.assert_not_called()
        validate_response.assert_not_awaited()
        endpoint_func.assert_awaited_once()
        assert endpoint_func.await_args.kwargs["custom_body"] == {
            "model": "grok-native",
            "store": False,
            "stream": True,
        }

    def test_observability_body_is_safe_set_and_forwarded_as_custom_body(self):
        request = _fake_request("POST")
        original_body = {"model": "gpt-4"}
        observed_body = {"model": "gpt-4", "metadata": {"observed": True}}
        safe_set = MagicMock()
        endpoint_func = AsyncMock(return_value="observed-ok")
        install_runtime(
            _make_runtime(
                get_request_body_fn=AsyncMock(return_value=original_body),
                prepare_request_body_for_passthrough_observability_fn=(
                    lambda **kwargs: observed_body
                ),
                safe_set_request_parsed_body_fn=safe_set,
                create_pass_through_route_fn=MagicMock(
                    return_value=endpoint_func
                ),
            )
        )

        result = asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/chat/completions",
                request=request,
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-test",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
            )
        )

        assert result == "observed-ok"
        safe_set.assert_called_once_with(request, observed_body)
        assert endpoint_func.await_args.kwargs["custom_body"] is observed_body

    def test_streaming_url_sets_streaming_route_flag(self):
        create_fn = MagicMock(
            return_value=AsyncMock(return_value="stream-ok")
        )
        install_runtime(_make_runtime(create_pass_through_route_fn=create_fn))

        result = asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/stream",
                request=_fake_request("GET"),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-test",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
            )
        )

        assert result == "stream-ok"
        assert create_fn.call_args.kwargs["is_streaming_request"] is True

    def test_auto_agent_forces_codex_tool_policy_sequence(self):
        events: list[str] = []

        def _step(name: str):
            def _apply(body: dict[str, Any]) -> tuple[dict[str, Any], list]:
                events.append(name)
                return body, []

            return _apply

        dispatch_result = MagicMock(name="auto-agent-dispatch")
        install_runtime(
            _make_runtime(
                resolve_codex_auto_agent_alias_model_fn=(
                    lambda body, **kwargs: "basic"
                ),
                add_route_family_logging_metadata_fn=(
                    lambda body, family: events.append("route") or body
                ),
                adapt_codex_custom_tools_to_functions_fn=_step("custom"),
                adapt_codex_namespace_tools_to_functions_fn=_step("namespace"),
                apply_codex_tool_description_patches_fn=_step("patch"),
                drop_unsupported_codex_hosted_tools_fn=_step("hosted"),
                drop_unsupported_codex_request_params_fn=_step("params"),
                drop_unsupported_codex_input_items_fn=_step("input"),
                is_oa_xai_request_body_fn=(
                    lambda body: events.append("is_oa") or True
                ),
                drop_tool_choice_without_tools_fn=_step("tool_choice"),
                add_codex_request_breakout_logging_metadata_fn=(
                    lambda body: events.append("breakout") or body
                ),
                try_dispatch_codex_request_fn=AsyncMock(
                    return_value=dispatch_result
                ),
            )
        )

        result = asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/responses",
                request=_fake_request("POST"),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-test",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
            )
        )

        assert result is dispatch_result
        assert events == [
            "is_oa",
            "route",
            "custom",
            "namespace",
            "patch",
            "hosted",
            "params",
            "input",
            "tool_choice",
            "breakout",
        ]

    def test_codex_dispatch_awaits_host_attribution_and_merges_metadata(self):
        events: list[str] = []
        expected_host_attribution = {
            "client_ip": "100.110.233.24",
            "client_ip_source": "x-forwarded-for",
            "host_name": "mahaf",
            "host_name_source": "dns",
        }
        request = _fake_request("POST")
        request.state = SimpleNamespace()

        async def fake_aresolve(req, *, allow_blocking_lookup):
            events.append("resolve")
            assert allow_blocking_lookup is True
            assert req is request
            return expected_host_attribution

        async def dispatch_fn(
            *,
            prepared_request_body: dict[str, Any],
            **kwargs: Any,
        ) -> MagicMock:
            events.append("dispatch")
            metadata = prepared_request_body.get("litellm_metadata", {})
            assert metadata["client_ip"] == "100.110.233.24"
            assert metadata["client_ip_source"] == "x-forwarded-for"
            assert metadata["host_name"] == "mahaf"
            assert metadata["host_name_source"] == "dns"
            assert getattr(request.state, "aawm_route_host_attribution") == {
                "client_ip": "100.110.233.24",
                "client_ip_source": "x-forwarded-for",
                "host_name": "mahaf",
                "host_name_source": "dns",
            }
            return MagicMock(name="dispatched-response")

        with patch.dict(
            _aresolve_auto_agent_alias_route_host_attribution.__globals__,
            {
                "aresolve_aawm_route_host_attribution": fake_aresolve,
            },
        ):
            install_runtime(
                _make_runtime(
                    resolve_codex_auto_agent_alias_model_fn=(
                        lambda body, **kwargs: "basic"
                    ),
                    resolve_auto_agent_alias_route_host_attribution_fn=(
                        _aresolve_auto_agent_alias_route_host_attribution
                    ),
                    add_route_family_logging_metadata_fn=lambda body, family: body,
                    try_dispatch_codex_request_fn=dispatch_fn,
                )
            )
            result = asyncio.run(
                BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                    endpoint="/v1/responses",
                    request=request,
                    fastapi_response=MagicMock(),
                    user_api_key_dict=MagicMock(),
                    base_target_url="https://api.openai.com",
                    api_key="sk-test",
                    custom_llm_provider=litellm.LlmProviders.OPENAI,
                )
            )

        assert result is not None
        assert events == ["resolve", "dispatch"]


class TestCodexResponsesEgressContract:
    @pytest.mark.parametrize("subagent", [None, "guardian"])
    def test_native_review_preserves_identity_at_final_header_composition(
        self, subagent, monkeypatch
    ):
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            HttpPassThroughEndpointHelpers,
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import codex_oauth

        body = {
            "model": "codex-auto-review",
            "input": "review",
            "client_metadata": {"x-openai-subagent": "guardian"},
        }
        endpoint_func = AsyncMock(return_value="review-result")
        create_fn = MagicMock(return_value=endpoint_func)
        install_runtime(
            _make_runtime(
                get_request_body_fn=AsyncMock(return_value=deepcopy(body)),
                create_pass_through_route_fn=create_fn,
            )
        )
        request = _fake_request("POST")
        request.state = SimpleNamespace(aawm_direct_codex_ordinary_quota_exempt=True)
        request.headers = {
            "x-pass-X-OpenAI-Subagent": "conflict",
            "x-pass-Authorization": "Bearer caller-token",
            "x-pass-ChatGPT-Account-Id": "caller-account",
        }
        selected = {
            "Authorization": "Bearer selected-token",
            "ChatGPT-Account-Id": "selected-account",
        }
        if subagent is not None:
            selected["x-openai-subagent"] = subagent
        monkeypatch.setattr(
            codex_oauth,
            "_get_bound_codex_oauth_candidate_identity",
            lambda request: {
                "account_label": "account1",
                "account_hash": "hash1",
                "lane_key": "lane1",
                "model": body["model"],
            },
        )
        monkeypatch.setattr(
            codex_oauth,
            "_load_bound_codex_oauth_auth",
            AsyncMock(return_value=SimpleNamespace(headers=selected)),
        )
        asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/responses",
                request=request,
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://chatgpt.com/backend-api/codex",
                api_key=None,
                custom_llm_provider=litellm.LlmProviders.OPENAI,
                extra_headers=selected,
            )
        )
        route = create_fn.call_args.kwargs
        final_headers = HttpPassThroughEndpointHelpers.forward_headers_from_request(
            request_headers=request.headers,
            headers=route["custom_headers"],
            forward_headers=route["_forward_headers"],
            blocked_pass_through_prefixed_headers=route[
                "blocked_pass_through_prefixed_headers"
            ],
        )
        normalized = {key.lower(): value for key, value in final_headers.items()}
        assert normalized["authorization"] == "Bearer selected-token"
        assert normalized["chatgpt-account-id"] == "selected-account"
        assert normalized.get("x-openai-subagent") == subagent
        outbound_body = endpoint_func.await_args.kwargs["custom_body"]
        assert outbound_body["model"] == body["model"]
        assert outbound_body["client_metadata"] == body["client_metadata"]

    @pytest.mark.parametrize(
        "request_body",
        [
            {
                "model": "basic",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": "fresh request",
                    }
                ],
                "stream": False,
            },
            {
                "model": "basic",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": "previous response continuation",
                    }
                ],
                "previous_response_id": "resp_previous",
                "stream": False,
            },
            {
                "model": "basic",
                "input": [
                    {
                        "type": "reasoning",
                        "id": "rs_previous",
                        "summary": [],
                    }
                ],
                "stream": False,
            },
        ],
    )
    def test_codex_responses_always_disable_storage_and_stream(
        self,
        request_body: dict[str, Any],
    ) -> None:
        endpoint_func = AsyncMock(return_value="storage-defaults-ok")
        create_fn = MagicMock(return_value=endpoint_func)
        install_runtime(
            _make_runtime(
                get_request_body_fn=AsyncMock(return_value=deepcopy(request_body)),
                resolve_codex_auto_agent_alias_model_fn=(
                    lambda body, **kwargs: "basic"
                ),
                try_dispatch_codex_request_fn=AsyncMock(return_value=None),
                create_pass_through_route_fn=create_fn,
            )
        )

        result = asyncio.run(
            BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                endpoint="/v1/responses",
                request=_fake_request("POST"),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                base_target_url="https://api.openai.com",
                api_key="sk-test",
                custom_llm_provider=litellm.LlmProviders.OPENAI,
            )
        )

        assert result == "storage-defaults-ok"
        call_kwargs = endpoint_func.await_args.kwargs
        assert call_kwargs["custom_body"]["store"] is False
        assert call_kwargs["custom_body"]["stream"] is True
        assert create_fn.call_args.kwargs["is_streaming_request"] is True


# ---------------------------------------------------------------------------
# AST structural pin: no module-scope god import
# ---------------------------------------------------------------------------


class TestNoGodModuleImport:
    def test_god_import_occurs_only_inside_runtime_builder(self):
        source = MODULE_PATH.read_text()
        tree = ast.parse(source)

        class GodImportVisitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.function_stack: list[str] = []
                self.import_scopes: list[tuple[str, ...]] = []

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.function_stack.append(node.name)
                self.generic_visit(node)
                self.function_stack.pop()

            def visit_Import(self, node: ast.Import) -> None:
                if any(
                    "llm_passthrough_endpoints" in alias.name
                    for alias in node.names
                ):
                    self.import_scopes.append(tuple(self.function_stack))

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                if (
                    node.module
                    and "llm_passthrough_endpoints" in node.module
                ) or any(
                    alias.name == "llm_passthrough_endpoints"
                    for alias in node.names
                ):
                    self.import_scopes.append(tuple(self.function_stack))

        visitor = GodImportVisitor()
        visitor.visit(tree)
        assert visitor.import_scopes == [("build_runtime_from_host",)]


# ---------------------------------------------------------------------------
# build_runtime_from_host fail-closed
# ---------------------------------------------------------------------------


class TestBuildRuntimeFromHost:
    def test_host_callback_monkeypatch_remains_live_after_build_and_install(self):
        host = _synthetic_host()
        with _synthetic_host_publication(host):
            install_runtime(build_runtime_from_host())
            host._merge_litellm_metadata = (
                lambda body, **kwargs: {**body, "late": True}
            )

            result = asyncio.run(
                BaseOpenAIPassThroughHandler._prepare_openai_oa_xai_context(
                    request=_fake_request("POST"),
                    endpoint="/v1/responses",
                    request_body={"model": "grok"},
                )
            )
            assert result is None
            assert BaseOpenAIPassThroughHandler._get_runtime().merge_litellm_metadata_fn(
                {"model": "grok"}
            ) == {"model": "grok", "late": True}

    def test_try_dispatch_monkeypatch_remains_live_after_build_and_install(self):
        host = _synthetic_host()
        dispatched = MagicMock(name="late-dispatched")
        late_dispatch = AsyncMock(return_value=dispatched)
        with _synthetic_host_publication(host):
            install_runtime(build_runtime_from_host())
            host._request_uses_codex_native_auth = lambda request: True
            host.try_dispatch_codex_request = late_dispatch

            result = asyncio.run(
                BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
                    endpoint="/v1/responses",
                    request=_fake_request("POST"),
                    fastapi_response=MagicMock(),
                    user_api_key_dict=MagicMock(),
                    base_target_url="https://api.openai.com",
                    api_key="sk-test",
                    custom_llm_provider=litellm.LlmProviders.OPENAI,
                )
            )

        assert result is dispatched
        late_dispatch.assert_awaited_once()

    def test_route_checks_monkeypatch_remains_live_after_build_and_install(self):
        host = _synthetic_host()
        with (
            _synthetic_host_publication(host),
            patch.object(
                RouteChecks,
                "_is_assistants_api_request",
                return_value=False,
            ) as route_check,
        ):
            install_runtime(build_runtime_from_host())
            route_check.return_value = True
            headers = BaseOpenAIPassThroughHandler._assemble_headers(
                api_key=None,
                request=_fake_request(),
            )

        assert headers["OpenAI-Beta"] == "assistants=v2"
        route_check.assert_called_once()

    def test_missing_required_host_publication_fails_closed(self):
        host = _synthetic_host()
        with _synthetic_host_publication(host):
            install_runtime(build_runtime_from_host())
            del host._merge_litellm_metadata

            with pytest.raises(
                RuntimeError,
                match=r"llm_passthrough_endpoints callback "
                r"'_merge_litellm_metadata' is not published",
            ):
                BaseOpenAIPassThroughHandler._get_runtime().merge_litellm_metadata_fn(
                    {}
                )

    def test_missing_route_checks_publication_fails_closed(self):
        host = _synthetic_host()
        with (
            _synthetic_host_publication(host),
            patch.object(
                RouteChecks,
                "_is_assistants_api_request",
                new=None,
            ),
        ):
            install_runtime(build_runtime_from_host())
            with pytest.raises(
                RuntimeError,
                match=r"RouteChecks callback "
                r"'_is_assistants_api_request' is not published",
            ):
                BaseOpenAIPassThroughHandler._assemble_headers(
                    api_key=None,
                    request=_fake_request(),
                )


# ---------------------------------------------------------------------------
# install_runtime contract
# ---------------------------------------------------------------------------


class TestInstallRuntime:
    def test_install_sets_class_runtime(self):
        rt = _make_runtime()
        install_runtime(rt)
        assert BaseOpenAIPassThroughHandler._runtime is rt

    def test_install_replaces_previous(self):
        rt1 = _make_runtime()
        rt2 = _make_runtime()
        install_runtime(rt1)
        install_runtime(rt2)
        assert BaseOpenAIPassThroughHandler._runtime is rt2
