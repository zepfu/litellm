"""Nous alias and direct completions carry the server validation opt-in.

The callback reads the reduced logging carrier. Caller metadata and an echoed
header are not that decision.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import Response
from starlette.datastructures import Headers

_ADAPTER_MODEL = "stealth/ox-alpha"
_FIXTURE_JWT = "fixture-nous-invoke-jwt-do-not-leak"
_VALIDATION_HEADER = "x-aawm-cache-validation"
_FORGED_METADATA = {
    "validation_marker": "present",
    "x-aawm-cache-validation": "1",
    "pc16_validation_marker": "present",
    "pc16_server_validation_marker": "present",
}


def _chat_completion() -> dict[str, Any]:
    return {
        "id": "chatcmpl-nous-validation",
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
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
    }


def _request(headers: dict[str, Any]) -> MagicMock:
    request = MagicMock()
    request.headers = headers
    request.scope = {}
    request.state = SimpleNamespace()
    return request


async def _drive_nous(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    import litellm
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe
    from litellm.secret_managers import hermes_nous_auth

    captured: dict[str, Any] = {}

    async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
        captured["completion"] = kwargs
        return _chat_completion()

    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", lambda: _FIXTURE_JWT)
    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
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
    monkeypatch.setattr(lpe, "_annotate_request_scope_for_adapted_access_log", MagicMock())
    monkeypatch.setattr(lpe, "_emit_adapted_route_access_log", MagicMock())
    await lpe._handle_codex_nous_chat_completions_adapter_route(
        endpoint="/v1/responses",
        request=_request({_VALIDATION_HEADER: "1"}),
        fastapi_response=MagicMock(spec=Response),
        user_api_key_dict=MagicMock(),
        prepared_request_body={
            "model": f"nous/{_ADAPTER_MODEL}",
            "input": "hello from cache validation",
            "stream": False,
            "litellm_metadata": dict(_FORGED_METADATA),
            "extra_headers": {_VALIDATION_HEADER: "1"},
        },
        adapter_model=_ADAPTER_MODEL,
        use_alias_candidate_probe=True,
    )
    completion = captured["completion"]
    assert isinstance(completion, dict)
    return completion


def _callback_kwargs(proxy_server_request: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "litellm_params": {
            "metadata": metadata,
            "proxy_server_request": proxy_server_request,
        }
    }


def _classification(
    proxy_server_request: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        attach_pc16_cache_evidence,
    )

    evidence = attach_pc16_cache_evidence(
        {} if metadata is None else metadata,
        identity={
            "logical_call_id": "logical-nous-validation",
            "attempt_id": "attempt-nous-validation",
            "resolved_provider": "nous",
            "wire_model": _ADAPTER_MODEL,
            "endpoint": "acompletion",
            "terminal_outcome": "completed",
        },
        usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        request_kwargs=_callback_kwargs(
            proxy_server_request,
            {} if metadata is None else metadata,
        ),
        server_request=None,
    )
    assert isinstance(evidence, dict)
    classification = evidence["classification"]
    assert isinstance(classification, dict)
    return classification


def _assert_validation(classification: dict[str, Any], *, present: bool) -> None:
    if present:
        assert classification["workload"] == "validation"
        assert classification["workload_source"] == "ingress"
        assert classification["validation_marker"] == "present"
        return
    assert classification["workload"] != "validation"
    assert classification["workload_source"] == "absent"
    assert classification["validation_marker"] == "absent"


def _history_classification(proxy_server_request: dict[str, Any]) -> dict[str, Any]:
    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    record = _build_session_history_record(
        kwargs={
            "model": _ADAPTER_MODEL,
            "custom_llm_provider": "nous",
            "call_type": "acompletion",
            "litellm_call_id": "nous-validation-history",
            "litellm_params": {
                "metadata": {
                    "session_id": "nous-validation-session",
                    "logical_call_id": "logical-nous-validation",
                    **_FORGED_METADATA,
                },
                "proxy_server_request": proxy_server_request,
            },
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        result=_chat_completion(),
        start_time="2026-12-17T00:00:00Z",
        end_time="2026-12-17T00:00:01Z",
    )
    assert record is not None
    return record["metadata"]["pc16_cache_evidence_v1"]["classification"]


def _assert_alias_not_forwarded(completion: dict[str, Any]) -> None:
    rendered = json.dumps(
        {
            field: completion.get(field)
            for field in ("headers", "extra_headers", "messages")
        },
        default=str,
    ).lower()
    assert _VALIDATION_HEADER not in rendered


@pytest.mark.asyncio
async def test_nous_alias_marked_header_reaches_the_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = await _drive_nous(monkeypatch)
    _assert_alias_not_forwarded(completion)
    proxy = completion["proxy_server_request"]
    _assert_validation(_classification(proxy, dict(_FORGED_METADATA)), present=True)
    _assert_validation(_history_classification(proxy), present=True)
    echoed = dict(proxy)
    echoed.pop("pc16_reduced_server_context", None)
    echoed["headers"] = {_VALIDATION_HEADER: "1"}
    _assert_validation(_classification(echoed, dict(_FORGED_METADATA)), present=False)


class _DirectURL:
    path = "/v1/chat/completions"

    def __str__(self) -> str:
        return "http://test/v1/chat/completions"


def _direct_request(headers: dict[str, str]) -> MagicMock:
    request = MagicMock()
    request.method = "POST"
    request.url = _DirectURL()
    request.headers = Headers(headers)
    request.query_params = {}
    request.client = None
    request.state = SimpleNamespace()
    return request


def _stub_proxy_server(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    module = types.ModuleType("litellm.proxy.proxy_server")
    module.llm_router = None  # type: ignore[attr-defined]
    module.premium_user = False  # type: ignore[attr-defined]
    module.open_telemetry_logger = None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", module)


async def _drive_direct(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    *,
    general_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    _stub_proxy_server(monkeypatch)
    return await add_litellm_data_to_request(
        data={
            "model": "nous/upstage/solar-mini-4-5:free",
            "messages": [{"role": "user", "content": "hello"}],
            "metadata": dict(_FORGED_METADATA),
            "litellm_metadata": dict(_FORGED_METADATA),
            **_FORGED_METADATA,
        },
        request=_direct_request(headers),
        user_api_key_dict=UserAPIKeyAuth(),
        proxy_config=MagicMock(),
        general_settings=general_settings or {},
        version="test",
    )


@pytest.mark.asyncio
async def test_direct_completion_stamps_validation_before_reduced_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marked = await _drive_direct(
        monkeypatch,
        {"content-type": "application/json", _VALIDATION_HEADER: "1"},
    )
    proxy = marked["proxy_server_request"]
    _assert_validation(_classification(proxy, dict(_FORGED_METADATA)), present=True)
    _assert_validation(_history_classification(proxy), present=True)
    unmarked = await _drive_direct(
        monkeypatch,
        {"content-type": "application/json"},
    )
    _assert_validation(
        _classification(unmarked["proxy_server_request"], dict(_FORGED_METADATA)),
        present=False,
    )


@pytest.mark.asyncio
async def test_direct_completion_keeps_an_ingress_stamp_without_the_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    _stub_proxy_server(monkeypatch)
    request = _direct_request({"content-type": "application/json"})
    request.state._pc16_server_validation = True
    request.state._pc16_server_workload_kind = "ordinary"
    result = await add_litellm_data_to_request(
        data={
            "model": "nous/upstage/solar-mini-4-5:free",
            "messages": [{"role": "user", "content": "hello"}],
            **_FORGED_METADATA,
        },
        request=request,
        user_api_key_dict=UserAPIKeyAuth(),
        proxy_config=MagicMock(),
        general_settings={},
        version="test",
    )
    _assert_validation(
        _classification(result["proxy_server_request"], dict(_FORGED_METADATA)),
        present=True,
    )


@pytest.mark.asyncio
async def test_direct_completion_does_not_forward_the_validation_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = await _drive_direct(
        monkeypatch,
        {
            "content-type": "application/json",
            _VALIDATION_HEADER: "1",
            "x-request-id": "keep-me",
        },
        general_settings={"forward_client_headers_to_llm_api": True},
    )
    forwarded = {
        str(key).lower(): value for key, value in (result.get("headers") or {}).items()
    }
    assert _VALIDATION_HEADER not in forwarded
    assert forwarded.get("x-request-id") == "keep-me"
    _assert_validation(_classification(result["proxy_server_request"]), present=True)
