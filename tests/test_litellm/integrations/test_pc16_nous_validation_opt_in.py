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
_FORGED_MARKER_KEYS = (
    "validation_marker",
    "x-aawm-cache-validation",
    "pc16_validation_marker",
    "pc16_server_validation_marker",
)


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


def _request(headers: dict[str, Any] | None) -> MagicMock:
    request = MagicMock()
    request.headers = {} if headers is None else headers
    request.scope = {}
    request.state = SimpleNamespace()
    return request


def _forged_metadata() -> dict[str, str]:
    return {key: "present" for key in _FORGED_MARKER_KEYS}


def _header_names(value: Any) -> list[str]:
    names: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                names.append(key.lower())
            names.extend(_header_names(item))
    elif isinstance(value, list):
        for item in value:
            names.extend(_header_names(item))
    return names


async def _drive_nous(
    monkeypatch: pytest.MonkeyPatch,
    *,
    headers: dict[str, Any] | None,
    use_alias_candidate_probe: bool,
    forged_metadata: bool,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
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
    monkeypatch.setattr(
        lpe,
        "_annotate_request_scope_for_adapted_access_log",
        MagicMock(),
    )
    monkeypatch.setattr(lpe, "_emit_adapted_route_access_log", MagicMock())
    prepared: dict[str, Any] = {
        "model": f"nous/{_ADAPTER_MODEL}",
        "input": "hello from cache validation",
        "stream": False,
        "litellm_metadata": _forged_metadata() if forged_metadata else {},
    }
    if extra_headers is not None:
        prepared["extra_headers"] = extra_headers
    await lpe._handle_codex_nous_chat_completions_adapter_route(
        endpoint="/v1/responses",
        request=_request(headers),
        fastapi_response=MagicMock(spec=Response),
        user_api_key_dict=MagicMock(),
        prepared_request_body=prepared,
        adapter_model=_ADAPTER_MODEL,
        use_alias_candidate_probe=use_alias_candidate_probe,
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


def _attach(
    proxy_server_request: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
    dispatch_kind: str = "primary",
    attempt_id: str = "attempt-nous-validation",
) -> dict[str, Any]:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        attach_pc16_cache_evidence,
    )

    metadata = {} if metadata is None else metadata
    evidence = attach_pc16_cache_evidence(
        metadata,
        identity={
            "logical_call_id": "logical-nous-validation",
            "attempt_id": attempt_id,
            "attempt_ordinal": 1,
            "resolved_provider": "nous",
            "wire_model": _ADAPTER_MODEL,
            "endpoint": "acompletion",
            "environment": "alpha",
            "deployed_revision": "r27",
            "terminal_outcome": "completed",
            "dispatch_kind": dispatch_kind,
        },
        usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        request_kwargs=_callback_kwargs(proxy_server_request, metadata),
        server_request=None,
    )
    assert isinstance(evidence, dict)
    classification = evidence["classification"]
    assert isinstance(classification, dict)
    return classification


def _assert_marker(classification: dict[str, Any], marker: str) -> None:
    assert classification["validation_marker"] == marker
    if marker == "present":
        assert classification["workload"] == "validation"
        assert classification["workload_source"] == "ingress"
        return
    assert classification["validation_marker"] == "absent"
    assert classification["workload"] != "validation"
    assert classification["workload_source"] == "absent"


def _assert_not_forwarded(completion: dict[str, Any]) -> None:
    proxy = completion["proxy_server_request"]
    assert proxy["headers"] == {}
    assert _VALIDATION_HEADER not in _header_names(proxy.get("headers"))
    for field in ("headers", "extra_headers", "messages", "litellm_metadata", "metadata"):
        assert _VALIDATION_HEADER not in _header_names(completion.get(field))
    rendered = json.dumps(
        {
            key: value
            for key, value in completion.items()
            if key != "proxy_server_request"
        },
        default=str,
    )
    assert "pc16_server_validation_marker" not in rendered
    assert _VALIDATION_HEADER not in rendered.lower()
    for key in _FORGED_MARKER_KEYS:
        metadata = completion.get("litellm_metadata") or {}
        assert key not in metadata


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
                    **_forged_metadata(),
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


@pytest.mark.asyncio
@pytest.mark.parametrize("use_alias_candidate_probe", [True, False])
async def test_nous_alias_marked_header_reaches_the_callback(
    monkeypatch: pytest.MonkeyPatch,
    use_alias_candidate_probe: bool,
) -> None:
    completion = await _drive_nous(
        monkeypatch,
        headers={_VALIDATION_HEADER: "1"},
        use_alias_candidate_probe=use_alias_candidate_probe,
        forged_metadata=True,
        extra_headers={_VALIDATION_HEADER: "1", "X-Request-Id": "nous-validation"},
    )
    _assert_not_forwarded(completion)
    proxy = completion["proxy_server_request"]
    assert proxy["pc16_reduced_server_context"] == {"validation": True}
    _assert_marker(_attach(proxy, metadata=_forged_metadata()), "present")
    if not use_alias_candidate_probe:
        return
    _assert_marker(
        _attach(
            proxy,
            metadata=_forged_metadata(),
            dispatch_kind="fallback",
            attempt_id="attempt-nous-validation-fallback",
        ),
        "present",
    )
    _assert_marker(
        _attach(
            proxy,
            metadata=_forged_metadata(),
            dispatch_kind="retry",
            attempt_id="attempt-nous-validation-retry",
        ),
        "present",
    )
    _assert_marker(_history_classification(proxy), "present")
    echoed = dict(proxy)
    echoed.pop("pc16_reduced_server_context", None)
    echoed["headers"] = {_VALIDATION_HEADER: "1"}
    _assert_marker(_attach(echoed, metadata=_forged_metadata()), "absent")


@pytest.mark.asyncio
async def test_nous_alias_integer_one_counts_and_other_values_stay_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marked = await _drive_nous(
        monkeypatch,
        headers={_VALIDATION_HEADER: 1},
        use_alias_candidate_probe=False,
        forged_metadata=True,
    )
    _assert_not_forwarded(marked)
    _assert_marker(
        _attach(marked["proxy_server_request"], metadata=_forged_metadata()),
        "present",
    )
    for header in (None, "0", True):
        completion = await _drive_nous(
            monkeypatch,
            headers=None if header is None else {_VALIDATION_HEADER: header},
            use_alias_candidate_probe=False,
            forged_metadata=True,
        )
        proxy = completion["proxy_server_request"]
        assert "pc16_reduced_server_context" not in proxy
        _assert_marker(_attach(proxy, metadata=_forged_metadata()), "absent")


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
    forged_metadata: bool,
    general_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    _stub_proxy_server(monkeypatch)

    data: dict[str, Any] = {
        "model": "nous/upstage/solar-mini-4-5:free",
        "messages": [{"role": "user", "content": "hello"}],
    }
    if forged_metadata:
        data["metadata"] = _forged_metadata()
        data["litellm_metadata"] = _forged_metadata()
        data.update(_forged_metadata())
    return await add_litellm_data_to_request(
        data=data,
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
    result = await _drive_direct(
        monkeypatch,
        {
            "content-type": "application/json",
            "x-request-id": "direct-nous",
            _VALIDATION_HEADER: "1",
        },
        forged_metadata=True,
    )
    proxy = result["proxy_server_request"]
    for key in _FORGED_MARKER_KEYS:
        assert key not in result
        assert key not in (result.get("metadata") or {})
        assert key not in (result.get("litellm_metadata") or {})
    assert proxy["pc16_reduced_server_context"]["validation"] is True
    _assert_marker(_attach(proxy, metadata=_forged_metadata()), "present")
    _assert_marker(
        _attach(proxy, metadata=_forged_metadata(), dispatch_kind="fallback"),
        "present",
    )
    _assert_marker(_history_classification(proxy), "present")
    echoed = dict(proxy)
    echoed.pop("pc16_reduced_server_context", None)
    echoed["headers"] = {_VALIDATION_HEADER: "1"}
    _assert_marker(_attach(echoed, metadata=_forged_metadata()), "absent")

    unmarked = await _drive_direct(
        monkeypatch,
        {"content-type": "application/json"},
        forged_metadata=True,
    )
    unmarked_proxy = unmarked["proxy_server_request"]
    assert unmarked_proxy.get("pc16_reduced_server_context") in (None, {})
    _assert_marker(_attach(unmarked_proxy, metadata=_forged_metadata()), "absent")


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
            **_forged_metadata(),
        },
        request=request,
        user_api_key_dict=UserAPIKeyAuth(),
        proxy_config=MagicMock(),
        general_settings={},
        version="test",
    )
    proxy = result["proxy_server_request"]
    assert proxy["pc16_reduced_server_context"] == {
        "workload": "ordinary",
        "validation": True,
    }
    _assert_marker(_attach(proxy, metadata=_forged_metadata()), "present")
    _assert_marker(_history_classification(proxy), "present")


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
        forged_metadata=False,
        general_settings={"forward_client_headers_to_llm_api": True},
    )
    forwarded = {str(key).lower(): value for key, value in (result.get("headers") or {}).items()}
    assert _VALIDATION_HEADER not in forwarded
    assert forwarded.get("x-request-id") == "keep-me"
    proxy = result["proxy_server_request"]
    assert proxy["pc16_reduced_server_context"]["validation"] is True
    _assert_marker(_attach(proxy), "present")
