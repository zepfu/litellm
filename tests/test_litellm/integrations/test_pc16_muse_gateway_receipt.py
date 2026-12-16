"""Gateway send receipt and native Muse cached-token zero."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

import litellm
from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    note_pc16_provider_send,
)
from litellm.proxy.pass_through_endpoints import muse_code_gateway
from litellm.proxy.response_api_endpoints import endpoints as responses_endpoints
from litellm.types.utils import Usage

_SECRET = "secret-muse-gateway-body"
_BEARER = "muse-client-bearer-token"
_HOST_BEARER = "muse-host-bearer-token"
_PRINCIPAL = "pc16museprincipalhashvalue"
_SESSION = "11111111-1111-1111-1111-111111111111"


class _RawAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def _assert_worktree_litellm() -> None:
    assert litellm.__file__.startswith("/home/zepfu/.workspace/pc16-fix-muse/")


def _principal() -> SimpleNamespace:
    return SimpleNamespace(token=_PRINCIPAL)


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(muse_code_gateway.router)
    app.include_router(responses_endpoints.router)

    @app.middleware("http")
    async def _stamp_principal(request: Any, call_next: Any) -> Any:
        request.state.user_api_key_dict = _principal()
        return await call_next(request)

    return app


def _enable(monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_worktree_litellm()
    monkeypatch.setenv("AAWM_MUSE_CODE_FACADE_ENABLED", "1")
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "0")
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "pc16-test")

    async def _instant_sleep(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(muse_code_gateway.asyncio, "sleep", _instant_sleep)


def _install_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> list[httpx.Request]:
    sent: list[httpx.Request] = []

    def _record(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return handler(request)

    monkeypatch.setattr(
        muse_code_gateway,
        "_get_upstream_transport",
        lambda: httpx.MockTransport(_record),
    )
    return sent


def _capture_records(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    queued: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    return queued


def _post(path: str, content: bytes, headers: dict[str, str]) -> httpx.Response:
    async def _send() -> httpx.Response:
        transport = httpx.ASGITransport(app=_app(), client=("127.0.0.1", 49152))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request("POST", path, content=content, headers=headers)

    return asyncio.run(_send())


def _completed_sse(usage: dict[str, Any]) -> bytes:
    event = {
        "type": "response.completed",
        "response": {
            "id": "resp_muse_gateway_receipt",
            "object": "response",
            "status": "completed",
            "model": "muse-spark-1.3-contributor",
            "usage": usage,
        },
    }
    return (
        b"event: response.completed\n"
        + b"data: "
        + json.dumps(event, separators=(",", ":")).encode("utf-8")
        + b"\n\n"
        b"data: [DONE]\n\n"
    )


def _native_body() -> bytes:
    return json.dumps(
        {
            "model": "muse-spark-1.3-contributor",
            "input": [{"role": "user", "content": f"Reply pong. {_SECRET}"}],
            "stream": True,
            "store": False,
            "prompt_cache_key": _SESSION,
            "tools": [{"type": "function", "name": "bash", "description": _SECRET}],
        }
    ).encode("utf-8")


def _native_headers() -> dict[str, str]:
    return {
        "authorization": f"Bearer {_BEARER}",
        "content-type": "application/json",
        "accept": "text/event-stream",
        "user-agent": "muse-build/1.4.25",
        "x-client-id": "tbh:exec",
        "x-tbh-session-id": _SESSION,
    }


def _sse_upstream(raw: bytes) -> Any:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_RawAsyncByteStream((raw,)),
            headers={"content-type": "text/event-stream", "x-request-id": "upstream-receipt"},
            request=request,
        )

    return _handler


def _evidence_records(queued: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = []
    for record in queued:
        metadata = record.get("metadata") if isinstance(record, dict) else None
        evidence = metadata.get("pc16_cache_evidence_v1") if isinstance(metadata, dict) else None
        if isinstance(evidence, dict):
            found.append(record)
    return found


def _sent_digest(request: httpx.Request) -> dict[str, Any]:
    additional: dict[str, Any] = {}
    note_pc16_provider_send(
        SimpleNamespace(model_call_details={"additional_args": additional}),
        request,
    )
    receipt = additional["pc16_provider_send"]
    return {key: value for key, value in receipt.items() if key != "_token"}


def _assert_evidence_digests_sent(
    evidence: dict[str, Any],
    request: httpx.Request,
    *secrets: str,
) -> None:
    expected = _sent_digest(request)
    bounded = evidence["bounded_attempt"]
    assert bounded["message_fingerprint"] == expected["message_fingerprint"]
    assert bounded["outbound_fingerprint"] == expected["outbound_fingerprint"]
    assert expected["message_fingerprint"]
    for key in ("tools_digest", "cache_key_digest", "settings_digest", "session_headers_digest"):
        if expected.get(key) is not None:
            assert bounded.get(key) == expected[key]
    rendered = json.dumps(evidence)
    for secret in secrets:
        assert secret not in rendered
    assert _SECRET in request.content.decode("utf-8")
    assert "complete_input_dict" not in evidence


def test_streamed_native_zero_stays_explicit_and_digests_sent_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    raw = _completed_sse(
        {
            "input_tokens": 21976,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 29,
            "total_tokens": 22005,
        }
    )
    sent = _install_transport(monkeypatch, _sse_upstream(raw))
    queued = _capture_records(monkeypatch)

    response = _post("/responses", _native_body(), _native_headers())

    assert response.status_code == 200
    assert response.content == raw
    assert len(sent) == 1
    records = _evidence_records(queued)
    assert len(records) == 1
    record = records[0]
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    _assert_evidence_digests_sent(evidence, sent[0], _SECRET, _BEARER, _PRINCIPAL)
    assert evidence["cached_read"]["state"] == "explicit_zero"
    assert evidence["cached_read"]["count"] == 0
    assert evidence["cached_read"]["presence"] == "present"
    assert evidence["input"]["count"] == 21976
    assert record["input_tokens"] == 21976
    assert record["output_tokens"] == 29
    assert record["total_tokens"] == 22005
    assert "pc16_provider_send" not in record["metadata"]


def test_streamed_missing_cached_field_stays_unmeasured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    raw = _completed_sse(
        {"input_tokens": 21976, "output_tokens": 29, "total_tokens": 22005}
    )
    sent = _install_transport(monkeypatch, _sse_upstream(raw))
    queued = _capture_records(monkeypatch)

    response = _post("/responses", _native_body(), _native_headers())

    assert response.status_code == 200
    assert response.content == raw
    records = _evidence_records(queued)
    assert len(records) == 1
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    _assert_evidence_digests_sent(evidence, sent[0], _SECRET, _BEARER, _PRINCIPAL)
    assert evidence["cached_read"]["state"] in {"missing", "unknown"}
    assert evidence["cached_read"]["count"] is None
    assert evidence["cached_read"]["state"] != "explicit_zero"
    assert evidence["input"]["count"] == 21976


def test_nonstream_callback_digests_bytes_the_transport_received(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    body = {
        "object": "response",
        "id": "resp_nonstream_receipt",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
        "output": [
            {
                "type": "function_call",
                "id": "fc_pwd",
                "call_id": "call_pwd",
                "name": "exec_command",
                "arguments": "{\"cmd\":\"pwd\"}",
                "status": "completed",
            }
        ],
        "usage": {
            "input_tokens": 40,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 4,
            "total_tokens": 44,
        },
    }
    encoded = json.dumps(body).encode("utf-8")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=encoded,
            headers={"content-type": "application/json"},
            request=request,
        )

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)
    payload = json.dumps(
        {
            "model": "muse-spark-1.3-contributor",
            "input": [{"role": "user", "content": f"Run pwd. {_SECRET}"}],
            "stream": False,
            "prompt_cache_key": _SESSION,
            "tools": [{"type": "function", "name": "exec_command", "description": _SECRET}],
        }
    ).encode("utf-8")
    headers = {
        "content-type": "application/json",
        "accept": "application/json",
        "user-agent": "codex-cli/0.144.6",
    }

    response = _post("/responses", payload, headers)

    assert response.status_code == 200
    assert response.content == encoded
    assert len(sent) == 1
    records = _evidence_records(queued)
    assert len(records) == 1
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    _assert_evidence_digests_sent(evidence, sent[0], _SECRET, _HOST_BEARER, _PRINCIPAL)


def test_receipt_failure_leaves_the_gateway_response_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    raw = _completed_sse(
        {
            "input_tokens": 8,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 1,
            "total_tokens": 9,
        }
    )

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("receipt failed")

    monkeypatch.setattr(muse_code_gateway, "note_pc16_provider_send", _boom)
    _install_transport(monkeypatch, _sse_upstream(raw))
    _capture_records(monkeypatch)

    response = _post("/responses", _native_body(), _native_headers())

    assert response.status_code == 200
    assert response.content == raw


def test_unset_usage_default_zero_stays_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    queued = _capture_records(monkeypatch)
    usage = Usage(prompt_tokens=11, completion_tokens=1, total_tokens=12)
    kwargs = {
        "model": "muse-spark-1.3-contributor",
        "custom_llm_provider": "muse_code",
        "call_type": "pass_through_endpoint",
        "litellm_call_id": "muse_code:response:default-zero",
        "user_api_key_dict": _principal(),
        "litellm_params": {
            "custom_llm_provider": "muse_code",
            "metadata": {
                "session_id": _SESSION,
                "custom_llm_provider": "muse_code",
                "route_family": "muse_code",
            },
        },
        "standard_logging_object": {
            "metadata": {"session_id": _SESSION},
            "session_id": _SESSION,
            "custom_llm_provider": "muse_code",
        },
    }

    async def _run() -> None:
        from litellm.integrations.aawm_agent_identity import (
            aawm_agent_identity_instance,
        )

        started = datetime(2026, 12, 16, tzinfo=UTC)
        await aawm_agent_identity_instance.async_log_success_event(
            kwargs,
            {
                "id": "resp_default_zero",
                "status": "completed",
                "model": "muse-spark-1.3-contributor",
                "usage": usage,
            },
            started,
            started,
        )

    asyncio.run(_run())
    records = _evidence_records(queued)
    assert len(records) == 1
    cached = records[0]["metadata"]["pc16_cache_evidence_v1"]["cached_read"]
    assert cached["state"] == "unknown"
    assert cached["count"] is None
    assert cached["state"] != "explicit_zero"
    assert records[0]["input_tokens"] == 11
