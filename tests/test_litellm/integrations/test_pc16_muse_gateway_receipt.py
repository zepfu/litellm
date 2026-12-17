"""Gateway send receipt and native Muse cached-token zero."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request

from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    note_pc16_provider_send,
)
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.pass_through_endpoints import muse_code_gateway
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_candidate_calls,
)
from litellm.proxy.response_api_endpoints import endpoints as responses_endpoints
from litellm.types.utils import Usage

# Captured before tests replace asyncio.sleep with the zero-wait retry stub.
_REAL_ASYNCIO_SLEEP = asyncio.sleep

_SECRET = "secret-muse-gateway-body"
_BEARER = "muse-client-bearer-token"
_HOST_BEARER = "muse-host-bearer-token"
_RAW_KEY = "sk-pc16-muse-gateway-principal"
_USER_ID = "pc16-user-must-not-leak"
_EMAIL = "pc16-email-must-not-leak@example.test"
_TEAM = "pc16-team-must-not-leak"
_SESSION = "11111111-1111-1111-1111-111111111111"


class _RawAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def _verified_auth() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=_RAW_KEY,
        user_id=_USER_ID,
        user_email=_EMAIL,
        team_id=_TEAM,
    )


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(muse_code_gateway.router)
    app.include_router(responses_endpoints.router)
    return app


def _enable(monkeypatch: pytest.MonkeyPatch) -> None:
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


def _capture_callback_principals(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from litellm.integrations.aawm_agent_identity import aawm_agent_identity_instance

    seen: list[Any] = []
    original = aawm_agent_identity_instance.async_log_success_event

    async def _wrapped(
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        seen.append(kwargs.get("user_api_key_dict"))
        await original(kwargs, response_obj, start_time, end_time)

    monkeypatch.setattr(
        aawm_agent_identity_instance,
        "async_log_success_event",
        _wrapped,
    )
    return seen


def _starlette_request() -> Request:
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/v1/responses",
            "raw_path": b"/openai_passthrough/v1/responses",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"accept", b"text/event-stream"),
                (b"user-agent", b"codex-cli/0.144.6"),
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )


def _alias_body(*, stream: bool) -> dict[str, Any]:
    return {
        "model": "muse-spark-1.3-contributor",
        "input": [{"role": "user", "content": f"Reply pong. {_SECRET}"}],
        "stream": stream,
        "store": False,
        "prompt_cache_key": _SESSION,
        "tools": [{"type": "function", "name": "bash", "description": _SECRET}],
    }


def _post(path: str, content: bytes, headers: dict[str, str]) -> httpx.Response:
    async def _send() -> httpx.Response:
        transport = httpx.ASGITransport(app=_app(), client=("127.0.0.1", 49152))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request("POST", path, content=content, headers=headers)

    return asyncio.run(_send())


def _completed_sse(
    usage: dict[str, Any] | None,
    *,
    response_id: str = "resp_muse_gateway_receipt",
    output: list[dict[str, Any]] | None = None,
) -> bytes:
    response: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
    }
    if usage is not None:
        response["usage"] = usage
    if output:
        response["output"] = output
    event = {
        "type": "response.completed",
        "response": response,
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


def _assert_identity_unavailable(evidence: dict[str, Any], *secrets: str) -> None:
    assert "bounded_attempt" not in evidence
    comparison = evidence["comparison"]
    assert comparison["availability"] == "unavailable"
    assert comparison["reason"] == "identity_unavailable"
    rendered = json.dumps(evidence)
    for secret in secrets:
        assert secret not in rendered


def _assert_projection(principal: Any, hashed: str) -> None:
    assert principal == {"token": hashed}
    assert principal["token"] == hash_token(_RAW_KEY)
    assert principal["token"] != _RAW_KEY
    assert not principal["token"].startswith("sk-")
    assert "api_key" not in principal
    rendered = json.dumps(principal)
    assert _RAW_KEY not in rendered
    assert _USER_ID not in rendered
    assert _EMAIL not in rendered
    assert _TEAM not in rendered


def _zero_usage() -> dict[str, Any]:
    return {
        "input_tokens": 21976,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 29,
        "total_tokens": 22005,
    }


async def _run_gateway(
    *,
    user_api_key_dict: Any,
    stream: bool,
    unverified: bool = False,
) -> Any:
    request = _starlette_request()
    if unverified:
        request.state.aawm_prompt_cache_auth_unverified = True
    response = await muse_code_gateway.proxy_muse_code_responses_candidate(
        request,
        _alias_body(stream=stream),
        user_api_key_dict=user_api_key_dict,
    )
    iterator = getattr(response, "body_iterator", None)
    if iterator is not None:
        async for _chunk in iterator:
            pass
    return response


def test_authenticated_alias_hashed_principal_qualifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    auth = _verified_auth()
    hashed = auth.token
    assert isinstance(hashed, str)
    assert hashed == hash_token(_RAW_KEY)
    raw = _completed_sse(_zero_usage())
    sent = _install_transport(monkeypatch, _sse_upstream(raw))
    queued = _capture_records(monkeypatch)
    principals = _capture_callback_principals(monkeypatch)

    response = asyncio.run(_run_gateway(user_api_key_dict=auth, stream=True))

    assert getattr(response, "status_code", None) == 200
    assert len(sent) == 1
    assert _RAW_KEY.encode("utf-8") not in sent[0].content
    records = _evidence_records(queued)
    qualified = [
        record
        for record in records
        if "bounded_attempt" in record["metadata"]["pc16_cache_evidence_v1"]
    ]
    assert len(qualified) == 1
    record = qualified[0]
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    _assert_evidence_digests_sent(
        evidence,
        sent[0],
        _SECRET,
        _HOST_BEARER,
        _RAW_KEY,
        hashed,
        _USER_ID,
        _EMAIL,
        _TEAM,
    )
    assert evidence["cached_read"]["state"] == "explicit_zero"
    assert evidence["cached_read"]["count"] == 0
    assert evidence["cached_read"]["presence"] == "present"
    assert evidence["input"]["count"] == 21976
    assert record["input_tokens"] == 21976
    assert record["output_tokens"] == 29
    assert record["total_tokens"] == 22005
    assert "pc16_provider_send" not in record["metadata"]
    assert principals
    assert all(principal is not auth for principal in principals if principal is not None)
    projected = [principal for principal in principals if principal is not None]
    assert projected
    for principal in projected:
        _assert_projection(principal, hashed)


def test_anonymous_and_empty_auth_leave_principal_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    raw = _completed_sse(_zero_usage())
    _install_transport(monkeypatch, _sse_upstream(raw))
    queued = _capture_records(monkeypatch)
    principals = _capture_callback_principals(monkeypatch)
    hashed = hash_token(_RAW_KEY)

    asyncio.run(_run_gateway(user_api_key_dict=UserAPIKeyAuth(), stream=True))
    asyncio.run(
        _run_gateway(
            user_api_key_dict={"token": hashed, "api_key": hashed},
            stream=True,
        )
    )
    asyncio.run(
        _run_gateway(
            user_api_key_dict=UserAPIKeyAuth(api_key="raw-not-a-proxy-hash"),
            stream=True,
        )
    )
    response = _post("/responses", _native_body(), _native_headers())

    assert response.status_code == 200
    assert response.content == raw
    records = _evidence_records(queued)
    assert records
    for record in records:
        evidence = record["metadata"]["pc16_cache_evidence_v1"]
        _assert_identity_unavailable(evidence, _SECRET, _BEARER, _HOST_BEARER, _RAW_KEY, hashed)
    assert all(principal is None for principal in principals)


def _assert_callback_omits(principals: list[Any], *secrets: str) -> None:
    assert principals
    assert all(principal is None for principal in principals)
    rendered = json.dumps(principals, default=str)
    for secret in secrets:
        assert secret not in rendered


def test_unverified_sk_echo_is_not_a_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    auth = _verified_auth()
    hashed = auth.token
    assert isinstance(hashed, str)
    assert hashed == hash_token(_RAW_KEY)
    raw = _completed_sse(_zero_usage())
    sent = _install_transport(monkeypatch, _sse_upstream(raw))
    queued = _capture_records(monkeypatch)
    principals = _capture_callback_principals(monkeypatch)

    response = asyncio.run(
        _run_gateway(user_api_key_dict=auth, stream=True, unverified=True)
    )

    assert getattr(response, "status_code", None) == 200
    assert len(sent) == 1
    records = _evidence_records(queued)
    assert len(records) == 1
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    _assert_identity_unavailable(
        evidence,
        _SECRET,
        _HOST_BEARER,
        _RAW_KEY,
        hashed,
        _USER_ID,
        _EMAIL,
        _TEAM,
    )
    assert evidence["cached_read"]["state"] == "explicit_zero"
    assert evidence["cached_read"]["count"] == 0
    _assert_callback_omits(principals, _RAW_KEY, hashed, _USER_ID, _EMAIL, _TEAM)


def test_unrewritten_credentials_are_not_principals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    synthetic = "a" * 64
    prefixed = "hashed-jwt-" + ("ab" * 32)
    raw = _completed_sse(_zero_usage())
    queued = _capture_records(monkeypatch)
    principals = _capture_callback_principals(monkeypatch)

    for credential in (synthetic, prefixed):
        auth = UserAPIKeyAuth(api_key=credential)
        assert auth.token == credential
        assert auth.api_key == credential
        sent = _install_transport(monkeypatch, _sse_upstream(raw))
        queued.clear()
        principals.clear()
        response = asyncio.run(_run_gateway(user_api_key_dict=auth, stream=True))
        assert getattr(response, "status_code", None) == 200
        assert len(sent) == 1
        records = _evidence_records(queued)
        assert len(records) == 1
        evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
        _assert_identity_unavailable(evidence, _SECRET, _HOST_BEARER, credential)
        assert evidence["cached_read"]["state"] == "explicit_zero"
        assert evidence["cached_read"]["count"] == 0
        assert "bounded_attempt" not in evidence
        _assert_callback_omits(principals, credential)


def test_muse_import_does_not_change_auth_provenance() -> None:
    """Creating the same key before or after the gateway import stays rewritten."""

    script = textwrap.dedent(
        """
        import json
        from litellm.proxy._types import (
            UserAPIKeyAuth,
            aawm_check_api_key_rewrote_credential,
        )

        before = UserAPIKeyAuth(api_key="sk-import-order-secret")
        init_before = UserAPIKeyAuth.__init__
        import litellm.proxy.pass_through_endpoints.muse_code_gateway as gateway
        after = UserAPIKeyAuth(api_key="sk-import-order-secret")
        synthetic = UserAPIKeyAuth(api_key="a" * 64)
        assert UserAPIKeyAuth.__init__ is init_before
        assert gateway.UserAPIKeyAuth.__init__ is init_before
        assert not getattr(UserAPIKeyAuth.__init__, "_aawm_muse_rewrite_observer", False)
        assert UserAPIKeyAuth.__init__.__module__ != gateway.__name__
        assert aawm_check_api_key_rewrote_credential(before) is True
        assert aawm_check_api_key_rewrote_credential(after) is True
        assert before.model_dump() == after.model_dump()
        assert aawm_check_api_key_rewrote_credential(synthetic) is False
        print(json.dumps({"ok": True}))
        """
    )
    import litellm

    checkout = os.path.dirname(os.path.dirname(litellm.__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = checkout
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    assert '"ok": true' in completed.stdout


def test_streamed_native_zero_stays_explicit_and_missing_stays_unmeasured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    raw = _completed_sse(_zero_usage())
    sent = _install_transport(monkeypatch, _sse_upstream(raw))
    queued = _capture_records(monkeypatch)

    response = _post("/responses", _native_body(), _native_headers())

    assert response.status_code == 200
    assert response.content == raw
    assert len(sent) == 1
    assert _SECRET in sent[0].content.decode("utf-8")
    records = _evidence_records(queued)
    assert len(records) == 1
    record = records[0]
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    _assert_identity_unavailable(evidence, _SECRET, _BEARER)
    assert evidence["cached_read"]["state"] == "explicit_zero"
    assert evidence["cached_read"]["count"] == 0
    assert evidence["cached_read"]["presence"] == "present"
    assert evidence["input"]["count"] == 21976
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["logical_call_id"] == record["litellm_call_id"]
    assert record["input_tokens"] == 21976
    assert record["output_tokens"] == 29
    assert record["total_tokens"] == 22005
    assert "pc16_provider_send" not in record["metadata"]
    assert "complete_input_dict" not in evidence

    queued.clear()
    missing = _completed_sse(
        {"input_tokens": 21976, "output_tokens": 29, "total_tokens": 22005}
    )
    _install_transport(monkeypatch, _sse_upstream(missing))
    missing_response = _post("/responses", _native_body(), _native_headers())

    assert missing_response.status_code == 200
    assert missing_response.content == missing
    missing_records = _evidence_records(queued)
    assert len(missing_records) == 1
    missing_evidence = missing_records[0]["metadata"]["pc16_cache_evidence_v1"]
    _assert_identity_unavailable(missing_evidence, _SECRET, _BEARER)
    assert missing_evidence["cached_read"]["state"] in {"missing", "unknown"}
    assert missing_evidence["cached_read"]["count"] is None
    assert missing_evidence["cached_read"]["state"] != "explicit_zero"
    assert missing_evidence["input"]["count"] == 21976


def test_nonstream_callback_digests_bytes_the_transport_received(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    auth = _verified_auth()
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

    response = asyncio.run(_run_gateway(user_api_key_dict=auth, stream=False))

    assert response.status_code == 200
    assert len(sent) == 1
    records = _evidence_records(queued)
    assert len(records) == 1
    assert records[0]["input_tokens"] == 40
    assert records[0]["output_tokens"] == 4
    assert records[0]["cache_read_input_tokens"] == 0
    assert not any(str(record.get("litellm_call_id", "")).startswith("muse_code:tool:") for record in queued)
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    _assert_evidence_digests_sent(
        evidence,
        sent[0],
        _SECRET,
        _HOST_BEARER,
        _RAW_KEY,
        str(auth.token),
        _USER_ID,
        _EMAIL,
        _TEAM,
    )


def test_managed_alias_dispatcher_passes_the_verified_auth_object() -> None:
    from fastapi.responses import Response

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER,
        CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER,
        CODEX_AUTO_AGENT_OPENCODE_PROVIDER,
        CODEX_AUTO_AGENT_OPENROUTER_PROVIDER,
        CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY,
        CODEX_AUTO_AGENT_XAI_PROVIDER,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.alias_candidate_dispatch import (
        _dispatch_auto_agent_alias_candidate_request,
    )

    seen: dict[str, Any] = {}

    async def _spy(**kwargs: Any) -> Response:
        seen["auth"] = kwargs.get("user_api_key_dict")
        return Response(content=b"{}", status_code=200)

    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "_dispatch_auto_agent_alias_candidate_request": _dispatch_auto_agent_alias_candidate_request,
        "_CODEX_AUTO_AGENT_OPENCODE_PROVIDER": CODEX_AUTO_AGENT_OPENCODE_PROVIDER,
        "_CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER": CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER,
        "_CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER": CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER,
        "_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        "_CODEX_AUTO_AGENT_OPENROUTER_PROVIDER": CODEX_AUTO_AGENT_OPENROUTER_PROVIDER,
        "_CODEX_AUTO_AGENT_XAI_PROVIDER": CODEX_AUTO_AGENT_XAI_PROVIDER,
        "CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY": (
            CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY
        ),
    }
    codex_candidate_calls.install(host)
    host["_perform_codex_auto_agent_muse_code_responses_request"] = _spy
    auth = _verified_auth()
    bound = host["_perform_codex_auto_agent_alias_candidate_request"]

    response = asyncio.run(
        bound(
            endpoint="/v1/responses",
            request=_starlette_request(),
            fastapi_response=Response(content=b""),
            user_api_key_dict=auth,
            candidate={
                "provider": "muse_code",
                "route_family": "muse_code",
                "model": "muse-spark-1.3-contributor",
            },
            candidate_body=_alias_body(stream=False),
            target_url="https://api.meta.ai/v1/responses",
            api_key=None,
            forward_headers=False,
        )
    )

    assert response.status_code == 200
    assert seen["auth"] is auth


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


def _qualified_records(queued: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record
        for record in _evidence_records(queued)
        if "bounded_attempt" in record["metadata"]["pc16_cache_evidence_v1"]
    ]


def _retry_then_success_handler(calls: dict[str, int]) -> Any:
    failed_usage = {
        "input_tokens": 17,
        "input_tokens_details": {"cached_tokens": 4},
        "output_tokens": 2,
        "total_tokens": 19,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "Service temporarily unavailable. Please retry."
                    },
                    "usage": failed_usage,
                },
                headers={"retry-after": "0", "content-type": "application/json"},
                request=request,
            )
        return _sse_upstream(_completed_sse(_zero_usage()))(request)

    return _handler


def _assert_retry_dispatch_pair(
    qualified: list[dict[str, Any]],
    sent: list[httpx.Request],
    hashed: str,
) -> None:
    by_outcome = {
        record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"]: record
        for record in qualified
    }
    assert set(by_outcome) == {"failed", "completed"}
    failed = by_outcome["failed"]
    completed = by_outcome["completed"]
    assert failed["litellm_call_id"] != completed["litellm_call_id"]
    failed_evidence = failed["metadata"]["pc16_cache_evidence_v1"]
    completed_evidence = completed["metadata"]["pc16_cache_evidence_v1"]
    assert failed_evidence["logical_call_id"] == completed_evidence["logical_call_id"]
    assert failed_evidence["attempt_id"] != completed_evidence["attempt_id"]
    assert failed_evidence["dispatch_kind"] == "primary"
    assert failed_evidence["attempt_ordinal"] == 1
    assert failed_evidence["terminal_outcome"] == "failed"
    assert completed_evidence["dispatch_kind"] == "retry"
    assert completed_evidence["attempt_ordinal"] == 2
    assert completed_evidence["terminal_outcome"] == "completed"
    assert failed_evidence["alias"] == "sota-meta"
    assert completed_evidence["alias"] == "sota-meta"
    assert failed["inbound_model_alias"] == "sota-meta"
    assert completed["inbound_model_alias"] == "sota-meta"
    assert failed_evidence["input"]["count"] == 17
    assert failed["input_tokens"] == 17
    assert failed["output_tokens"] == 2
    assert failed_evidence["cached_read"]["count"] == 4
    assert completed_evidence["input"]["count"] == 21976
    assert completed["input_tokens"] == 21976
    assert completed["output_tokens"] == 29
    assert completed_evidence["cached_read"]["state"] == "explicit_zero"
    assert completed_evidence["cached_read"]["count"] == 0
    secrets = (_SECRET, _HOST_BEARER, _RAW_KEY, hashed, _USER_ID, _EMAIL, _TEAM)
    _assert_evidence_digests_sent(failed_evidence, sent[0], *secrets)
    _assert_evidence_digests_sent(completed_evidence, sent[1], *secrets)
    assert "pc16_provider_send" not in failed["metadata"]
    assert "pc16_provider_send" not in completed["metadata"]


def test_transient_retry_records_two_dispatches_without_reusing_the_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient failure and the following success are two sends, not one."""

    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "12")
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    auth = _verified_auth()
    hashed = auth.token
    assert isinstance(hashed, str)
    calls = {"n": 0}
    sent = _install_transport(monkeypatch, _retry_then_success_handler(calls))
    queued = _capture_records(monkeypatch)
    stamped: list[Any] = []
    original = muse_code_gateway.note_pc16_provider_send

    def _spy(logging_obj: Any, prepared: Any) -> None:
        stamped.append(logging_obj)
        original(logging_obj, prepared)

    monkeypatch.setattr(muse_code_gateway, "note_pc16_provider_send", _spy)

    async def _run() -> Any:
        response = await muse_code_gateway.proxy_muse_code_responses_candidate(
            _starlette_request(),
            _alias_body(stream=True),
            user_api_key_dict=auth,
            inbound_model_alias="sota-meta",
        )
        iterator = getattr(response, "body_iterator", None)
        if iterator is not None:
            async for _chunk in iterator:
                pass
        return response

    response = asyncio.run(_run())

    assert getattr(response, "status_code", None) == 200
    assert calls["n"] == 2
    assert len(sent) == 2
    assert len(stamped) == 2
    assert stamped[0] is not stamped[1]
    qualified = _qualified_records(queued)
    assert len(qualified) == 2
    assert len(_evidence_records(queued)) == 2
    _assert_retry_dispatch_pair(qualified, sent, hashed)


def test_direct_adapted_sse_tool_row_is_not_a_second_provider_send(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    """The function-call telemetry row stays, and it does not count as another send."""

    _enable(monkeypatch)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )
    auth = _verified_auth()
    function_call = {
        "type": "function_call",
        "id": "fc_pwd",
        "call_id": "call_pwd",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"pwd\"}",
        "status": "completed",
    }
    sse = (
        b"event: response.output_item.done\n"
        + b"data: "
        + json.dumps(
            {"type": "response.output_item.done", "item": function_call},
            separators=(",", ":"),
        ).encode()
        + b"\n\n"
        + _completed_sse(_zero_usage()).replace(
            b'"id":"resp_muse_gateway_receipt"',
            b'"id":"resp_direct_tool"',
        )
    )
    sent = _install_transport(monkeypatch, _sse_upstream(sse))
    queued = _capture_records(monkeypatch)
    body = _alias_body(stream=True)

    async def _run() -> Any:
        response = await muse_code_gateway._proxy_muse_code_request(
            _starlette_request(),
            upstream_url=muse_code_gateway.MUSE_CODE_RESPONSES_UPSTREAM_URL,
            catalog=False,
            request_body=json.dumps(body).encode("utf-8"),
            user_api_key_dict=auth,
        )
        iterator = getattr(response, "body_iterator", None)
        assert iterator is not None
        async for _chunk in iterator:
            pass
        return response

    response = asyncio.run(_run())

    assert getattr(response, "status_code", None) == 200
    assert len(sent) == 1
    records = _evidence_records(queued)
    assert len(records) == 1
    assert not any(
        str(record.get("litellm_call_id", "")).startswith("muse_code:tool:")
        for record in queued
    )
    record = records[0]
    assert str(record["litellm_call_id"]).startswith("muse_code:response:")
    assert record["input_tokens"] == 21976
    assert record["tool_names"] == ["exec_command"]
    assert record["tool_call_count"] == 1
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["mirrored_observation"] is False
    _assert_evidence_digests_sent(
        evidence,
        sent[0],
        _SECRET,
        _HOST_BEARER,
        _RAW_KEY,
        str(auth.token),
    )
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 1
    assert report["summary"]["unknown"] == 0
    assert report["summary"]["measured"] == 1
    assert _attempts_by_class(report) == {"sent": 1}


_TERMINAL_USAGE = {
    "input_tokens": 43,
    "input_tokens_details": {"cached_tokens": 3},
    "output_tokens": 5,
    "total_tokens": 48,
}
_ABANDONED_USAGE = {
    "input_tokens": 17,
    "input_tokens_details": {"cached_tokens": 4},
    "output_tokens": 2,
    "total_tokens": 19,
}
_REPORT_HARNESS: Any = None


def _report_harness() -> Any:
    global _REPORT_HARNESS
    if _REPORT_HARNESS is None:
        path = Path(__file__).with_name("test_prompt_cache_report.py")
        spec = importlib.util.spec_from_file_location(
            "pc16_prompt_cache_report_harness",
            path,
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("prompt-cache report harness could not be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _REPORT_HARNESS = module
    return _REPORT_HARNESS


@pytest.fixture(scope="module")
def report_database() -> Any:
    """The report harness database. This module does not create or drop one."""

    yield from _report_harness().fixture_database.__wrapped__()


def _as_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def _published_report(database: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    harness = _report_harness()
    harness._psql(database, "TRUNCATE public.session_history")
    rows: list[dict[str, Any]] = []
    for record in records:
        row = {column: record.get(column) for column in harness._COLUMNS}
        metadata = row.get("metadata")
        if metadata is not None:
            row["metadata"] = json.loads(json.dumps(metadata, default=str))
        rows.append(row)
    harness._insert(database, rows)
    starts = [_as_utc(record["start_time"]) for record in records]
    environment = records[0]["litellm_environment"]
    assert environment == "pc16-test"
    return harness._report(
        database,
        since=(_as_utc(min(starts)) - timedelta(seconds=1)).isoformat(),
        until=(_as_utc(max(starts)) + timedelta(seconds=1)).isoformat(),
        environment=environment,
        details=True,
        limit=50,
    )


def _attempts_by_class(report: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for group in report["groups"]:
        kind = str(group["attempt_class"])
        counts[kind] = counts.get(kind, 0) + int(group["attempts"])
    return counts


def _report_group(report: dict[str, Any], **expected: Any) -> dict[str, Any]:
    matches = [
        group
        for group in report["groups"]
        if all(group.get(key) == value for key, value in expected.items())
    ]
    assert len(matches) == 1, report["groups"]
    return matches[0]


def _native_request(*, authorization: bool = True) -> Request:
    headers = [
        (b"content-type", b"application/json"),
        (b"accept", b"text/event-stream"),
        (b"user-agent", b"muse-build/1.4.25"),
        (b"x-client-id", b"tbh:exec"),
        (b"x-tbh-session-id", _SESSION.encode()),
    ]
    if authorization:
        headers.insert(2, (b"authorization", f"Bearer {_BEARER}".encode()))
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/responses",
            "raw_path": b"/responses",
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )


def _adapted_headers() -> dict[str, str]:
    return {
        "content-type": "application/json",
        "accept": "text/event-stream",
        "user-agent": "codex-cli/0.144.6",
    }


def _patch_host_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: _HOST_BEARER,
    )


async def _drive_proxy(
    request: Request,
    body: bytes,
    *,
    user_api_key_dict: Any = None,
    inbound_model_alias: str | None = None,
) -> tuple[Any, bytes]:
    response = await muse_code_gateway._proxy_muse_code_request(
        request,
        upstream_url=muse_code_gateway.MUSE_CODE_RESPONSES_UPSTREAM_URL,
        catalog=False,
        request_body=body,
        user_api_key_dict=user_api_key_dict,
        inbound_model_alias=inbound_model_alias,
    )
    iterator = getattr(response, "body_iterator", None)
    if iterator is None:
        return response, bytes(response.body)
    chunks: list[bytes] = []
    async for chunk in iterator:
        if isinstance(chunk, bytes):
            chunks.append(chunk)
        elif isinstance(chunk, str):
            chunks.append(chunk.encode())
        else:
            chunks.append(bytes(chunk))
    return response, b"".join(chunks)


def _json_error(status: int, usage: dict[str, Any] | None) -> Any:
    payload: dict[str, Any] = {"error": {"message": "muse upstream status"}}
    if usage is not None:
        payload["usage"] = usage

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json=payload,
            headers={"content-type": "application/json"},
            request=request,
        )

    return _handler


def _then_sse(first: Any, raw: bytes) -> Any:
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return first(request)
        return _sse_upstream(raw)(request)

    return calls, _handler


def _assert_missing_usage(record: dict[str, Any]) -> None:
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    for key in ("input", "cached_read", "cache_write"):
        part = evidence[key]
        assert part["state"] == "missing"
        assert part["presence"] == "missing"
        assert part["count"] is None
    assert record["response_cost_usd"] is None


def _assert_usage(
    record: dict[str, Any],
    *,
    input_tokens: int,
    cached: int,
    output_tokens: int,
) -> None:
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["input"]["count"] == input_tokens
    assert evidence["cached_read"]["count"] == cached
    assert record["input_tokens"] == input_tokens
    assert record["cache_read_input_tokens"] == cached
    assert record["output_tokens"] == output_tokens


def test_native_retry_is_one_logical_call(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    """A native 503 and the following success share one call at ordinals 1 and 2."""

    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "12")
    raw = _completed_sse(_zero_usage())
    calls, handler = _then_sse(_json_error(503, _ABANDONED_USAGE), raw)
    sent = _install_transport(monkeypatch, handler)
    queued = _capture_records(monkeypatch)

    response, body = asyncio.run(_drive_proxy(_native_request(), _native_body()))

    assert response.status_code == 200
    assert body == raw
    assert calls["n"] == 2
    assert len(sent) == 2
    records = _evidence_records(queued)
    assert len(records) == 2
    by_outcome = {
        record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"]: record
        for record in records
    }
    failed = by_outcome["failed"]
    completed = by_outcome["completed"]
    failed_evidence = failed["metadata"]["pc16_cache_evidence_v1"]
    completed_evidence = completed["metadata"]["pc16_cache_evidence_v1"]
    assert failed["litellm_call_id"] != completed["litellm_call_id"]
    assert failed_evidence["logical_call_id"] == completed_evidence["logical_call_id"]
    assert failed_evidence["attempt_id"] != completed_evidence["attempt_id"]
    assert failed_evidence["dispatch_kind"] == "primary"
    assert failed_evidence["attempt_ordinal"] == 1
    assert completed_evidence["dispatch_kind"] == "retry"
    assert completed_evidence["attempt_ordinal"] == 2
    assert failed["start_time"] <= completed["start_time"]
    assert failed["end_time"] <= completed["end_time"]
    _assert_usage(failed, input_tokens=17, cached=4, output_tokens=2)
    _assert_usage(completed, input_tokens=21976, cached=0, output_tokens=29)
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 2
    assert _attempts_by_class(report) == {"failed": 1, "retry": 1}
    assert _report_group(report, attempt_class="retry")["baseline"] is False
    assert "sent" not in _attempts_by_class(report)


def test_adapted_retry_with_tools_counts_two_sends(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    """A tool observation on the success row is not a third provider send."""

    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "12")
    _patch_host_bearer(monkeypatch)
    function_call = {
        "type": "function_call",
        "id": "fc_pwd",
        "call_id": "call_pwd",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"pwd\"}",
        "status": "completed",
    }
    raw = (
        b"event: response.output_item.done\n"
        + b"data: "
        + json.dumps(
            {"type": "response.output_item.done", "item": function_call},
            separators=(",", ":"),
        ).encode()
        + b"\n\n"
        + _completed_sse(_zero_usage())
    )
    calls, handler = _then_sse(_json_error(503, _ABANDONED_USAGE), raw)
    sent = _install_transport(monkeypatch, handler)
    queued = _capture_records(monkeypatch)

    response, _body = asyncio.run(
        _drive_proxy(
            _starlette_request(),
            json.dumps(_alias_body(stream=True)).encode(),
            user_api_key_dict=_verified_auth(),
            inbound_model_alias="sota-meta",
        )
    )

    assert response.status_code == 200
    assert calls["n"] == 2
    assert len(sent) == 2
    records = _evidence_records(queued)
    assert len(records) == 2
    assert not any(str(record.get("litellm_call_id", "")).startswith("muse_code:tool:") for record in queued)
    by_outcome = {
        record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"]: record
        for record in records
    }
    failed_evidence = by_outcome["failed"]["metadata"]["pc16_cache_evidence_v1"]
    completed_evidence = by_outcome["completed"]["metadata"]["pc16_cache_evidence_v1"]
    assert by_outcome["failed"]["litellm_call_id"] != by_outcome["completed"]["litellm_call_id"]
    assert failed_evidence["logical_call_id"] == completed_evidence["logical_call_id"]
    assert failed_evidence["attempt_id"] != completed_evidence["attempt_id"]
    assert failed_evidence["dispatch_kind"] == "primary"
    assert failed_evidence["attempt_ordinal"] == 1
    assert completed_evidence["dispatch_kind"] == "retry"
    assert completed_evidence["attempt_ordinal"] == 2
    assert by_outcome["completed"]["tool_names"] == ["exec_command"]
    assert by_outcome["completed"]["tool_call_count"] == 1
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 2
    assert _attempts_by_class(report) == {"failed": 1, "retry": 1}
    assert _report_group(report, attempt_class="retry")["baseline"] is False


def _assert_terminal_400(record: dict[str, Any]) -> None:
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "failed"
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert str(record["litellm_call_id"]).startswith("muse_code:failed-terminal:400:")
    _assert_usage(record, input_tokens=43, cached=3, output_tokens=5)


@pytest.mark.parametrize("native", [True, False])
def test_terminal_http_400_is_one_failed_send(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    native: bool,
) -> None:
    _enable(monkeypatch)
    if not native:
        _patch_host_bearer(monkeypatch)
    sent = _install_transport(monkeypatch, _json_error(400, _TERMINAL_USAGE))
    queued = _capture_records(monkeypatch)
    request = _native_request() if native else _starlette_request()
    body = _native_body() if native else json.dumps(_alias_body(stream=False)).encode()

    response, payload = asyncio.run(
        _drive_proxy(
            request,
            body,
            user_api_key_dict=None if native else _verified_auth(),
        )
    )

    assert response.status_code == 400
    assert b'"input_tokens":43' in payload or b'"input_tokens": 43' in payload
    assert len(sent) == 1
    records = _evidence_records(queued)
    assert len(records) == 1
    _assert_terminal_400(records[0])
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 1
    assert _attempts_by_class(report) == {"failed": 1}
    assert _report_group(report, attempt_class="failed")["baseline"] is False


@pytest.mark.parametrize("native", [True, False])
def test_transient_503_then_terminal_400_keeps_both_sends(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    native: bool,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "12")
    if not native:
        _patch_host_bearer(monkeypatch)
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return _json_error(503, _ABANDONED_USAGE)(request)
        return _json_error(400, _TERMINAL_USAGE)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)
    request = _native_request() if native else _starlette_request()
    body = _native_body() if native else json.dumps(_alias_body(stream=False)).encode()

    response, _payload = asyncio.run(
        _drive_proxy(
            request,
            body,
            user_api_key_dict=None if native else _verified_auth(),
        )
    )

    assert response.status_code == 400
    assert calls["n"] == 2
    assert len(sent) == 2
    records = _evidence_records(queued)
    assert len(records) == 2
    by_input = {record["metadata"]["pc16_cache_evidence_v1"]["input"]["count"]: record for record in records}
    assert set(by_input) == {17, 43}
    first = by_input[17]["metadata"]["pc16_cache_evidence_v1"]
    later = by_input[43]["metadata"]["pc16_cache_evidence_v1"]
    assert first["terminal_outcome"] == "failed"
    assert first["dispatch_kind"] == "primary"
    assert first["attempt_ordinal"] == 1
    assert later["terminal_outcome"] == "failed"
    assert later["dispatch_kind"] == "retry"
    assert later["attempt_ordinal"] == 2
    assert first["logical_call_id"] == later["logical_call_id"]
    assert first["attempt_id"] != later["attempt_id"]
    assert by_input[17]["litellm_call_id"] != by_input[43]["litellm_call_id"]
    _assert_usage(by_input[43], input_tokens=43, cached=3, output_tokens=5)
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 2
    assert _attempts_by_class(report) == {"failed": 1, "retry": 1}
    assert _report_group(report, attempt_class="retry")["baseline"] is False


def test_preflight_rejection_queues_no_send(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    _patch_host_bearer(monkeypatch)
    sent = _install_transport(monkeypatch, _sse_upstream(_completed_sse(_zero_usage())))
    queued = _capture_records(monkeypatch)

    with pytest.raises(HTTPException) as missing:
        asyncio.run(_drive_proxy(_native_request(authorization=False), _native_body()))
    assert missing.value.status_code == 401

    malformed = _alias_body(stream=True)
    malformed["input"] = [
        {
            "type": "reasoning",
            "encrypted_content": "aawm_erp:not-a-wrapper",
        }
    ]
    with pytest.raises(HTTPException) as rejected:
        asyncio.run(
            muse_code_gateway.proxy_muse_code_responses_candidate(
                _starlette_request(),
                malformed,
                user_api_key_dict=_verified_auth(),
            )
        )
    assert rejected.value.status_code == 400
    assert sent == []
    assert queued == []


def test_abandoned_transient_body_stops_at_the_usage_cap(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "12")
    _patch_host_bearer(monkeypatch)
    pulls = {"n": 0}
    cap = muse_code_gateway._MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES

    class _PullStream(httpx.AsyncByteStream):
        def __init__(self, chunks: tuple[bytes, ...]) -> None:
            self._chunks = chunks

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for chunk in self._chunks:
                pulls["n"] += 1
                yield chunk

        async def aclose(self) -> None:
            return None

    calls = {"n": 0}
    raw = _completed_sse(_zero_usage())

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                503,
                stream=_PullStream((b"x" * (cap + 1), b"should-not-be-read")),
                headers={"content-type": "application/json"},
                request=request,
            )
        return _sse_upstream(raw)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)

    response, body = asyncio.run(
        _drive_proxy(
            _starlette_request(),
            json.dumps(_alias_body(stream=True)).encode(),
            user_api_key_dict=_verified_auth(),
        )
    )

    assert response.status_code == 200
    assert body == raw
    assert calls["n"] == 2
    assert len(sent) == 2
    assert pulls["n"] == 1
    records = _evidence_records(queued)
    assert len(records) == 2
    failed = next(
        record
        for record in records
        if record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "failed"
    )
    _assert_missing_usage(failed)
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 2


def test_native_connect_error_then_success_is_one_send(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "1")
    raw = _completed_sse(_zero_usage())
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("connection refused")
        return _sse_upstream(raw)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)

    response = _post("/responses", _native_body(), _native_headers())

    assert response.status_code == 200
    assert response.content == raw
    assert calls["n"] == 2
    assert len(sent) == 2
    records = _evidence_records(queued)
    assert len(records) == 1
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["logical_call_id"] == records[0]["litellm_call_id"]
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 1
    assert _attempts_by_class(report) == {"sent": 1}


def test_adapted_connect_timeout_then_success_is_one_send(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "1")
    _patch_host_bearer(monkeypatch)
    raw = _completed_sse(_zero_usage())
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectTimeout("connect timed out")
        return _sse_upstream(raw)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)

    response = _post(
        "/responses",
        json.dumps(_alias_body(stream=True)).encode(),
        _adapted_headers(),
    )

    assert response.status_code == 200
    assert response.content == raw
    assert calls["n"] == 2
    assert len(sent) == 2
    records = _evidence_records(queued)
    assert len(records) == 1
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["terminal_outcome"] == "completed"
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 1
    assert _attempts_by_class(report) == {"sent": 1}


@pytest.mark.parametrize("native", [True, False])
def test_terminal_read_timeout_is_one_failed_send_without_usage(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    native: bool,
) -> None:
    _enable(monkeypatch)
    if not native:
        _patch_host_bearer(monkeypatch)

    def _handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out")

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)
    headers = _native_headers() if native else _adapted_headers()
    body = _native_body() if native else json.dumps(_alias_body(stream=True)).encode()

    response = _post("/responses", body, headers)

    assert response.status_code == 502
    assert response.json()["detail"] == "Muse Code gateway upstream request failed."
    assert len(sent) == 1
    records = _evidence_records(queued)
    assert len(records) == 1
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "failed"
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert str(records[0]["litellm_call_id"]).startswith("muse_code:failed-terminal:502:")
    _assert_missing_usage(records[0])
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 1
    assert _attempts_by_class(report) == {"failed": 1}
    assert _report_group(report, attempt_class="failed")["baseline"] is False


_SECOND_ABANDONED_USAGE = {
    "input_tokens": 34,
    "input_tokens_details": {"cached_tokens": 6},
    "output_tokens": 3,
    "total_tokens": 37,
}


def _assert_one_logical_call(records: list[dict[str, Any]], ordinals: list[int]) -> None:
    evidences = [record["metadata"]["pc16_cache_evidence_v1"] for record in records]
    logical_ids = {evidence["logical_call_id"] for evidence in evidences}
    attempt_ids = [evidence["attempt_id"] for evidence in evidences]
    call_ids = [record["litellm_call_id"] for record in records]
    assert len(logical_ids) == 1
    assert len(set(attempt_ids)) == len(records)
    assert len(set(call_ids)) == len(records)
    by_ordinal = {evidence["attempt_ordinal"]: evidence for evidence in evidences}
    assert sorted(by_ordinal) == ordinals
    for ordinal in ordinals[1:]:
        assert by_ordinal[ordinal]["dispatch_kind"] == "retry"
    assert by_ordinal[1]["dispatch_kind"] == "primary"


@pytest.mark.parametrize("native", [True, False])
def test_three_sends_stay_one_logical_call(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    native: bool,
) -> None:
    """503, 503, then 200 are ordinals 1, 2, and 3 of one call."""

    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "12")
    if not native:
        _patch_host_bearer(monkeypatch)
    raw = _completed_sse(_zero_usage())
    calls = {"n": 0}
    usages = [_ABANDONED_USAGE, _SECOND_ABANDONED_USAGE]

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= len(usages):
            return _json_error(503, usages[calls["n"] - 1])(request)
        return _sse_upstream(raw)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)
    request = _native_request() if native else _starlette_request()
    body = _native_body() if native else json.dumps(_alias_body(stream=True)).encode()

    response, payload = asyncio.run(
        _drive_proxy(
            request,
            body,
            user_api_key_dict=None if native else _verified_auth(),
            inbound_model_alias=None if native else "sota-meta",
        )
    )

    assert response.status_code == 200
    assert payload == raw
    assert calls["n"] == 3
    assert len(sent) == 3
    records = _evidence_records(queued)
    assert len(records) == 3
    _assert_one_logical_call(records, [1, 2, 3])
    by_input = {
        record["metadata"]["pc16_cache_evidence_v1"]["input"]["count"]: record
        for record in records
    }
    assert set(by_input) == {17, 34, 21976}
    failed_17 = by_input[17]["metadata"]["pc16_cache_evidence_v1"]
    failed_34 = by_input[34]["metadata"]["pc16_cache_evidence_v1"]
    completed = by_input[21976]["metadata"]["pc16_cache_evidence_v1"]
    assert failed_17["terminal_outcome"] == "failed"
    assert failed_34["terminal_outcome"] == "failed"
    assert completed["terminal_outcome"] == "completed"
    assert completed["dispatch_kind"] == "retry"
    assert by_input[17]["start_time"] <= by_input[34]["start_time"]
    assert by_input[34]["start_time"] <= by_input[21976]["start_time"]
    _assert_usage(by_input[17], input_tokens=17, cached=4, output_tokens=2)
    _assert_usage(by_input[34], input_tokens=34, cached=6, output_tokens=3)
    _assert_usage(by_input[21976], input_tokens=21976, cached=0, output_tokens=29)
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 3
    assert _attempts_by_class(report) == {"failed": 1, "retry": 2}
    assert _report_group(report, attempt_class="retry")["baseline"] is False


def test_native_read_error_then_success_is_two_sends(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    """A response read error is a sent failure. The success is its retry."""

    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "1")
    raw = _completed_sse(_zero_usage())
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadError("response read failed")
        return _sse_upstream(raw)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)

    response, body = asyncio.run(_drive_proxy(_native_request(), _native_body()))

    assert response.status_code == 200
    assert body == raw
    assert calls["n"] == 2
    assert len(sent) == 2
    records = _evidence_records(queued)
    assert len(records) == 2
    _assert_one_logical_call(records, [1, 2])
    by_outcome = {
        record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"]: record
        for record in records
    }
    _assert_missing_usage(by_outcome["failed"])
    _assert_usage(by_outcome["completed"], input_tokens=21976, cached=0, output_tokens=29)
    completed = by_outcome["completed"]["metadata"]["pc16_cache_evidence_v1"]
    assert completed["dispatch_kind"] == "retry"
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 2
    assert _attempts_by_class(report) == {"failed": 1, "retry": 1}


def test_native_write_timeout_then_success_is_one_send(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    """A write timeout is not a response read. It stays an unsent transport error."""

    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "1")
    raw = _completed_sse(_zero_usage())
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.WriteTimeout("write timed out")
        return _sse_upstream(raw)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)

    response, body = asyncio.run(_drive_proxy(_native_request(), _native_body()))

    assert response.status_code == 200
    assert body == raw
    assert calls["n"] == 2
    assert len(sent) == 2
    records = _evidence_records(queued)
    assert len(records) == 1
    evidence = records[0]["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["logical_call_id"] == records[0]["litellm_call_id"]
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 1
    assert _attempts_by_class(report) == {"sent": 1}


def test_slow_error_stream_does_not_hold_the_retry(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
) -> None:
    """A 503 whose first byte is late must not spend the retry budget waiting."""

    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "0.10")
    raw = _completed_sse(_zero_usage())
    calls = {"n": 0}
    started: list[float] = []
    yielded = {"n": 0}
    late = json.dumps({"usage": _ABANDONED_USAGE}).encode()

    class _LateErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            await _REAL_ASYNCIO_SLEEP(0.55)
            yielded["n"] += 1
            yield late

        async def aclose(self) -> None:
            return None

    def _handler(request: httpx.Request) -> httpx.Response:
        started.append(time.perf_counter())
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                503,
                stream=_LateErrorStream(),
                headers={"content-type": "application/json"},
                request=request,
            )
        return _sse_upstream(raw)(request)

    sent = _install_transport(monkeypatch, _handler)
    queued = _capture_records(monkeypatch)

    response, body = asyncio.run(_drive_proxy(_native_request(), _native_body()))

    assert response.status_code == 200
    assert body == raw
    assert calls["n"] == 2
    assert len(sent) == 2
    assert yielded["n"] == 0
    assert len(started) == 2
    assert started[1] - started[0] < 0.05
    records = _evidence_records(queued)
    assert len(records) == 2
    _assert_one_logical_call(records, [1, 2])
    failed = next(
        record
        for record in records
        if record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "failed"
    )
    _assert_missing_usage(failed)
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == 2
    assert _attempts_by_class(report) == {"failed": 1, "retry": 1}


_SYNTHETIC_CACHE_KEY = "synthetic-prompt-cache-key-r46"


def _validation_headers(*, native: bool, accept: str) -> dict[str, str]:
    headers = {
        "content-type": "application/json",
        "accept": accept,
        "x-aawm-cache-validation": "1",
    }
    if native:
        headers.update(
            {
                "authorization": f"Bearer {_BEARER}",
                "user-agent": "muse-build/1.4.25",
                "x-client-id": "tbh:exec",
                "x-tbh-session-id": _SESSION,
            }
        )
    else:
        headers["user-agent"] = "codex-cli/0.144.6"
    return headers


def _function_call_output() -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": "fc_pwd",
        "call_id": "call_pwd",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"pwd\"}",
        "status": "completed",
    }


def _json_completed(usage: dict[str, Any] | None, *, tools: bool, response_id: str) -> bytes:
    body: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
        "output": [],
    }
    if usage is not None:
        body["usage"] = usage
    if tools:
        body["output"] = [_function_call_output()]
    return json.dumps(body).encode("utf-8")


def _json_upstream(raw: bytes) -> Any:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=raw,
            headers={"content-type": "application/json"},
            request=request,
        )

    return _handler


def _plain_body(*, stream: bool, cache_key: str, tools: bool) -> bytes:
    body: dict[str, Any] = {
        "model": "muse-spark-1.3-contributor",
        "input": [{"role": "user", "content": f"Reply pong. {_SECRET}"}],
        "stream": stream,
        "store": False,
        "prompt_cache_key": cache_key,
    }
    if tools:
        body["tools"] = [{"type": "function", "name": "exec_command", "description": "run"}]
    return json.dumps(body).encode("utf-8")


def _assert_validation(record: dict[str, Any]) -> None:
    classification = record["metadata"]["pc16_cache_evidence_v1"]["classification"]
    assert classification["validation_marker"] == "present"
    assert classification["workload"] == "validation"


def _assert_identifiers_omit(records: list[dict[str, Any]], secret: str) -> None:
    for record in records:
        evidence = record["metadata"]["pc16_cache_evidence_v1"]
        classification = evidence["classification"]
        pieces = [
            evidence.get("logical_call_id"),
            evidence.get("attempt_id"),
            record.get("litellm_call_id"),
            classification.get("logical_request_id"),
            classification.get("attempt_id"),
            *list((evidence.get("attempts") or {}).keys()),
        ]
        for piece in pieces:
            assert secret not in str(piece)


def _post_muse(
    monkeypatch: pytest.MonkeyPatch,
    *,
    native: bool,
    body: bytes,
    accept: str,
    handler: Any,
) -> tuple[httpx.Response, list[httpx.Request], list[dict[str, Any]]]:
    _enable(monkeypatch)
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "12")
    if not native:
        _patch_host_bearer(monkeypatch)
    sent = _install_transport(monkeypatch, handler)
    queued = _capture_records(monkeypatch)
    response = _post("/v1/responses", body, _validation_headers(native=native, accept=accept))
    return response, sent, _evidence_records(queued)


@pytest.mark.parametrize("pattern", ["503-sse", "503-503-sse", "503-400"])
def test_adapted_cache_key_stays_out_of_call_identifiers(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    pattern: str,
) -> None:
    """A synthetic prompt_cache_key is not a session and is not an attempt id."""

    failures = 2 if pattern == "503-503-sse" else 1
    success = _completed_sse(_zero_usage()) if pattern != "503-400" else b""
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= failures:
            return _json_error(503, _ABANDONED_USAGE)(request)
        if pattern == "503-400":
            return _json_error(400, _TERMINAL_USAGE)(request)
        return _sse_upstream(success)(request)

    response, sent, records = _post_muse(
        monkeypatch,
        native=False,
        body=_plain_body(stream=pattern != "503-400", cache_key=_SYNTHETIC_CACHE_KEY, tools=False),
        accept="text/event-stream" if pattern != "503-400" else "application/json",
        handler=_handler,
    )

    assert calls["n"] == failures + 1
    assert len(sent) == failures + 1
    assert len(records) == failures + 1
    _assert_identifiers_omit(records, _SYNTHETIC_CACHE_KEY)
    _assert_one_logical_call(records, list(range(1, failures + 2)))
    if pattern == "503-400":
        assert response.status_code == 400
        assert records[-1]["metadata"]["pc16_cache_evidence_v1"]["dispatch_kind"] == "retry"
        assert str(records[-1]["litellm_call_id"]).startswith("muse_code:failed-terminal:400:")
    else:
        assert response.status_code == 200
        assert response.content == success
        assert str(records[-1]["litellm_call_id"]).startswith("muse_code:response:")
        assert records[-1]["metadata"]["pc16_cache_evidence_v1"]["dispatch_kind"] == "retry"
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == failures + 1


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("prior_failure", [False, True])
def test_json_completed_response_keeps_validation_and_usage(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    native: bool,
    prior_failure: bool,
) -> None:
    """A non-stream completed JSON body is a send, with the validation marker."""

    raw = _json_completed(_zero_usage(), tools=False, response_id="resp_json_usage")
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if prior_failure and calls["n"] == 1:
            return _json_error(503, _ABANDONED_USAGE)(request)
        return _json_upstream(raw)(request)

    response, sent, records = _post_muse(
        monkeypatch,
        native=native,
        body=_plain_body(stream=False, cache_key=_SESSION, tools=False),
        accept="application/json",
        handler=_handler,
    )

    assert response.status_code == 200
    assert response.content == raw
    assert all(json.loads(request.content)["stream"] is False for request in sent)
    assert len(records) == (2 if prior_failure else 1)
    completed = records[-1]
    _assert_usage(completed, input_tokens=21976, cached=0, output_tokens=29)
    _assert_validation(completed)
    evidence = completed["metadata"]["pc16_cache_evidence_v1"]
    assert str(completed["litellm_call_id"]).startswith("muse_code:response:resp_json_usage")
    if prior_failure:
        _assert_one_logical_call(records, [1, 2])
        assert evidence["dispatch_kind"] == "retry"
        assert evidence["attempt_ordinal"] == 2
    else:
        assert evidence["dispatch_kind"] == "primary"
        assert evidence["logical_call_id"] == completed["litellm_call_id"]
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == len(records)


@pytest.mark.parametrize("prior_failure", [False, True])
def test_adapted_json_tool_success_keeps_usage_ordinal_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    prior_failure: bool,
) -> None:
    """A function_call JSON success is the same call, not an unmarked extra send."""

    raw = _json_completed(_zero_usage(), tools=True, response_id="resp_json_tool")
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if prior_failure and calls["n"] == 1:
            return _json_error(503, _ABANDONED_USAGE)(request)
        return _json_upstream(raw)(request)

    response, _sent, records = _post_muse(
        monkeypatch,
        native=False,
        body=_plain_body(stream=False, cache_key=_SESSION, tools=True),
        accept="application/json",
        handler=_handler,
    )

    assert response.status_code == 200
    assert response.content == raw
    assert len(records) == (2 if prior_failure else 1)
    assert not any(str(record.get("litellm_call_id", "")).startswith("muse_code:tool:") for record in records)
    completed = records[-1]
    _assert_usage(completed, input_tokens=21976, cached=0, output_tokens=29)
    _assert_validation(completed)
    assert completed["tool_names"] == ["exec_command"]
    assert completed["tool_call_count"] == 1
    evidence = completed["metadata"]["pc16_cache_evidence_v1"]
    if prior_failure:
        _assert_one_logical_call(records, [1, 2])
        assert evidence["dispatch_kind"] == "retry"
        assert evidence["attempt_ordinal"] == 2
    else:
        assert evidence["dispatch_kind"] == "primary"
        assert evidence["attempt_ordinal"] == 1
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == len(records)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("as_json", [False, True])
def test_success_clock_is_the_dispatch_not_the_header_delay(
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
    as_json: bool,
) -> None:
    """Headers that arrive 60ms later do not move the successful send clock."""

    raw = (
        _json_completed(_zero_usage(), tools=False, response_id="resp_clock")
        if as_json
        else _completed_sse(_zero_usage())
    )
    dispatched: list[datetime] = []
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        dispatched.append(datetime.now(UTC))
        calls["n"] += 1
        time.sleep(0.06)
        if calls["n"] == 1:
            return _json_error(503, _ABANDONED_USAGE)(request)
        if as_json:
            return _json_upstream(raw)(request)
        return _sse_upstream(raw)(request)

    response, _sent, records = _post_muse(
        monkeypatch,
        native=native,
        body=_plain_body(stream=not as_json, cache_key=_SESSION, tools=False),
        accept="application/json" if as_json else "text/event-stream",
        handler=_handler,
    )

    assert response.status_code == 200
    assert response.content == raw
    assert len(records) == 2
    assert len(dispatched) == 2
    ordered = sorted(
        records,
        key=lambda record: int(record["metadata"]["pc16_cache_evidence_v1"]["attempt_ordinal"]),
    )
    for record, moment in zip(ordered, dispatched, strict=True):
        assert abs((record["start_time"] - moment).total_seconds()) < 0.01


_MISSING_USAGE_CASES = [
    (native, as_json, prior_failure, tools)
    for native in (True, False)
    for as_json in (True, False)
    for prior_failure in (False, True)
    for tools in ((False,) if native else (False, True))
]


@pytest.mark.parametrize(("native", "as_json", "prior_failure", "tools"), _MISSING_USAGE_CASES)
def test_completed_terminal_without_usage_keeps_the_send(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    native: bool,
    as_json: bool,
    prior_failure: bool,
    tools: bool,
) -> None:
    """A completed id, model, and status are a send when usage was omitted."""

    response_id = "resp_missing_usage"
    output = [_function_call_output()] if tools else None
    raw = (
        _json_completed(None, tools=tools, response_id=response_id)
        if as_json
        else _completed_sse(None, response_id=response_id, output=output)
    )
    cache_key = _SESSION if native else _SYNTHETIC_CACHE_KEY
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if prior_failure and calls["n"] == 1:
            return _json_error(503, _ABANDONED_USAGE)(request)
        if as_json:
            return _json_upstream(raw)(request)
        return _sse_upstream(raw)(request)

    response, sent, records = _post_muse(
        monkeypatch,
        native=native,
        body=_plain_body(stream=not as_json, cache_key=cache_key, tools=tools),
        accept="application/json" if as_json else "text/event-stream",
        handler=_handler,
    )

    assert response.status_code == 200
    assert response.content == raw
    if as_json:
        assert all(json.loads(request.content)["stream"] is False for request in sent)
    assert len(records) == (2 if prior_failure else 1)
    assert not any(str(record.get("litellm_call_id", "")).startswith("muse_code:tool:") for record in records)
    _assert_identifiers_omit(records, cache_key)
    completed = records[-1]
    _assert_missing_usage(completed)
    _assert_validation(completed)
    assert str(completed["litellm_call_id"]).startswith(f"muse_code:response:{response_id}")
    evidence = completed["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "completed"
    if tools:
        assert completed["tool_names"] == ["exec_command"]
        assert completed["tool_call_count"] == 1
        assert len(completed["tool_activity"]) == 1
    else:
        assert completed["tool_call_count"] == 0
    if prior_failure:
        _assert_one_logical_call(records, [1, 2])
        assert evidence["dispatch_kind"] == "retry"
        assert evidence["attempt_ordinal"] == 2
        _assert_usage(records[0], input_tokens=17, cached=4, output_tokens=2)
    else:
        assert evidence["dispatch_kind"] == "primary"
        assert evidence["attempt_ordinal"] == 1
        assert evidence["logical_call_id"] == completed["litellm_call_id"]
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == len(records)


def _assert_invalid_input(record: dict[str, Any]) -> None:
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    part = evidence["input"]
    assert part["state"] == "invalid"
    assert part["presence"] == "invalid"
    assert part["count"] is None
    assert record["input_tokens"] == 0
    cached = evidence["cached_read"]
    assert cached["state"] != "explicit_zero"
    assert cached["count"] is None
    assert evidence["cache_write"]["count"] is None
    assert record["response_cost_usd"] is None
    assert record["provider_cache_miss"] is False
    assert record["output_tokens"] == 29


def _unusable_usage(shape: str) -> dict[str, Any]:
    if shape == "empty":
        return {}
    if shape == "negative_cache":
        usage = _zero_usage()
        usage["input_tokens_details"] = {"cached_tokens": -8}
        return usage
    if shape == "negative_output":
        return {**_zero_usage(), "output_tokens": -3}
    return {**_zero_usage(), "input_tokens": -7}


def _assert_unusable_shape(record: dict[str, Any], shape: str) -> None:
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    if shape == "empty":
        _assert_missing_usage(record)
        return
    if shape == "negative_cache":
        cached = evidence["cached_read"]
        assert cached["state"] == "invalid"
        assert cached["presence"] == "invalid"
        assert cached["count"] is None
        assert record["cache_read_input_tokens"] == 0
        assert record["input_tokens"] == 21976
        assert record["output_tokens"] == 29
        assert evidence["input"]["count"] == 21976
        assert record["response_cost_usd"] == pytest.approx(21976 * 1e-7 + 29 * 2e-7)
        assert record["provider_cache_miss"] is False
        return
    if shape == "negative_output":
        assert record["output_tokens"] == 0
        assert record["input_tokens"] == 21976
        assert evidence["input"]["count"] == 21976
        assert evidence["cached_read"]["count"] is None
        assert evidence["cached_read"]["state"] != "explicit_zero"
        assert record["provider_cache_miss"] is False
        assert record["response_cost_usd"] == pytest.approx(21976 * 1e-7)
        return
    _assert_invalid_input(record)


_UNUSABLE_USAGE_CASES = [
    (as_json, prior_failure, shape)
    for as_json in (True, False)
    for prior_failure in (False, True)
    for shape in ("empty", "negative", "negative_cache", "negative_output")
]


@pytest.mark.parametrize(("as_json", "prior_failure", "shape"), _UNUSABLE_USAGE_CASES)
def test_unusable_usage_keeps_the_adapted_tool_send(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    as_json: bool,
    prior_failure: bool,
    shape: str,
) -> None:
    """Unusable counters stay on the completed tool send and out of its ids."""

    usage = _unusable_usage(shape)
    response_id = "resp_unusable_usage"
    raw = (
        _json_completed(usage, tools=True, response_id=response_id)
        if as_json
        else _completed_sse(usage, response_id=response_id, output=[_function_call_output()])
    )
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if prior_failure and calls["n"] == 1:
            return _json_error(503, _ABANDONED_USAGE)(request)
        if as_json:
            return _json_upstream(raw)(request)
        return _sse_upstream(raw)(request)

    response, sent, records = _post_muse(
        monkeypatch,
        native=False,
        body=_plain_body(stream=not as_json, cache_key=_SYNTHETIC_CACHE_KEY, tools=True),
        accept="application/json" if as_json else "text/event-stream",
        handler=_handler,
    )

    assert response.status_code == 200
    assert response.content == raw
    if as_json:
        assert all(json.loads(request.content)["stream"] is False for request in sent)
    assert len(records) == (2 if prior_failure else 1)
    assert not any(str(record.get("litellm_call_id", "")).startswith("muse_code:tool:") for record in records)
    _assert_identifiers_omit(records, _SYNTHETIC_CACHE_KEY)
    completed = records[-1]
    _assert_validation(completed)
    assert str(completed["litellm_call_id"]).startswith(f"muse_code:response:{response_id}")
    assert completed["tool_names"] == ["exec_command"]
    assert completed["tool_call_count"] == 1
    assert len(completed["tool_activity"]) == 1
    evidence = completed["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "completed"
    _assert_unusable_shape(completed, shape)
    if prior_failure:
        _assert_one_logical_call(records, [1, 2])
        assert evidence["dispatch_kind"] == "retry"
        assert evidence["attempt_ordinal"] == 2
    else:
        assert evidence["dispatch_kind"] == "primary"
        assert evidence["attempt_ordinal"] == 1
        assert evidence["logical_call_id"] == completed["litellm_call_id"]
    report = _published_report(report_database, records)
    assert report["coverage"]["counted_sends"] == len(records)
    assert report["summary"]["misses"] == 0


def _raw_coercion_usage(shape: str) -> dict[str, Any]:
    usage = _zero_usage()
    if shape != "keep_total":
        usage.pop("total_tokens", None)
    if shape in {"input_bool", "input_str", "input_float", "derive_negative_input", "keep_total"}:
        usage["input_tokens"] = {
            "input_bool": True,
            "input_str": "23",
            "input_float": 3.7,
            "derive_negative_input": -7,
            "keep_total": -7,
        }[shape]
    elif shape == "output_bool":
        usage["output_tokens"] = True
    elif shape == "derive_negative_output":
        usage["output_tokens"] = -6
    elif shape == "cache_str":
        usage["input_tokens_details"] = {"cached_tokens": "12"}
    else:
        usage["input_tokens_details"] = {"cached_tokens": True}
    return usage


def _assert_raw_coercion(record: dict[str, Any], shape: str) -> None:
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    input_part = evidence["input"]
    cached = evidence["cached_read"]
    assert record["provider_cache_miss"] is False
    if shape in {"input_bool", "input_str", "input_float", "derive_negative_input", "keep_total"}:
        assert input_part["state"] == "invalid"
        assert input_part["presence"] == "invalid"
        assert input_part["count"] is None
        assert record["input_tokens"] == 0
        assert record["output_tokens"] == 29
        assert record["total_tokens"] == (22005 if shape == "keep_total" else 29)
        assert record["response_cost_usd"] is None
        assert cached["count"] is None
        assert cached["state"] != "explicit_zero"
        return
    if shape in {"cache_str", "cache_bool"}:
        assert cached["state"] == "invalid"
        assert cached["presence"] == "invalid"
        assert cached["count"] is None
        assert record["cache_read_input_tokens"] == 0
        assert record["input_tokens"] == 21976
        assert record["output_tokens"] == 29
        assert record["total_tokens"] == 22005
        assert input_part["count"] == 21976
        assert record["response_cost_usd"] == pytest.approx(21976 * 1e-7 + 29 * 2e-7)
        return
    assert record["output_tokens"] == 0
    assert record["input_tokens"] == 21976
    assert record["total_tokens"] == 21976
    assert input_part["count"] == 21976
    assert cached["count"] is None
    assert cached["state"] != "explicit_zero"
    assert record["response_cost_usd"] == pytest.approx(21976 * 1e-7)


_RAW_COERCION_CASES = (
    "input_bool",
    "input_str",
    "input_float",
    "output_bool",
    "cache_str",
    "cache_bool",
    "derive_negative_input",
    "derive_negative_output",
    "keep_total",
)


@pytest.mark.parametrize("shape", _RAW_COERCION_CASES)
def test_raw_muse_usage_is_not_priced_after_int_coercion(
    monkeypatch: pytest.MonkeyPatch,
    report_database: str,
    shape: str,
) -> None:
    """Only a real nonnegative Muse int is stored, derived, or priced."""

    response_id = "resp_raw_coercion"
    raw = _json_completed(
        _raw_coercion_usage(shape),
        tools=True,
        response_id=response_id,
    )
    response, sent, records = _post_muse(
        monkeypatch,
        native=False,
        body=_plain_body(stream=False, cache_key=_SYNTHETIC_CACHE_KEY, tools=True),
        accept="application/json",
        handler=_json_upstream(raw),
    )

    assert response.status_code == 200
    assert response.content == raw
    assert all(json.loads(request.content)["stream"] is False for request in sent)
    assert len(records) == 1
    completed = records[0]
    _assert_validation(completed)
    assert completed["tool_call_count"] == 1
    assert str(completed["litellm_call_id"]).startswith(f"muse_code:response:{response_id}")
    _assert_raw_coercion(completed, shape)
    report = _published_report(report_database, records)
    assert report["summary"]["misses"] == 0
