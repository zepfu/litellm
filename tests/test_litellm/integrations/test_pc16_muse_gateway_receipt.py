"""Gateway send receipt and native Muse cached-token zero."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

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
    assert failed_evidence["attempt_id"] != completed_evidence["attempt_id"]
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
    _assert_retry_dispatch_pair(qualified, sent, hashed)


def test_direct_adapted_sse_tool_row_is_not_a_second_provider_send(
    monkeypatch: pytest.MonkeyPatch,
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
    qualified = _qualified_records(queued)
    assert len(qualified) == 1
    assert str(qualified[0]["litellm_call_id"]).startswith("muse_code:response:")
    assert qualified[0]["input_tokens"] == 21976
    assert qualified[0]["tool_names"] == ["exec_command"]
    tool_rows = [
        record
        for record in queued
        if str(record.get("litellm_call_id", "")).startswith("muse_code:tool:")
    ]
    assert len(tool_rows) == 1
    tool_evidence = tool_rows[0]["metadata"]["pc16_cache_evidence_v1"]
    assert "bounded_attempt" not in tool_evidence
    assert tool_rows[0]["tool_names"] == ["exec_command"]
    assert tool_rows[0]["tool_call_count"] == 1
    _assert_evidence_digests_sent(
        qualified[0]["metadata"]["pc16_cache_evidence_v1"],
        sent[0],
        _SECRET,
        _HOST_BEARER,
        _RAW_KEY,
        str(auth.token),
    )
