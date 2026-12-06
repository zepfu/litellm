"""Focused coverage for OPENAI-097 managed Codex turn-state affinity."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

_TARGET = "https://chatgpt.com/backend-api/codex/responses"
_ACCOUNT = {
    "account_label": "account1",
    "account_hash": "hash-account-1",
    "lane_key": "codex-oauth:account1:hash-account-1",
    "model": "gpt-6.2-sol",
}
_OTHER_ACCOUNT = {
    "account_label": "account2",
    "account_hash": "hash-account-2",
    "lane_key": "codex-oauth:account2:hash-account-2",
    "model": "gpt-6.2-sol",
}
_MANAGED_HEADERS = {
    "Authorization": "Bearer managed-token",
    "chatgpt-account-id": "acct-1",
    "session_id": "codex-session",
}

_NO_OP_SESSION_OWNER_GUARD = SimpleNamespace(
    decision=SimpleNamespace(value="unowned"),
    reservation_token=None,
    held_reservation=False,
    provenance={},
)


def _turn_headers(
    turn_id: str,
    turn_state: str | None = None,
    extra: list[tuple[bytes, bytes]] | None = None,
) -> list[tuple[bytes, bytes]]:
    metadata = json.dumps({"turn_id": turn_id})
    headers = [
        (b"session_id", b"codex-session"),
        (b"user-agent", b"codex-cli/1.0"),
        (b"originator", b"codex_cli_rs"),
        (b"x-codex-turn-metadata", metadata.encode("utf-8")),
    ]
    if turn_state is not None:
        headers.append((b"x-codex-turn-state", turn_state.encode("utf-8")))
    return headers + (extra or [])


def _request(
    *,
    turn_id: str,
    turn_state: str | None = None,
    account: dict[str, str] | None = None,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> Request:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/v1/responses",
            "raw_path": b"/openai_passthrough/v1/responses",
            "query_string": b"",
            "headers": _turn_headers(turn_id, turn_state, extra_headers),
            "client": ("127.0.0.1", 4100),
            "server": ("testserver", 80),
            "http_version": "1.1",
        }
    )
    request.is_disconnected = AsyncMock(return_value=False)
    request.state.aawm_codex_oauth_selected_account = dict(account or _ACCOUNT)
    request.state.aawm_openai_candidate_context = {
        "provider": "openai",
        "model": _ACCOUNT["model"],
        "route_family": "codex_responses",
    }
    return request


def _caller() -> UserAPIKeyAuth:
    # A hashed virtual key, matching what UserAPIKeyAuth carries for DB keys.
    return UserAPIKeyAuth(
        api_key="hash:" + "a" * 64,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )


def _install_durable_store(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Install a dict-backed DualCache double in the shape ``durable.py`` uses.

    Reads go through ``dual_cache.async_get_cache``; writes go directly to
    ``redis_cache.async_set_cache``. Both share one dict so the persisted
    payload can be inspected without a Redis server or ``fakeredis``.

    The route modules are imported first: importing ``pass_through_endpoints``
    lazily imports ``llm_passthrough_endpoints``, whose module-level
    ``configure_durable_runtime`` call replaces ``_dual_cache_override`` with
    the production lookup. Installing the override afterwards is what keeps it
    in effect for the whole route.
    """

    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import durable

    # Keep explicit references: importing these modules before installing the
    # override is the behavior under test, not incidental fixture setup.
    _ = (proxy_server, pass_through_endpoints)
    store: dict[str, str] = {}
    redis_cache = SimpleNamespace()
    dual_cache = SimpleNamespace()

    async def async_get_cache(key: Any, **_kwargs: Any) -> Any:
        cached = store.get(key)
        return json.loads(cached) if cached is not None else None

    async def async_set_cache(*, key: Any, value: Any, ttl: float, **_kwargs: Any) -> bool:
        store[key] = json.dumps(value)
        return True

    redis_cache.async_set_cache = async_set_cache
    redis_cache.async_get_cache = async_get_cache
    dual_cache.redis_cache = redis_cache
    dual_cache.in_memory_cache = None
    dual_cache.async_get_cache = async_get_cache
    dual_cache.async_set_cache = AsyncMock()
    monkeypatch.setattr(durable, "_dual_cache_override", lambda: dual_cache)
    return store


async def _run_owner_renewal_inline(_lease, operation):
    return await operation()


async def _send(
    *,
    request: Request,
    response_headers: dict[str, str],
    captured: list[httpx.Request],
    sends: list[tuple[httpx.Request, bool]] | None = None,
    caller: UserAPIKeyAuth | None = None,
    target: str = _TARGET,
    body: dict[str, Any] | None = None,
    response_status: str = "completed",
    stream: bool = False,
    deliver: bool = True,
) -> Any:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    body = body or {"model": _ACCOUNT["model"], "input": "hello", "stream": False}
    response_content: bytes
    content_type: str
    if stream:
        content_type = "text/event-stream"
        response_content = _sse_body()
    else:
        content_type = "application/json"
        response_content = json.dumps(
            {"id": "resp_1", "object": "response", "status": response_status}
        ).encode("utf-8")
    upstream_request = httpx.Request(
        "POST",
        target,
        headers=_MANAGED_HEADERS,
        json=body,
    )
    upstream_response = httpx.Response(
        status_code=200,
        headers={"content-type": content_type, **response_headers},
        content=response_content,
        request=upstream_request,
    )
    mock_client = MagicMock()

    def build_request(**kwargs: Any) -> httpx.Request:
        prepared = httpx.Request(
            kwargs.get("method", "POST"),
            kwargs["url"],
            headers=kwargs["headers"],
            json=kwargs.get("json"),
        )
        captured.append(prepared)
        return prepared

    async def send(request: httpx.Request, **kwargs: Any) -> httpx.Response:
        if sends is not None:
            sends.append((request, kwargs["follow_redirects"]))
        return upstream_response

    mock_client.build_request = MagicMock(side_effect=build_request)
    mock_client.send = AsyncMock(side_effect=send)
    mock_client_obj = MagicMock()
    mock_client_obj.client = mock_client

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client",
            return_value=mock_client_obj,
        ),
        patch.object(
            sa,
            "ensure_session_owner_guard_for_request",
            new=AsyncMock(return_value=_NO_OP_SESSION_OWNER_GUARD),
        ),
        patch.object(
            sa,
            "run_with_session_owner_lease_renewal",
            new=_run_owner_renewal_inline,
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._aawm_session_owner_pre_send_guard",
            new=AsyncMock(),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints._aawm_session_owner_on_upstream_result",
            new=AsyncMock(),
        ),
        patch.object(
            proxy_server,
            "proxy_logging_obj",
        ) as mock_logging_obj,
    ):
        mock_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        mock_logging_obj.post_call_success_hook = AsyncMock()
        mock_logging_obj.post_call_failure_hook = AsyncMock()
        with patch.object(
            pte.pass_through_endpoint_logging,
            "pass_through_async_success_handler",
            new_callable=AsyncMock,
        ):
            response_to_return = await pte.pass_through_request(
                request=request,
                target=target,
                custom_headers=dict(_MANAGED_HEADERS),
                user_api_key_dict=caller or _caller(),
                custom_body=body,
                custom_llm_provider="openai",
                egress_credential_family="codex_oauth",
                forward_headers=False,
                stream=stream,
            )
    if deliver:
        await _deliver_response(response_to_return)
    return response_to_return


async def _deliver_response(response: Any) -> None:
    """Drive a native Responses response through ASGI like a real server would.

    The marker must be durable at the header send, which happens inside the
    response's own ASGI ``__call__``, so unit tests must drive it.
    """

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesBufferedResponse,
        OpenAIResponsesStreamingResponse,
    )

    if not isinstance(
        response, (OpenAIResponsesBufferedResponse, OpenAIResponsesStreamingResponse)
    ):
        return

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def receive() -> dict[str, Any]:
        # The request is already consumed. The client stays connected while
        # the response is sent, so wait for cancellation from the sender.
        return await asyncio.Future()

    await response(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 4100),
            "http_version": "1.1",
        },
        receive,
        send,
    )
    assert sent, "response delivered no ASGI messages"


def _sse_body() -> bytes:
    """A minimal native Responses SSE stream ending in ``response.completed``."""

    return (
        b"event: response.created\n"
        b'data: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"resp_1","status":"completed"}}\n\n'
    )


def _sent_turn_state(prepared: httpx.Request) -> str | None:
    return prepared.headers.get("x-codex-turn-state")


@pytest.fixture(autouse=True)
def _fresh_turn_state(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import codex_turn_state

    monkeypatch.setattr(codex_turn_state, "_memory_fallback", {})
    store = _install_durable_store(monkeypatch)
    return store


@pytest.mark.asyncio
async def test_baseline_first_request_has_no_turn_state_and_records_response(
    _fresh_turn_state,
) -> None:
    captured: list[httpx.Request] = []
    response = await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )

    # First request in a turn carries no state; the provider's header is relayed.
    assert _sent_turn_state(captured[0]) is None
    assert response.headers["x-codex-turn-state"] == "ts-1"
    # The raw token never reaches the durable store; only a presence marker is kept.
    (persisted,) = _fresh_turn_state.values()
    assert "ts-1" not in persisted
    assert json.loads(persisted) == {
        "schema": "aawm_codex_turn_state_v1",
        "expires_at_epoch": json.loads(persisted)["expires_at_epoch"],
    }


@pytest.mark.asyncio
async def test_same_turn_replay_is_forwarded_unchanged_on_second_request(
    _fresh_turn_state,
) -> None:
    captured: list[httpx.Request] = []

    # Turn start: provider issues ts-1 and it is recorded for this account/turn.
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    # Second request in the same turn: stock Codex replays ts-1 unchanged.
    await _send(
        request=_request(turn_id="turn-1", turn_state="ts-1"),
        response_headers={},
        captured=captured,
    )

    assert _sent_turn_state(captured[0]) is None
    assert _sent_turn_state(captured[1]) == "ts-1"
    assert len(_fresh_turn_state) == 1


@pytest.mark.asyncio
async def test_first_issued_turn_state_stays_valid_after_a_later_response_issues_a_new_value(
    _fresh_turn_state,
) -> None:
    captured: list[httpx.Request] = []

    # Codex keeps the FIRST value in a OnceLock. The second response issues
    # ts-2, but the client must keep replaying ts-1 on the third request.
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    await _send(
        request=_request(turn_id="turn-1", turn_state="ts-1"),
        response_headers={"x-codex-turn-state": "ts-2"},
        captured=captured,
    )
    await _send(
        request=_request(turn_id="turn-1", turn_state="ts-1"),
        response_headers={},
        captured=captured,
    )

    assert _sent_turn_state(captured[1]) == "ts-1"
    assert _sent_turn_state(captured[2]) == "ts-1"
    # Each issued value has its own key; neither overwrites the other.
    assert len(_fresh_turn_state) == 2


@pytest.mark.asyncio
async def test_new_turn_strips_prior_turn_state(_fresh_turn_state) -> None:
    captured: list[httpx.Request] = []
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    # Stock Codex never sends prior-turn state, but a stale client might.
    await _send(
        request=_request(turn_id="turn-2", turn_state="ts-1"),
        response_headers={},
        captured=captured,
    )

    assert _sent_turn_state(captured[1]) is None


@pytest.mark.asyncio
async def test_account_failover_strips_prior_account_state(_fresh_turn_state) -> None:
    captured: list[httpx.Request] = []
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    # Same turn, but the retry was reselected onto a different account.
    await _send(
        request=_request(turn_id="turn-1", turn_state="ts-1", account=_OTHER_ACCOUNT),
        response_headers={},
        captured=captured,
    )

    assert _sent_turn_state(captured[1]) is None


@pytest.mark.asyncio
async def test_absent_inbound_state_stays_absent_on_replay(_fresh_turn_state) -> None:
    captured: list[httpx.Request] = []
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={},
        captured=captured,
    )

    assert _sent_turn_state(captured[1]) is None


@pytest.mark.asyncio
async def test_client_xpass_turn_state_injection_is_stripped(_fresh_turn_state) -> None:
    captured: list[httpx.Request] = []
    await _send(
        request=_request(
            turn_id="turn-1",
            extra_headers=[(b"x-pass-x-codex-turn-state", b"injected")],
        ),
        response_headers={},
        captured=captured,
    )

    assert _sent_turn_state(captured[0]) is None


@pytest.mark.asyncio
async def test_replay_without_turn_metadata_fails_closed(_fresh_turn_state) -> None:
    captured: list[httpx.Request] = []
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    bare = _request(turn_id="turn-1", turn_state="ts-1")
    bare.scope["headers"] = [(name, value) for name, value in bare.scope["headers"] if name != b"x-codex-turn-metadata"]
    await _send(request=bare, response_headers={}, captured=captured)

    assert _sent_turn_state(captured[1]) is None


@pytest.mark.asyncio
async def test_replay_without_any_session_identity_fails_closed(
    _fresh_turn_state,
) -> None:
    """A turn with no resolvable session anywhere is never recorded/replayed.

    The scope resolves from the same parsed body the route uses, so a body
    ``client_metadata.thread_id`` counts as a session even without headers,
    and its absence together with the header leaves no scope at all.
    """

    captured: list[httpx.Request] = []
    no_session = _request(turn_id="turn-1")
    no_session.scope["headers"] = [
        (name, value) for name, value in no_session.scope["headers"] if name != b"session_id"
    ]
    await _send(
        request=no_session,
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    assert _fresh_turn_state == {}

    # Replaying the never-recorded value onto a request that does have a
    # session must still fail closed, because it was never issued to a scope.
    await _send(
        request=_request(turn_id="turn-1", turn_state="ts-1"),
        response_headers={},
        captured=captured,
    )
    assert _sent_turn_state(captured[1]) is None


@pytest.mark.asyncio
async def test_body_thread_id_provides_the_turn_session_scope(_fresh_turn_state) -> None:
    """Body ``client_metadata.thread_id`` outranks headers for turn scope."""

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_turn_state import (
        resolve_codex_turn_scope,
    )

    captured: list[httpx.Request] = []
    body = {
        "model": _ACCOUNT["model"],
        "input": "hello",
        "stream": False,
        "client_metadata": {"thread_id": "thr-body"},
    }
    request = _request(turn_id="turn-1")
    scope = resolve_codex_turn_scope(
        request=request,
        request_body=body,
        user_api_key_dict=_caller(),
    )
    assert scope is not None
    assert scope.session_scope == "thr-body"
    # Without the body, the same request resolves from the session header.
    header_only_scope = resolve_codex_turn_scope(
        request=request,
        request_body=None,
        user_api_key_dict=_caller(),
    )
    assert header_only_scope is not None
    assert header_only_scope.session_scope == "codex-session"

    await _send(
        request=request,
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
        body=body,
    )
    assert len(_fresh_turn_state) == 1


@pytest.mark.asyncio
async def test_non_native_managed_subdomain_does_not_authorize_turn_state(
    _fresh_turn_state,
) -> None:
    """Only the selected native wire response can authorize replay."""

    captured: list[httpx.Request] = []
    target = "https://edge.chatgpt.com/backend-api/codex/responses"
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
        target=target,
    )
    assert _fresh_turn_state == {}

    await _send(
        request=_request(
            turn_id="turn-1",
            turn_state="ts-1",
            extra_headers=[(b"x-pass-x-codex-turn-state", b"injected")],
        ),
        response_headers={},
        captured=captured,
        target=target,
    )
    assert _sent_turn_state(captured[1]) is None


def _asgi_scope() -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "method": "POST",
        "path": "/openai_passthrough/v1/responses",
        "headers": [],
        "query_string": b"",
        "scheme": "http",
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 4100),
        "http_version": "1.1",
    }


async def _receive() -> dict[str, Any]:
    # StreamingResponse runs a sibling disconnect listener until body delivery
    # finishes. Block that listener so the response task can complete and
    # cancel it; returning ``http.request`` forever would create a busy loop.
    await asyncio.Event().wait()
    raise AssertionError("unreachable")


@pytest.mark.asyncio
async def test_turn_state_is_recorded_before_the_header_reaches_the_client(
    _fresh_turn_state,
) -> None:
    """The marker is durable before ``http.response.start`` is sent.

    Stock Codex can start the next same-turn request as soon as it observes
    the header, so recording after delivery would race that request. The
    buffered case ends incomplete, so the header is recorded even when the
    body never completes. The streaming response type owns its own ASGI
    send and is covered separately below.
    """

    captured: list[httpx.Request] = []
    observed_at_header_send: list[int] = []

    response_to_return = await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
        response_status="incomplete",
        deliver=False,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesBufferedResponse,
    )

    assert isinstance(response_to_return, OpenAIResponsesBufferedResponse)

    async def send(message: dict[str, Any]) -> None:
        if message.get("type") == "http.response.start":
            observed_at_header_send.append(len(_fresh_turn_state))

    await response_to_return(_asgi_scope(), _receive, send)
    assert observed_at_header_send == [1]
    assert len(_fresh_turn_state) == 1
    assert "response_start_callback_error" not in response_to_return.wire_trace.metadata

    await _send(
        request=_request(turn_id="turn-1", turn_state="ts-1"),
        response_headers={},
        captured=captured,
    )
    assert _sent_turn_state(captured[1]) == "ts-1"


@pytest.mark.asyncio
async def test_streaming_response_records_turn_state_before_the_header_reaches_the_client(
    _fresh_turn_state,
) -> None:
    """The streaming response type runs the response-start consumer itself.

    ``OpenAIResponsesStreamingResponse._tracked_send`` is the one place the
    consumer runs for SSE delivery, so drive that response's ASGI ``__call__``
    directly with the real production callback registered on its trace. The
    full streaming route is not exercised here; the route-level contract is
    covered by the buffered case above.
    """

    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesStreamingResponse,
        OpenAIResponsesWireTrace,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_turn_state import (
        CodexTurnScope,
        resolve_codex_turn_scope,
    )

    request = _request(turn_id="turn-1")
    scope = resolve_codex_turn_scope(
        request=request,
        request_body=None,
        user_api_key_dict=_caller(),
    )
    assert isinstance(scope, CodexTurnScope)
    binding = pte._build_immutable_openai_binding(
        target_url=httpx.URL(_TARGET),
        custom_llm_provider="openai",
        egress_credential_family="codex_oauth",
        expected_target_family="codex_oauth",
        selected_openai_headers=request.headers,
        request=request,
        request_body=None,
    )
    assert binding.expected_account_hash == _ACCOUNT["account_hash"]
    assert binding.expected_lane_key == _ACCOUNT["lane_key"]

    async def body() -> AsyncIterator[bytes]:
        yield _sse_body()

    wire_trace = OpenAIResponsesWireTrace()
    wire_trace.register_response_start_callback(
        pte._codex_turn_state_response_start_callback(
            immutable_openai_binding=binding,
            scope=scope,
        )
    )
    response = OpenAIResponsesStreamingResponse(
        body(),
        wire_trace=wire_trace,
        headers={"content-type": "text/event-stream", "x-codex-turn-state": "ts-1"},
    )

    observed_at_header_send: list[int] = []

    async def send(message: dict[str, Any]) -> None:
        if message.get("type") == "http.response.start":
            observed_at_header_send.append(len(_fresh_turn_state))

    await response(_asgi_scope(), _receive, send)
    assert observed_at_header_send == [1]
    assert len(_fresh_turn_state) == 1
    assert "response_start_callback_error" not in wire_trace.metadata
