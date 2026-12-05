"""Focused coverage for OPENAI-097 managed Codex turn-state affinity."""

from __future__ import annotations

import json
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
    """

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import durable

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
) -> Any:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    body = {"model": _ACCOUNT["model"], "input": "hello", "stream": False}
    upstream_request = httpx.Request(
        "POST",
        _TARGET,
        headers=_MANAGED_HEADERS,
        json=body,
    )
    upstream_response = httpx.Response(
        status_code=200,
        headers={"content-type": "application/json", **response_headers},
        content=b'{"id":"resp_1","object":"response","status":"completed"}',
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

    mock_client.build_request = MagicMock(side_effect=build_request)
    mock_client.send = AsyncMock(return_value=upstream_response)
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
            return await pte.pass_through_request(
                request=request,
                target=_TARGET,
                custom_headers=dict(_MANAGED_HEADERS),
                user_api_key_dict=_caller(),
                custom_body=body,
                custom_llm_provider="openai",
                egress_credential_family="codex_oauth",
                forward_headers=False,
                stream=False,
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
async def test_same_turn_replay_is_forwarded_unchanged_after_tool_result(
    _fresh_turn_state,
) -> None:
    captured: list[httpx.Request] = []

    # Turn start: provider issues ts-1 and it is recorded for this account/turn.
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-1"},
        captured=captured,
    )
    # Tool follow-up in the same turn: stock Codex replays ts-1 unchanged.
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
