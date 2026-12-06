"""Focused coverage for the D1-802 prompt-cache transport context.

Each case exercises a distinct contract from the frozen design: identity
stability across alias re-entry, reservation versus transport invocation,
synthetic outcomes staying undispatched, separate turn-state stage facts,
lineage resolved only through the ledger's ``prior_ordinal``, first-set-wins
logical predecessor, a non-raising non-interfering observer, and the
request-wide abort guard.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import Request

from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_prompt_cache_transport as transport,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
    ProviderCallLedger,
    ProviderCallReservation,
)
from tests.test_litellm.proxy.pass_through_endpoints.test_openai097_codex_turn_state_affinity import (
    _ACCOUNT,
    _MANAGED_HEADERS,
    _TARGET,
    _caller,
    _deliver_response,
    _install_durable_store,
    _request,
    _send,
)


@pytest.fixture
def _fresh_turn_state(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import codex_turn_state

    monkeypatch.setenv("AAWM_CODEX_PROMPT_CACHE_ENABLED", "1")
    monkeypatch.setattr(codex_turn_state, "_memory_fallback", {})
    return _install_durable_store(monkeypatch)


_CONTEXT_KEY = transport.LOGICAL_PROMPT_CACHE_CONTEXT_STATE_KEY
_CANDIDATE_CONTEXT = {
    "provider": "openai",
    "model": _ACCOUNT["model"],
    "route_family": "codex_responses",
    "account_hash": _ACCOUNT["account_hash"],
    "lane_key": _ACCOUNT["lane_key"],
}


def _off_route_request() -> Request:
    return _request(turn_id="turn-off-route")


def _unowned_guard() -> SimpleNamespace:
    return SimpleNamespace(
        decision=SimpleNamespace(value="unowned"),
        reservation_token=None,
        held_reservation=False,
        provenance={},
    )


async def _inline_lease(_lease: Any, operation: Any) -> Any:
    return await operation()


def _reserve_on(
    ledger: ProviderCallLedger,
    *,
    allow_capacity_retry: bool = False,
) -> ProviderCallReservation:
    """Reserve on ``ledger`` with account context matching ``_ACCOUNT``."""

    return ledger.reserve(
        target=_TARGET,
        reason="passthrough_provider_request",
        candidate_context=_CANDIDATE_CONTEXT,
        prior_response_closed=True,
        allow_capacity_retry=allow_capacity_retry,
    )


def _new_ledger() -> ProviderCallLedger:
    return ProviderCallLedger(provider="openai", max_logical_provider_calls=4)


def _freeze(
    request: Request,
    reservation: ProviderCallReservation,
    *,
    litellm_call_id: str,
    capacity_retry_prior_ordinal: int | None = None,
) -> Any:
    attempt = transport.freeze_prompt_cache_attempt(
        request,
        reservation=reservation,
        litellm_call_id=litellm_call_id,
        prepared_model=_ACCOUNT["model"],
        account_label=_ACCOUNT["account_label"],
        account_hash=_ACCOUNT["account_hash"],
        capacity_retry_prior_ordinal=capacity_retry_prior_ordinal,
    )
    assert attempt is not None
    return attempt


@pytest.mark.asyncio
async def test_logical_identity_survives_alias_re_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(transport.ENVIRONMENT_ENV, "litellm-alpha")
    request = _off_route_request()

    first = transport.ensure_logical_prompt_cache_context(
        request,
        litellm_call_id="row-call-1",
        canonical_session_id="session-A",
    )
    # Alias re-entry: the candidate loop may mint a fresh row call ID.
    second = transport.ensure_logical_prompt_cache_context(
        request,
        litellm_call_id="row-call-2",
        canonical_session_id="session-IGNORED",
    )
    monkeypatch.setenv(transport.ENVIRONMENT_ENV, "litellm-production")
    third = transport.ensure_logical_prompt_cache_context(
        request,
        litellm_call_id="row-call-3",
    )

    assert second is not first
    assert third.logical_request_id == second.logical_request_id == "row-call-1"
    assert third.followup_started_at_utc == first.followup_started_at_utc
    assert third.environment == "litellm-alpha"
    assert third.canonical_session_id == "session-A"
    assert third.history_litellm_call_ids == ("row-call-2", "row-call-3")
    assert transport.get_logical_prompt_cache_context(request) is third
    assert getattr(request.state, _CONTEXT_KEY) is third


@pytest.mark.asyncio
async def test_final_send_observation_records_dispatch_and_frozen_facts(
    _fresh_turn_state,
) -> None:
    captured: list[httpx.Request] = []
    sends: list[tuple[httpx.Request, bool]] = []
    # The turn's first request issues the value; the follow-up replays it.
    await _send(
        request=_request(turn_id="turn-1"),
        response_headers={"x-codex-turn-state": "ts-secret-1"},
        captured=captured,
        sends=sends,
    )
    request = _request(turn_id="turn-1", turn_state="ts-secret-1")
    await _send(request=request, response_headers={}, captured=captured, sends=sends)
    assert len(sends) == 2
    prepared, follow_redirects = sends[-1]
    assert follow_redirects is False

    attempt = transport.get_prompt_cache_attempt(request, 1)
    assert attempt is not None
    assert transport.get_prompt_cache_attempt(request, 2) is None
    safe = attempt.to_safe_mapping()

    assert safe["dispatch_state"] == "dispatched"
    assert safe["dispatched_at_utc"] is not None
    assert safe["transport_outcome"] == "response_returned"
    assert safe["account_label"] == _ACCOUNT["account_label"]
    assert safe["account_hash"] == _ACCOUNT["account_hash"]
    assert safe["prepared_model"] == safe["model"] == _ACCOUNT["model"]
    # The ledger's opaque account fingerprint is carried; the raw lane key is not.
    assert isinstance(safe["account_fingerprint"], str)
    assert _ACCOUNT["lane_key"] not in json.dumps(safe)
    # The final-header fact is the captured prepared request's actual fact.
    assert safe["turn_state"] == {
        "received": "received",
        "verified": "verified",
        "final_header_present": "x-codex-turn-state" in prepared.headers,
    }
    assert safe["turn_state"]["final_header_present"] is True
    assert prepared.headers["x-codex-turn-state"] == "ts-secret-1"
    # No raw turn-state value or prompt body is retained in the projection.
    assert "ts-secret-1" not in json.dumps(safe)
    assert "hello" not in json.dumps(safe)
    # An ordinary first attempt has no retry parent and no logical predecessor.
    assert safe["retry_parent"] is None
    assert safe["parent"] is None
    assert safe["logical_predecessor"] is None
    assert safe["is_follow_up"] is False
    assert safe["logical_request_id"] == safe["history_litellm_call_id"]


@pytest.mark.asyncio
async def test_synthetic_overload_attempt_stays_undispatched(
    monkeypatch: pytest.MonkeyPatch,
    _fresh_turn_state,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.alpha_probe_control import (
        AlphaOverloadProbeControl,
        AlphaOverloadProbePlan,
    )

    monkeypatch.setenv(transport.ENVIRONMENT_ENV, "litellm-alpha")
    monkeypatch.setenv("AAWM_OPENAI_ALPHA_OVERLOAD_PROBE_ENABLED", "1")
    monkeypatch.setattr(proxy_server, "master_key", "sk-master-key")

    request = _request(turn_id="turn-1")
    request.state.aawm_openai_alpha_overload_probe_control = AlphaOverloadProbeControl(
        plan=AlphaOverloadProbePlan(actions=("overload",)),
        request_identity="probe-request-id",
        pre_admission_rejection_reason=None,
    )
    # The synthetic overload is classified as transient capacity, which the
    # route's capacity-retry coordinator would normally retry.  Disable the
    # coordinator so this case observes exactly one reservation: the synthetic
    # one.  (The retry case is covered by the capacity-parent lineage test.)
    monkeypatch.setenv("AAWM_OPENAI_CAPACITY_RETRY_ENABLED", "0")

    # Drive the production route with a real prepared request builder; the
    # client's send must never be invoked because the synthetic branch returns
    # before the transport operation is entered.
    captured: list[httpx.Request] = []

    def build_request(**kwargs: Any) -> httpx.Request:
        prepared = httpx.Request(
            kwargs.get("method", "POST"),
            kwargs["url"],
            headers=kwargs["headers"],
            json=kwargs.get("json"),
        )
        captured.append(prepared)
        return prepared

    mock_client = MagicMock()
    mock_client.build_request = MagicMock(side_effect=build_request)
    mock_client.send = AsyncMock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"id": "resp_1", "object": "response", "status": "completed"}),
            request=httpx.Request("POST", _TARGET, headers=_MANAGED_HEADERS),
        )
    )
    client_holder = MagicMock()
    client_holder.client = mock_client
    body = {"model": _ACCOUNT["model"], "input": "hello", "stream": False}
    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client",
            return_value=client_holder,
        ),
        patch.object(
            sa,
            "ensure_session_owner_guard_for_request",
            new=AsyncMock(return_value=_unowned_guard()),
        ),
        patch.object(sa, "run_with_session_owner_lease_renewal", new=_inline_lease),
        patch.object(pte, "_aawm_session_owner_pre_send_guard", new=AsyncMock()),
        patch.object(pte, "_aawm_session_owner_on_upstream_result", new=AsyncMock()),
        patch.object(proxy_server, "proxy_logging_obj") as mock_logging_obj,
    ):
        mock_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        mock_logging_obj.post_call_success_hook = AsyncMock()
        mock_logging_obj.post_call_failure_hook = AsyncMock()
        response = await pte.pass_through_request(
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
    await _deliver_response(response)

    attempt = transport.get_prompt_cache_attempt(request, 1)
    assert attempt is not None
    assert attempt.dispatch_state == "synthetic"
    assert attempt.dispatched_at_utc is None
    assert attempt.transport_outcome is None
    assert all(sent.headers.get("x-codex-turn-state") is None for sent in captured)
    assert mock_client.send.await_count == 0


@pytest.mark.parametrize(
    ("turn_state", "expected"),
    [
        (None, ("absent", "not_verified")),
        ("ts-unverified", ("received", "not_verified")),
    ],
)
@pytest.mark.asyncio
async def test_turn_state_stages_are_separate_facts(
    turn_state: str | None,
    expected: tuple[str, str],
    _fresh_turn_state,
) -> None:
    captured: list[httpx.Request] = []
    request = _request(turn_id="turn-stages", turn_state=turn_state)
    await _send(request=request, response_headers={}, captured=captured)

    attempt = transport.get_prompt_cache_attempt(request, 1)
    assert attempt is not None
    turn = attempt.to_safe_mapping()["turn_state"]
    assert (turn["received"], turn["verified"]) == expected
    # A value is only forwarded onto the wire when it was verified.
    assert turn["final_header_present"] is False


@pytest.mark.asyncio
async def test_permissive_proxy_bearer_cannot_create_a_comparison_baseline(
    monkeypatch: pytest.MonkeyPatch, _fresh_turn_state
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import _user_api_key_auth_builder
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_runtime,
    )

    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setenv("AAWM_CODEX_PROMPT_CACHE_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv("AAWM_CODEX_PROMPT_CACHE_KEY_ID", "test-key")
    monkeypatch.setenv("AAWM_CODEX_PROMPT_CACHE_NAMESPACE", "test-namespace")
    monkeypatch.setenv("AAWM_CODEX_PROMPT_CACHE_KEY_B64", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")
    coordinator = MagicMock()
    monkeypatch.setattr(codex_prompt_cache_runtime, "get_runtime_coordinator", coordinator)
    request = _request(turn_id="turn-unverified")
    body = {"model": _ACCOUNT["model"], "input": [{"type": "message", "role": "user", "content": "ok"}]}

    caller = await _user_api_key_auth_builder(
        request=request,
        api_key="Bearer unverified-key",
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data=body,
    )
    assert caller.api_key
    await _send(request=request, response_headers={}, captured=[], body=body, caller=caller)

    attempt = transport.get_prompt_cache_attempt(request, 1)
    assert attempt is not None
    assert attempt.to_safe_mapping()["comparison"]["unavailable_reason"] == "auth_scope_unavailable"
    coordinator.assert_not_called()


@pytest.mark.asyncio
async def test_capacity_retry_parent_resolves_through_prior_ordinal() -> None:
    request = _off_route_request()
    transport.ensure_logical_prompt_cache_context(
        request,
        litellm_call_id="row-call-A",
        canonical_session_id="session-A",
    )

    ledger = _new_ledger()
    first = _reserve_on(ledger)
    first_attempt = _freeze(request, first, litellm_call_id="row-call-A")
    assert first_attempt.parent is None

    # The ledger grants a one-use capacity retry bound to the prior ordinal.
    # The production seam reads it from snapshot() before reserve() consumes it.
    assert ledger.authorize_capacity_retry(
        target=_TARGET,
        candidate_context=_CANDIDATE_CONTEXT,
        deadline_at_monotonic=time.monotonic() + 30.0,
    )
    prior_ordinal = ledger.snapshot()["capacity_retry_authorization"]["prior_ordinal"]
    assert prior_ordinal == 1
    second = _reserve_on(ledger, allow_capacity_retry=True)
    assert second.ordinal == 2
    # reserve() consumed the authorization: the parent had to be read first.
    assert ledger.snapshot()["capacity_retry_authorization"] is None

    second_attempt = _freeze(
        request,
        second,
        litellm_call_id="row-call-B",
        capacity_retry_prior_ordinal=prior_ordinal,
    )
    # The parent is the complete call-ID/ordinal reference from the ledger,
    # never ordinal-1, row order, or chronology.
    assert second_attempt.parent == transport.PromptCacheAttemptLocator(
        history_litellm_call_id="row-call-A",
        ordinal=1,
    )
    safe = second_attempt.to_safe_mapping()
    assert safe["retry_parent"] == {"litellm_call_id": "row-call-A", "ordinal": 1}
    assert safe["parent"] == safe["retry_parent"]
    assert safe["logical_predecessor"] is None

    # An unknown prior ordinal leaves the parent None rather than guessed.
    orphan_request = _off_route_request()
    transport.ensure_logical_prompt_cache_context(orphan_request, litellm_call_id="row-call-C")
    orphan_attempt = _freeze(
        orphan_request,
        _reserve_on(_new_ledger()),
        litellm_call_id="row-call-C",
        capacity_retry_prior_ordinal=7,
    )
    assert orphan_attempt.parent is None


@pytest.mark.asyncio
async def test_logical_predecessor_is_first_set_wins_and_derives_follow_up() -> None:
    request = _off_route_request()
    transport.ensure_logical_prompt_cache_context(
        request,
        litellm_call_id="row-call-A",
        canonical_session_id="session-A",
    )
    ledger = _new_ledger()

    before = _freeze(request, _reserve_on(ledger), litellm_call_id="row-call-A")
    assert before.is_follow_up is False
    assert before.logical_predecessor is None

    predecessor = transport.PromptCacheAttemptLocator(
        history_litellm_call_id="row-previous-turn",
        ordinal=2,
    )
    assert transport.set_logical_prompt_cache_predecessor(request, predecessor=predecessor) is True
    # The follow-up fact was frozen at freeze time and is not rewritten; the
    # logical predecessor is a shared logical fact that later reads expose.
    reread = transport.get_prompt_cache_attempt(request, 1)
    assert reread is not None
    assert reread.is_follow_up is False
    assert reread.logical_predecessor == predecessor
    assert (
        transport.set_logical_prompt_cache_predecessor(
            request,
            predecessor=transport.PromptCacheAttemptLocator(
                history_litellm_call_id="row-late-derivation",
                ordinal=1,
            ),
        )
        is False
    )
    context = transport.get_logical_prompt_cache_context(request)
    assert context is not None
    assert context.predecessor == predecessor
    assert context.to_namespace_mapping()["predecessor"] == {
        "litellm_call_id": "row-previous-turn",
        "ordinal": 2,
    }
    after = _freeze(request, _reserve_on(ledger), litellm_call_id="row-call-B")
    assert after.is_follow_up is True
    assert after.logical_predecessor == predecessor


@pytest.mark.asyncio
async def test_observer_is_non_raising_and_freezes_comparison_once() -> None:
    request = _off_route_request()
    transport.ensure_logical_prompt_cache_context(request, litellm_call_id="row-call-A")
    reservation = _reserve_on(_new_ledger())
    _freeze(request, reservation, litellm_call_id="row-call-A")
    prepared = httpx.Request("POST", _TARGET, headers={})

    def _raising_loader(_prepared: Any) -> dict[str, Any]:
        raise RuntimeError("comparison loader must be contained")

    # A raising loader is contained: the observer returns None and the send
    # proceeds; the attempt stays reserved, not dispatched.
    assert (
        transport.observe_prompt_cache_final_send(
            request,
            reservation=reservation,
            prepared_request=prepared,
            comparison_loader=_raising_loader,
        )
        is None
    )
    attempt = transport.get_prompt_cache_attempt(request, 1)
    assert attempt is not None
    assert attempt.dispatch_state == "reserved_not_dispatched"
    assert attempt.dispatched_at_utc is None

    calls: list[int] = []

    def _loader(prepared_request: Any) -> dict[str, Any]:
        calls.append(1)
        return {"availability": "available", "url": str(prepared_request.url)}

    assert (
        transport.observe_prompt_cache_final_send(
            request,
            reservation=reservation,
            prepared_request=prepared,
            comparison_loader=_loader,
        )
        is not None
    )
    assert (
        transport.observe_prompt_cache_final_send(
            request,
            reservation=reservation,
            prepared_request=prepared,
            comparison_loader=_loader,
        )
        is not None
    )
    assert len(calls) == 1
    frozen = transport.get_prompt_cache_attempt(request, 1)
    assert frozen is not None
    assert frozen.comparison == {"availability": "available", "url": _TARGET}
    assert frozen.dispatch_state == "dispatched"


@pytest.mark.asyncio
async def test_request_abort_only_touches_still_reserved_attempts() -> None:
    request = _off_route_request()
    transport.ensure_logical_prompt_cache_context(request, litellm_call_id="row-call-A")
    ledger = _new_ledger()
    first = _reserve_on(ledger)
    _freeze(request, first, litellm_call_id="row-call-A")
    second = _reserve_on(ledger)
    _freeze(request, second, litellm_call_id="row-call-B")
    third = _reserve_on(ledger)
    _freeze(request, third, litellm_call_id="row-call-C")

    # Attempt 1 dispatches, attempt 3 is synthetic, attempt 2 stays reserved.
    transport.observe_prompt_cache_final_send(
        request,
        reservation=first,
        prepared_request=httpx.Request("POST", _TARGET),
    )
    transport.mark_prompt_cache_undispatched(request, reservation=third, reason="synthetic")
    transport.mark_prompt_cache_request_aborted(request)

    assert transport.get_prompt_cache_attempt(request, 1).dispatch_state == "dispatched"
    assert transport.get_prompt_cache_attempt(request, 2).dispatch_state == "pre_send_aborted"
    assert transport.get_prompt_cache_attempt(request, 3).dispatch_state == "synthetic"
    # Marking an already-dispatched attempt as aborted is a no-op.
    transport.mark_prompt_cache_undispatched(request, reservation=first, reason="pre_send_aborted")
    assert transport.get_prompt_cache_attempt(request, 1).dispatch_state == "dispatched"


@pytest.mark.asyncio
async def test_off_route_and_unknown_lookups_never_raise() -> None:
    request = _off_route_request()
    reservation = _reserve_on(_new_ledger())

    assert transport.get_logical_prompt_cache_context(request) is None
    assert transport.get_prompt_cache_attempt(request, 1) is None
    assert (
        transport.observe_prompt_cache_final_send(
            request,
            reservation=reservation,
            prepared_request=httpx.Request("POST", _TARGET),
        )
        is None
    )
    assert (
        transport.freeze_prompt_cache_attempt(
            request,
            reservation=reservation,
            litellm_call_id="row-call-A",
            prepared_model=_ACCOUNT["model"],
        )
        is None
    )
    transport.mark_prompt_cache_undispatched(request, reservation=reservation, reason="synthetic")
    transport.mark_prompt_cache_request_aborted(request)
    transport.record_prompt_cache_turn_state(request, received=True, verified=True)
    assert transport.set_logical_prompt_cache_predecessor(request, predecessor=None) is False
