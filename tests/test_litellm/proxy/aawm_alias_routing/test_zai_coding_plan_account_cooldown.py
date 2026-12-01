"""ZAI-021 account-wide Coding Plan quota publication and clearance fence."""

from __future__ import annotations

import inspect
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    cooldown_apply,
    error_signals,
    selection,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_apply import (
    _resolve_auto_agent_cooldown_publication_plan,
    configure_cooldown_apply_runtime,
    execute_cooldown_publication_transaction,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state import (
    _publish_codex_cooldown_memory,
    configure_cooldown_state_runtime,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.error_signals import (
    _classify_codex_auto_agent_retryable_exhaustion,
    _get_codex_auto_agent_candidate_cooldown_scope,
    configure_error_signals_runtime,
    resolve_zai_coding_plan_quota_publication,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.selection import (
    _clear_zai_coding_plan_account_quota_cooldown,
    _select_codex_auto_agent_candidate,
    active_zai_account_quota_publication,
    publish_zai_account_cooldown_telemetry,
    zai_generation_can_clear_cooldown,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
    SelectionEnumeration,
)
from tests.test_litellm.proxy.aawm_alias_routing.test_wave5b_selection import (
    _configure_selection,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
    AliasRoutingStateManager,
)

_ACCOUNT_KEY = CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
_CANDIDATE_KEY = "zai_coding_plan:glm-5.3:candidate"
_ACCOUNT_QUOTA_CODES = (1308, 1309, 1310, 1313, 1316, 1317)
_ROUTE_FAMILY = "codex_zai_coding_plan_chat_completions_adapter"


class _CodingPlanError(Exception):
    def __init__(self, *, code: object, status_code: int = 429) -> None:
        super().__init__(f"coding plan {code}")
        self.status_code = status_code
        self.detail = {
            "error": {
                "type": "throttling_error",
                "code": code,
                "message": f"coding plan {code}",
            }
        }


def _zai_candidate() -> dict[str, Any]:
    return {
        "provider": "zai_coding_plan",
        "model": "zai_coding_plan/glm-5.3",
        "route_family": _ROUTE_FAMILY,
    }


def _healthy_window(period: str, remaining_pct: float) -> dict[str, Any]:
    return {
        "quota_period": period,
        "remaining_pct": remaining_pct,
        "exhausted": remaining_pct <= 0.0,
    }


def _generation(
    generation_id: str,
    observed_at: float,
    *,
    remaining_5h: float = 10.0,
    remaining_7d: float = 20.0,
    generation_complete: bool = True,
    recovery_bearing: bool = True,
    account_hash: str = "acct-hash",
) -> dict[str, Any]:
    return {
        "generation_id": generation_id,
        "generation_complete": generation_complete,
        "recovery_bearing": recovery_bearing,
        "account_hash": account_hash,
        "observed_at": observed_at,
        "windows": {
            "5h": _healthy_window("5h", remaining_5h),
            "7d": _healthy_window("7d", remaining_7d),
        },
    }


_DURABLE_COOLDOWN_ERROR_CLASSES = frozenset(
    {
        "capacity_exhausted",
        "candidate_unavailable",
        "rate_limited",
        "usage_limit_reached",
    }
)


@pytest.fixture()
def configured_error_signals():
    previous = {
        name: getattr(error_signals, name)
        for name in (
            "_get_passthrough_handled_http_error_summary",
            "_is_known_grok_build_usage_balance_exhausted_response",
            "_is_known_grok_personal_team_spending_limit_response",
            "_CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES",
            "_CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS",
            "_CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS",
            "_CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS",
        )
    }
    configure_error_signals_runtime(
        get_passthrough_handled_http_error_summary=lambda exc, status_code=None: str(exc),
        is_known_grok_build_usage_balance_exhausted_response=lambda **kwargs: False,
        is_known_grok_personal_team_spending_limit_response=lambda **kwargs: False,
        durable_cooldown_error_classes=_DURABLE_COOLDOWN_ERROR_CLASSES,
        capacity_error_tokens=frozenset(),
        rate_limit_error_tokens=frozenset({"rate_limit_exceeded"}),
    )
    yield
    for name, value in previous.items():
        setattr(error_signals, name, value)


@pytest.fixture()
def configured_runtime():
    prev = {
        name: getattr(cooldown_apply, name)
        for name in (
            "_get_candidate_cooldown_scope",
            "_get_kimi_managed_account_cooldown_key",
            "_get_grok_account_quota_lane_cooldown_key",
            "_get_request_local_cooldown_key",
            "_set_request_local_cooldown",
            "_exclude_request_local_candidate",
            "_set_codex_cooldown",
            "_set_anthropic_cooldown",
            "_write_durable_payload",
            "_codex_failure_evidence_gate",
            "_state_manager",
        )
    }
    configure_cooldown_apply_runtime(
        get_candidate_cooldown_scope=_get_codex_auto_agent_candidate_cooldown_scope,
        get_kimi_managed_account_cooldown_key=MagicMock(return_value="kimi:__managed__:default"),
        get_grok_account_quota_lane_cooldown_key=MagicMock(return_value=None),
        get_request_local_cooldown_key=MagicMock(return_value="rl:key"),
        set_request_local_cooldown=MagicMock(),
        exclude_request_local_candidate=MagicMock(),
        set_codex_cooldown=AsyncMock(),
        set_anthropic_cooldown=AsyncMock(),
        write_durable_payload=AsyncMock(),
        codex_failure_evidence_gate=MagicMock(),
        state_manager=AliasRoutingStateManager(),
    )
    yield
    for name, value in prev.items():
        setattr(cooldown_apply, name, value)


@pytest.mark.parametrize("error_code", _ACCOUNT_QUOTA_CODES)
def test_quota_codes_publish_shared_zai_account_key(error_code: int) -> None:
    plan = resolve_zai_coding_plan_quota_publication(
        error_code,
        candidate_cooldown_key=_CANDIDATE_KEY,
    )
    assert plan.applied_scope == "account"
    assert plan.memory_keys == (_ACCOUNT_KEY,)
    assert plan.durable_keys == plan.memory_keys
    assert plan.duration_seconds == CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS
    assert _CANDIDATE_KEY not in plan.memory_keys
    assert all("alibaba" not in key for key in plan.memory_keys)


@pytest.mark.parametrize("error_code", (1302, None, 9999, 1311))
def test_rate_unknown_and_model_codes_stay_candidate_scoped(error_code: object) -> None:
    plan = resolve_zai_coding_plan_quota_publication(
        error_code,
        candidate_cooldown_key=_CANDIDATE_KEY,
    )
    assert plan.applied_scope == "candidate"
    assert plan.memory_keys == (_CANDIDATE_KEY,)
    assert plan.durable_keys == (_CANDIDATE_KEY,)
    assert _ACCOUNT_KEY not in plan.memory_keys
    assert all("alibaba" not in key for key in plan.memory_keys)


def test_live_plan_publishes_only_the_zai_account_key(configured_runtime: None) -> None:
    _ = configured_runtime
    plan = _resolve_auto_agent_cooldown_publication_plan(
        request=None,
        candidate=_zai_candidate(),
        lane_key="zai_coding_plan",
        selected_cooldown_key=_CANDIDATE_KEY,
        cooldown_seconds=CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS,
        error_class=CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS,
    )
    assert plan.applied_scope == "account"
    assert plan.memory_keys == (_ACCOUNT_KEY,)
    assert plan.durable_keys == (_ACCOUNT_KEY,)
    assert _CANDIDATE_KEY not in plan.memory_keys
    assert all("alibaba" not in key for key in plan.memory_keys)


def test_live_rate_limit_plan_stays_on_the_candidate_key(
    configured_runtime: None,
    configured_error_signals: None,
) -> None:
    _ = configured_runtime, configured_error_signals
    plan = _resolve_auto_agent_cooldown_publication_plan(
        request=None,
        candidate=_zai_candidate(),
        lane_key="zai_coding_plan",
        selected_cooldown_key=_CANDIDATE_KEY,
        cooldown_seconds=60.0,
        error_class="rate_limited",
    )
    assert plan.applied_scope == "candidate"
    assert plan.memory_keys == (_CANDIDATE_KEY,)
    assert _ACCOUNT_KEY not in plan.memory_keys


@pytest.mark.parametrize("error_code", _ACCOUNT_QUOTA_CODES)
def test_provider_attributed_quota_classifies_as_account(
    error_code: int,
    configured_error_signals: None,
) -> None:
    _ = configured_error_signals
    exc = _CodingPlanError(code=error_code)
    setattr(exc, "_aawm_provider_returned", True)
    assert (
        _classify_codex_auto_agent_retryable_exhaustion(
            exc,
            candidate=_zai_candidate(),
            attempted_provider_call=True,
        )
        == CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS
    )


def test_unmarked_local_quota_is_not_account_wide(configured_error_signals: None) -> None:
    _ = configured_error_signals
    exc = _CodingPlanError(code=1308)
    assert (
        _classify_codex_auto_agent_retryable_exhaustion(
            exc,
            candidate=_zai_candidate(),
            attempted_provider_call=True,
        )
        is None
    )


def test_generic_429_without_business_code_stays_rate_limited(
    configured_error_signals: None,
) -> None:
    _ = configured_error_signals
    exc = _CodingPlanError(code=None)
    setattr(exc, "_aawm_provider_returned", True)
    assert (
        _classify_codex_auto_agent_retryable_exhaustion(
            exc,
            candidate=_zai_candidate(),
            attempted_provider_call=True,
        )
        == "rate_limited"
    )


def test_newer_complete_generation_fences_the_older_one() -> None:
    older = _generation("gen-old", 1_700_000_100.0)
    newer = _generation("gen-new", 1_700_000_200.0)
    assert (
        zai_generation_can_clear_cooldown(
            older,
            active_generation_id="gen-new",
            active_observed_at=1_700_000_200.0,
        )
        is False
    )
    assert (
        zai_generation_can_clear_cooldown(
            newer,
            active_generation_id="gen-old",
            active_observed_at=1_700_000_100.0,
        )
        is True
    )
    assert (
        zai_generation_can_clear_cooldown(
            newer,
            active_generation_id=None,
            active_observed_at=None,
        )
        is True
    )
    assert (
        zai_generation_can_clear_cooldown(
            newer,
            active_generation_id="gen-new",
            active_observed_at=1_700_000_200.0,
        )
        is True
    )


@pytest.mark.parametrize(
    "generation",
    (
        {**_generation("gen", 100.0), "generation_id": ""},
        {**_generation("gen", 100.0), "generation_id": None},
        _generation("gen", 100.0, generation_complete=False),
        _generation("gen", 100.0, recovery_bearing=False),
        _generation("gen", 100.0, account_hash=""),
        _generation("gen", 100.0, remaining_5h=0.0),
        {
            **_generation("gen", 100.0),
            "windows": {"5h": _healthy_window("5h", 10.0)},
        },
    ),
)
def test_incomplete_or_legacy_generation_cannot_clear(generation: dict[str, Any]) -> None:
    assert (
        zai_generation_can_clear_cooldown(
            generation,
            active_generation_id=None,
            active_observed_at=None,
        )
        is False
    )


def test_fractional_remaining_can_clear_and_zero_cannot() -> None:
    fractional = _generation("gen", 100.0, remaining_5h=0.01, remaining_7d=0.01)
    zero = _generation("gen", 100.0, remaining_5h=0.0, remaining_7d=10.0)
    assert (
        zai_generation_can_clear_cooldown(
            fractional,
            active_generation_id=None,
            active_observed_at=None,
        )
        is True
    )
    assert (
        zai_generation_can_clear_cooldown(
            zero,
            active_generation_id=None,
            active_observed_at=None,
        )
        is False
    )
    assert selection._zai_coding_plan_quota_exhausted(0.01) is False
    assert selection._zai_coding_plan_quota_exhausted(0.0) is True


def _clear_evidence(generation: dict[str, Any]) -> dict[str, Any]:
    windows = []
    for period, window in generation["windows"].items():
        windows.append(
            {
                "quota_period": period,
                "quota_type": "percent",
                "quota_key": f"zai_coding_plan_{period}:percent",
                "remaining_pct": window["remaining_pct"],
                "exhausted": window["exhausted"],
                "account_hash": generation["account_hash"],
                "environment": "dev",
                "client": selection._ZAI_CODING_PLAN_QUOTA_CLIENT,
                "source": selection._ZAI_CODING_PLAN_QUOTA_SOURCE,
                "status": "fresh",
                "observed_at": generation["observed_at"],
                "expected_reset_at": generation["observed_at"] + 3600.0,
                "evidence": {
                    "environment": "dev",
                    "account_hash": generation["account_hash"],
                    "customerId_sha256": generation["account_hash"],
                    "account_identity_source": selection._ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE,
                    "telemetry_status": "valid",
                    "fresh": True,
                    "complete": True,
                    "health_status": "healthy",
                },
            }
        )
    return {
        "provider": "zai_coding_plan",
        "client": selection._ZAI_CODING_PLAN_QUOTA_CLIENT,
        "source": selection._ZAI_CODING_PLAN_QUOTA_SOURCE,
        "account_hash": generation["account_hash"],
        "customerId_sha256": generation["account_hash"],
        "account_identity_source": selection._ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE,
        "environment": "dev",
        "telemetry_status": "valid",
        "fresh": True,
        "complete": True,
        "health_status": "healthy",
        "generation_id": generation["generation_id"],
        "generation_complete": generation["generation_complete"],
        "recovery_bearing": generation["recovery_bearing"],
        "observed_at": generation["observed_at"],
        "windows": windows,
    }


def _bind_clear_runtime(monkeypatch: pytest.MonkeyPatch, now: float) -> None:
    """Patch seams on the rebound host globals, not only the owner module."""

    host_globals = _clear_zai_coding_plan_account_quota_cooldown.__globals__
    monkeypatch.setattr(selection.time, "time", lambda: now)
    monkeypatch.setitem(host_globals["time"].__dict__, "time", lambda: now)
    monkeypatch.setattr(selection, "_get_codex_quota_observation_environment", lambda: "dev")
    monkeypatch.setitem(host_globals, "_get_codex_quota_observation_environment", lambda: "dev")


@pytest.mark.asyncio
async def test_clear_rejects_older_generation_after_newer_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleared = AsyncMock(return_value=True)
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state.clear_alias_family_cooldown_state",
        cleared,
    )
    now = 1_800_000_000.0
    _bind_clear_runtime(monkeypatch, now)
    older = _clear_evidence(_generation("gen-old", now - 100.0))
    newer = _clear_evidence(_generation("gen-new", now - 10.0))

    assert (
        await _clear_zai_coding_plan_account_quota_cooldown(
            older,
            active_generation_id="gen-new",
            active_observed_at=now - 10.0,
        )
        is False
    )
    cleared.assert_not_awaited()

    assert (
        await _clear_zai_coding_plan_account_quota_cooldown(
            newer,
            active_generation_id="gen-old",
            active_observed_at=now - 100.0,
        )
        is True
    )
    cleared.assert_awaited()

    cleared.reset_mock()
    assert (
        await _clear_zai_coding_plan_account_quota_cooldown(
            older,
            active_generation_id="gen-new",
            active_observed_at=now - 10.0,
        )
        is False
    )
    cleared.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_evidence_without_generation_id_does_not_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleared = AsyncMock(return_value=True)
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state.clear_alias_family_cooldown_state",
        cleared,
    )
    now = 1_800_000_000.0
    _bind_clear_runtime(monkeypatch, now)
    evidence = _clear_evidence(_generation("gen-old", now - 100.0))
    evidence["generation_id"] = None
    evidence["generation_complete"] = False
    evidence["recovery_bearing"] = False
    assert await _clear_zai_coding_plan_account_quota_cooldown(evidence) is False
    cleared.assert_not_awaited()


def _observation_row(
    *,
    generation_id: str,
    observed_at: float,
    period: str,
    remaining_pct: float,
    account_hash: str = "acct-hash",
    environment: str = "dev",
) -> dict[str, Any]:
    quota_type = "percent"
    return {
        "provider": "zai_coding_plan",
        "client": selection._ZAI_CODING_PLAN_QUOTA_CLIENT,
        "model": "",
        "account_hash": account_hash,
        "environment": environment,
        "quota_key": f"zai_coding_plan_{period}:{quota_type}",
        "quota_period": period,
        "quota_type": quota_type,
        "remaining_pct": remaining_pct,
        "observed_at": observed_at,
        "expected_reset_at": observed_at + 3600.0,
        "status": "fresh",
        "exhausted": remaining_pct <= 0.0,
        "source": selection._ZAI_CODING_PLAN_QUOTA_SOURCE,
        "evidence": {
            "environment": environment,
            "window": period,
            "quota_period": period,
            "account_hash": account_hash,
            "customerId_sha256": account_hash,
            "account_identity_source": selection._ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE,
            "telemetry_status": "valid",
            "fresh": True,
            "complete": True,
            "health_status": "healthy",
            "generation_id": generation_id,
            "generation_complete": True,
            "recovery_bearing": True,
        },
    }


@pytest.mark.asyncio
async def test_selector_does_not_clear_older_generation_after_newer_publication(
    monkeypatch: pytest.MonkeyPatch,
    _configure_selection: None,
) -> None:
    """Drive _select_codex_auto_agent_candidate with a published newer generation.

    The newer generation is published through the shipped cooldown applicator,
    which records it on the account cooldown. The selector then hydrates an
    older recovery generation. That older generation must not clear.
    """

    now = 1_800_000_000.0
    monkeypatch.setattr(selection.time, "time", lambda: now)
    manager = AliasRoutingStateManager()
    published_candidate = _zai_candidate()
    assert "quota_generation_id" not in published_candidate
    assert "quota_generation_observed_at" not in published_candidate
    # The failure path hydrates observations before it publishes. The
    # candidate itself carries no generation fields.
    monkeypatch.setattr(
        selection,
        "_get_codex_quota_observation_environment",
        lambda: "dev",
    )
    manager.record_normalized_quota_observations(
        [
            _observation_row(
                generation_id="gen-new",
                observed_at=now - 10.0,
                period="5h",
                remaining_pct=0.0,
            ),
            _observation_row(
                generation_id="gen-new",
                observed_at=now - 10.0,
                period="7d",
                remaining_pct=0.0,
            ),
        ]
    )
    configure_cooldown_state_runtime(manager=manager)
    configure_cooldown_apply_runtime(
        get_candidate_cooldown_scope=_get_codex_auto_agent_candidate_cooldown_scope,
        get_kimi_managed_account_cooldown_key=MagicMock(return_value="kimi:__managed__:default"),
        get_grok_account_quota_lane_cooldown_key=MagicMock(return_value=None),
        get_request_local_cooldown_key=MagicMock(return_value="rl:key"),
        set_request_local_cooldown=MagicMock(),
        exclude_request_local_candidate=MagicMock(),
        set_codex_cooldown=AsyncMock(),
        set_anthropic_cooldown=AsyncMock(),
        write_durable_payload=AsyncMock(),
        codex_failure_evidence_gate=MagicMock(),
        state_manager=manager,
    )
    monkeypatch.setattr(selection, "alias_routing_state", manager)
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.durable.get_aawm_alias_routing_dual_cache",
        lambda: None,
    )
    plan = _resolve_auto_agent_cooldown_publication_plan(
        request=None,
        candidate=published_candidate,
        lane_key="zai_coding_plan",
        selected_cooldown_key=_CANDIDATE_KEY,
        cooldown_seconds=CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS,
        error_class=CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS,
    )
    assert plan.memory_keys == (_ACCOUNT_KEY,)
    await execute_cooldown_publication_transaction(
        alias_family="codex",
        candidate=published_candidate,
        plan=plan,
        publish_cooldown_memory_fn=_publish_codex_cooldown_memory,
        persist_cooldown_fn=AsyncMock(),
    )
    active_id, active_observed = active_zai_account_quota_publication()
    assert active_id == "gen-new"
    assert active_observed == now - 10.0

    manager.replace_normalized_quota_observations(
        [
            _observation_row(generation_id="gen-old", observed_at=now - 100.0, period="5h", remaining_pct=40.0),
            _observation_row(generation_id="gen-old", observed_at=now - 100.0, period="7d", remaining_pct=50.0),
        ],
        provider="zai_coding_plan",
        source=selection._ZAI_CODING_PLAN_QUOTA_SOURCE,
        account_hashes=("acct-hash",),
    )
    cleared = AsyncMock(return_value=True)
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state.clear_alias_family_cooldown_state",
        cleared,
    )
    host = _select_codex_auto_agent_candidate.__globals__
    monkeypatch.setattr(selection.time, "time", lambda: now)
    monkeypatch.setitem(host, "time", selection.time)
    monkeypatch.setitem(host, "alias_routing_state", manager)
    monkeypatch.setattr(selection, "alias_routing_state", manager)
    monkeypatch.setitem(host, "_get_codex_quota_observation_environment", lambda: "dev")
    monkeypatch.setitem(
        host,
        "_lookup_active_snapshot_canonical_alias",
        lambda model, *, request=None: "basic" if model == "basic" else None,
    )
    monkeypatch.setitem(host, "_extract_client_product_label", lambda request, body: None)
    monkeypatch.setitem(host, "_resolve_codex_session_key", lambda request, body, *, alias_model: None)
    monkeypatch.setitem(host, "_has_continuation_state", lambda value: False)
    monkeypatch.setitem(host, "_has_account_bound_state", lambda value: False)
    monkeypatch.setitem(host, "_get_codex_session_affinity", AsyncMock(return_value=None))
    _ = _configure_selection

    async def _no_hydrate() -> None:
        return None

    monkeypatch.setitem(host, "_hydrate_zai_coding_plan_quota_observations", _no_hydrate)
    candidates = (
        {
            "provider": "zai_coding_plan",
            "model": "zai_coding_plan/glm-5.3",
            "route_family": _ROUTE_FAMILY,
            "last_resort": False,
        },
    )
    enumeration = SelectionEnumeration(candidates=candidates, commit_token=None)
    monkeypatch.setitem(
        host,
        "_resolve_aawm_alias_selection_enumeration",
        lambda request, canonical_alias, *, ingress, client_product_label=None: enumeration,
    )

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        codex_oauth as codex_oauth_mod,
    )

    async def _inventory_unavailable(request):
        raise codex_oauth_mod.CodexOAuthInventoryError("unused")

    monkeypatch.setattr(
        codex_oauth_mod,
        "_load_request_codex_oauth_inventory",
        _inventory_unavailable,
    )
    monkeypatch.setattr(
        codex_oauth_mod,
        "_get_codex_oauth_affinity_continuation_state",
        lambda *args, **kwargs: codex_oauth_mod.CodexOAuthAffinityContinuation(
            declared=False,
            invalid=False,
            token_digest=None,
            model="",
            session_identity=None,
        ),
    )
    scope_http = {
        "type": "http",
        "method": "POST",
        "path": "/v1/responses",
        "headers": [],
        "query_string": b"",
    }
    from fastapi import Request

    await _select_codex_auto_agent_candidate(
        request=Request(scope_http),
        request_body={"model": "basic"},
    )
    cleared.assert_not_awaited()

    manager.replace_normalized_quota_observations(
        [
            _observation_row(generation_id="gen-newer", observed_at=now - 1.0, period="5h", remaining_pct=40.0),
            _observation_row(generation_id="gen-newer", observed_at=now - 1.0, period="7d", remaining_pct=50.0),
        ],
        provider="zai_coding_plan",
        source=selection._ZAI_CODING_PLAN_QUOTA_SOURCE,
        account_hashes=("acct-hash",),
    )
    await _select_codex_auto_agent_candidate(
        request=Request(scope_http),
        request_body={"model": "basic"},
    )
    cleared.assert_awaited()


def test_generation_stamp_lives_on_the_publication_transaction() -> None:
    """The retry loop publishes through the transaction, not the applicator."""

    applicator = inspect.getsource(cooldown_apply._apply_codex_failure_evidence_cooldown)
    transaction = inspect.getsource(execute_cooldown_publication_transaction)
    assert "record_zai_account_quota_publication" not in applicator
    assert "stamp_zai_account_quota_publication_for_plan" in transaction


def test_telemetry_agrees_only_when_published_state_matches_the_plan() -> None:
    plan = resolve_zai_coding_plan_quota_publication(
        1310,
        candidate_cooldown_key=_CANDIDATE_KEY,
    )
    agreed = publish_zai_account_cooldown_telemetry(
        plan,
        published_keys=plan.memory_keys,
        published_scope=plan.applied_scope,
    )
    assert agreed["agrees"] is True
    assert agreed["memory_keys"] == (_ACCOUNT_KEY,)
    assert agreed["applied_scope"] == "account"
    disagreed = publish_zai_account_cooldown_telemetry(
        plan,
        published_keys=plan.memory_keys,
        published_scope="candidate",
    )
    assert disagreed["agrees"] is False
