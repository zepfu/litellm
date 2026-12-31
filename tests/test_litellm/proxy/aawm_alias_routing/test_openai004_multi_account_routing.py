from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Request
from starlette.responses import Response, StreamingResponse

from litellm.proxy._types import ProxyException
from litellm.proxy.pass_through_endpoints import (
    llm_passthrough_endpoints as lpe,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    anthropic_adapter_calls,
    codex_candidate_calls,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    audit_build,
    audit_persist,
    attempt_records,
    candidate_loop,
    codex_oauth,
    cooldown_state,
    error_signals,
    selection,
    session_affinity,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import rollup
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_compiler import (
    compile_yaml,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.interfaces import (
    AliasRouteServices,
    CooldownPublicationPlan,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_NATIVE_PROVIDER,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
    SelectionEnumeration,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import snapshot_select
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
    AliasRoutingStateManager,
    alias_routing_state,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    ResponsesStreamPreCommitFailure,
)
from litellm.secret_managers import codex_oauth_inventory
from litellm.secret_managers.codex_oauth_inventory import (
    CodexOAuthCredentialRecord,
    CodexOAuthInventory,
    CodexOAuthRoutingPolicy,
)
from litellm.utils import get_utc_datetime


def _request(*, authorization: str | None = None) -> Request:
    headers: list[tuple[bytes, bytes]] = []
    if authorization is not None:
        headers.append((b"authorization", authorization.encode()))
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/responses",
            "raw_path": b"/v1/responses",
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )


_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS = (
    "LITELLM_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS"
)


class _DirectCodexUsageLimitError(Exception):
    def __init__(
        self,
        *,
        upstream_headers: dict[str, Any] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        self.upstream_headers = upstream_headers or {}
        self.detail = detail or {}


def _token_invalidated_error() -> HTTPException:
    exc = HTTPException(
        status_code=401,
        detail={
            "error": {
                "message": "The access token has been invalidated.",
                "type": "invalid_request_error",
                "code": "token_invalidated",
            }
        },
    )
    setattr(exc, "_aawm_provider_returned", True)
    return exc


_OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE = (
    "Item with id 'rs_abc123' not found. "
    "Items are not persisted when store is set to false. "
    "Try again with store set to true."
)
_OPENAI_RESPONSES_UNPERSISTED_ITEM_NO_SUGGESTION_MESSAGE = (
    "Item with id 'rs_abc123' not found. "
    "Items are not persisted when store is set to false."
)
_OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE = (
    "Item with id 'rs_abc123' not found. "
    "Items are not persisted when `store` is set to false. "
    "Try again with `store` set to true, or remove this item from your input."
)


def _unpersisted_item_not_found_error(
    *,
    message: str = _OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE,
    status_code: int = 400,
) -> ProxyException:
    exc = ProxyException(
        message=message,
        type="invalid_request_error",
        param=None,
        code=status_code,
        openai_code="invalid_request_error",
    )
    exc.status_code = status_code
    exc.detail = {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "code": "invalid_request_error",
        }
    }
    return exc


def _adapter_wrapped_unpersisted_item_not_found_error(
    *,
    message: str = _OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE,
    status_code: int = 404,
    error_type: str = "invalid_request_error",
    detail: str | None = None,
) -> ProxyException:
    if detail is None:
        detail = json.dumps(
            {
                "error": {
                    "message": message,
                    "type": error_type,
                }
            }
        )
    exc = ProxyException(
        message=detail,
        type="None",
        param="None",
        code=status_code,
    )
    exc.detail = detail
    return exc


def _opaque_unpersisted_item_not_found_error(detail: bytes) -> ProxyException:
    message = detail.decode()
    valid_error = _adapter_wrapped_unpersisted_item_not_found_error(detail=message)
    valid_error.detail = detail
    return valid_error


def _stream_token_invalidated_error() -> HTTPException:
    return ResponsesStreamPreCommitFailure(
        error_class="token_invalidated",
        classification="token_invalidated",
        retryable=False,
        error_code="token_invalidated",
        error_type="invalid_request_error",
        status_code=401,
        message="The access token has been invalidated.",
    ).as_http_exception()


def _stream_unpersisted_item_not_found_error() -> HTTPException:
    return ResponsesStreamPreCommitFailure(
        error_class="openai_responses_unpersisted_item_not_found",
        classification="openai_responses_unpersisted_item_not_found",
        retryable=False,
        error_code="invalid_request_error",
        error_type="invalid_request_error",
        status_code=404,
        message=_OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE,
    ).as_http_exception()


def _record(
    label: str,
    account_hash: str,
    priority: int,
    declaration_order: int,
) -> CodexOAuthCredentialRecord:
    return CodexOAuthCredentialRecord(
        label=label,
        auth_path=Path(f"/private/{label}.json"),
        lock_path=Path(f"/private/{label}.lock"),
        priority=priority,
        weight=1.0,
        enabled=True,
        models=("*",),
        expected_account_hash=account_hash,
        declaration_order=declaration_order,
    )


def _inventory() -> CodexOAuthInventory:
    return CodexOAuthInventory(
        records=(
            _record("account1", "hash-account-1", 10, 0),
            _record("account2", "hash-account-2", 20, 1),
        )
    )


def _interchangeable_inventory() -> CodexOAuthInventory:
    return CodexOAuthInventory(
        records=_inventory().records,
        routing=CodexOAuthRoutingPolicy(
            credential_affinity="interchangeable",
            strategy="priority",
        ),
    )


def _candidate() -> dict[str, Any]:
    return {
        "provider": CODEX_AUTO_AGENT_NATIVE_PROVIDER,
        "model": "gpt-5.3-codex",
        "route_family": "codex_responses",
        "last_resort": False,
        "selection_priority": 100,
    }


def _quota_observation(
    *,
    account_hash: str,
    observed_at: datetime,
    reset_at: datetime,
    quota_period: str,
    window_minutes: int,
    exhausted: bool,
    remaining_pct: float | None = None,
    model: str = "gpt-5.3-codex",
    quota_key: str | None = None,
) -> dict[str, Any]:
    if remaining_pct is None:
        remaining_pct = 0.0 if exhausted else 50.0
    return {
        "provider": CODEX_AUTO_AGENT_NATIVE_PROVIDER,
        "model": model,
        "account_hash": account_hash,
        "environment": "test",
        "quota_key": quota_key or f"{account_hash}:{quota_period}",
        "quota_type": "tokens",
        "limit_scope": (
            "primary" if quota_period == "five_hour" else "secondary"
        ),
        "quota_period": quota_period,
        "window_minutes": window_minutes,
        "remaining_pct": remaining_pct,
        "observed_at": observed_at,
        "expected_reset_at": reset_at,
        "status": "fresh",
        "exhausted": exhausted,
        "source": "codex_native_quota_poll",
    }


def _masked_account_display(label: str) -> str:
    return f"{label[0]}*@litellm.invalid"


async def _healthy_auth(
    _request: Request,
    record: CodexOAuthCredentialRecord,
) -> codex_oauth.CodexOAuthRequestAuth:
    return codex_oauth.CodexOAuthRequestAuth(
        account_label=record.label,
        account_hash=record.expected_account_hash,
        lane_key=codex_oauth._codex_oauth_account_lane_key(
            account_label=record.label,
            account_hash=record.expected_account_hash,
        ),
        headers={
            "Authorization": f"Bearer token-{record.label}",
            "chatgpt-account-id": f"id-{record.label}",
        },
        account_display=_masked_account_display(record.label),
    )


def _patch_selector_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    affinity: dict[str, Any] | None = None,
    continuation: bool = False,
) -> None:
    enumeration = SelectionEnumeration(
        candidates=(_candidate(),),
        commit_token=None,
    )

    async def _zero_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    async def _affinity(_session_key: str | None) -> dict[str, Any] | None:
        return affinity

    monkeypatch.setattr(
        lpe,
        "_lookup_active_snapshot_canonical_alias",
        lambda _model, *, request=None: "basic",
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_aawm_alias_selection_enumeration",
        lambda request, alias, *, ingress, client_product_label=None: (
            enumeration
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_select_snapshot_candidates",
        lambda alias, *, ingress, client_product_label, request,
        include_out_of_schedule: list(enumeration.candidates),
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_active_cooldown_state",
        _zero_cooldown,
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_session_affinity",
        _affinity,
    )
    monkeypatch.setattr(
        lpe,
        "_extract_client_product_label",
        lambda request, body: None,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_session_key",
        lambda request, body, *, alias_model: "session-1",
    )
    monkeypatch.setattr(
        lpe,
        "_has_continuation_state",
        lambda body: continuation,
    )


@pytest.fixture(autouse=True)
def _reset_alias_state() -> None:
    alias_routing_state.reset_for_tests()
    yield
    alias_routing_state.reset_for_tests()


def test_account_specific_quota_resolution_preserves_unfiltered_ambiguity() -> None:
    manager = AliasRoutingStateManager()
    now = datetime.now(timezone.utc)
    manager.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=False,
            ),
        ]
    )

    assert (
        manager.resolve_normalized_quota_observation(
            provider=CODEX_AUTO_AGENT_NATIVE_PROVIDER,
            model="gpt-5.3-codex",
        )
        is None
    )
    account2 = manager.resolve_normalized_quota_observation(
        provider=CODEX_AUTO_AGENT_NATIVE_PROVIDER,
        model="gpt-5.3-codex",
        account_hash="hash-account-2",
    )
    assert account2 is not None
    assert account2["account_hash"] == "hash-account-2"
    assert account2["remaining_pct"] == 50.0


@pytest.mark.asyncio
async def test_selection_is_deterministic_and_both_exhausted_is_structured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = _inventory()
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        lambda: inventory,
    )
    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _healthy_auth,
    )
    _patch_selector_runtime(monkeypatch)
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now - timedelta(hours=1),
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=True,
            ),
        ]
    )

    selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )
    assert selected["candidate"]["codex_oauth_account_label"] == "account2"
    assert selected["candidate"]["codex_oauth_account_hash"] == (
        "hash-account-2"
    )
    assert selected["lane_key"] == (
        "codex-oauth:account2:hash-account-2"
    )
    assert selected["failover_ordinal"] == 0

    alias_routing_state.reset_for_tests()
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=True,
            ),
        ]
    )

    with pytest.raises(HTTPException) as exc_info:
        await lpe._select_codex_auto_agent_candidate(
            request=_request(),
            request_body={"model": "basic"},
        )
    assert exc_info.value.status_code == 429
    detail = exc_info.value.detail
    assert {item["account_label"] for item in detail["candidates"]} == {
        "account1",
        "account2",
    }
    assert detail["terminal_reset"]["reason"] == (
        "codex_oauth_quota_exhausted"
    )
    terminal_accounts = detail["terminal_reset"]["accounts"]
    assert {
        account["account_hash"] for account in terminal_accounts
    } == {"hash-account-1", "hash-account-2"}
    assert all(
        account["exhausted_windows"][0]["reset_at"]
        for account in terminal_accounts
    )


@pytest.mark.asyncio
async def test_continuation_affinity_pins_account_and_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = _inventory()
    pinned = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": (
            "codex-oauth:account1:hash-account-1"
        ),
    }
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        lambda: inventory,
    )
    loaded_labels: list[str] = []

    async def _load(
        _request: Request,
        record: CodexOAuthCredentialRecord,
    ) -> codex_oauth.CodexOAuthRequestAuth:
        loaded_labels.append(record.label)
        raise HTTPException(status_code=401, detail="unavailable")

    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _load,
    )
    _patch_selector_runtime(
        monkeypatch,
        affinity=pinned,
        continuation=True,
    )

    with pytest.raises(HTTPException) as exc_info:
        await lpe._select_codex_auto_agent_candidate(
            request=_request(),
            request_body={
                "model": "basic",
                "previous_response_id": "resp_123",
            },
        )
    detail = exc_info.value.detail
    assert exc_info.value.status_code == 429
    assert loaded_labels == ["account1"]
    assert detail["candidate"]["account_label"] == "account1"
    assert detail["redispatch_required"] is True
    assert detail["error"]["code"] == (
        "aawm_codex_auto_agent_redispatch_required"
    )
    assert detail["failure_phase"] == "account_bound_owner_unavailable"
    assert detail["attempted_provider_call"] is False


def _patch_candidate_loop_host(
    monkeypatch: pytest.MonkeyPatch, *, provider_rejection: bool = False
) -> None:
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: False,
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_native_grok_continuation_transient_max_attempts",
        lambda: 1,
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: dict(kwargs["prepared_request_body"]),
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: {"litellm_metadata": {}},
    )
    monkeypatch.setattr(
        lpe,
        "_is_auto_agent_alias_in_flight_cooldown_http_exception",
        lambda exc: False,
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_get_safe_kimi_code_probe_failure_metadata",
        lambda exc, *, candidate: None,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_kimi_code_auto_agent_probe_failure",
        lambda metadata: None,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: "capacity_exhausted",
    )
    monkeypatch.setattr(
        lpe,
        "_is_codex_auto_agent_grok_account_quota_exhaustion",
        lambda exc, *, candidate: False,
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_cooldown_seconds",
        lambda exc, *, candidate: 0.0,
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **kwargs: None,
    )

    def _update_attempt(**kwargs: Any) -> set[str]:
        kwargs["attempt_record"].update(
            {
                "status": "cooldown_set",
                "error_class": kwargs["error_class"],
                "failure_phase": "provider_attempt",
                "attempted_provider_call": True,
            }
        )
        return {"capacity_exhausted"}

    if not provider_rejection:
        monkeypatch.setattr(
            lpe,
            "_update_codex_auto_agent_retryable_attempt_record",
            _update_attempt,
        )
    monkeypatch.setattr(
        lpe,
        "_is_codex_auto_agent_native_grok_continuation_transient_retry_eligible",
        lambda **kwargs: False,
    )
    monkeypatch.setattr(
        lpe,
        "_is_codex_auto_agent_native_grok_4_5_candidate",
        lambda candidate: False,
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_auto_agent_native_grok_continuation_transient_retry",
        lambda **kwargs: (False, None, None),
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_source_error_summary",
        lambda exc, *, status_code=None: "capacity exhausted",
    )
    if not provider_rejection:
        monkeypatch.setattr(
            lpe,
            "_extract_adapter_exception_status_code",
            lambda exc: 429,
        )

    async def _no_publication(**kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        lpe,
        "execute_cooldown_publication_transaction",
        _no_publication,
    )


def _loop_services(
    *,
    select_candidate: Any,
    perform_candidate: Any,
    raise_redispatch: Any = None,
    cooldown_scope: str = "account",
) -> AliasRouteServices:
    def _resolve_publication(**kwargs: Any) -> CooldownPublicationPlan:
        return CooldownPublicationPlan(
            duration_seconds=0.0,
            applied_scope=cooldown_scope,
        )

    async def _persist(**kwargs: Any) -> None:
        return None

    async def _set_affinity(
        session_key: str | None,
        candidate: dict[str, Any],
    ) -> None:
        return None

    return AliasRouteServices(
        select_candidate_fn=select_candidate,
        perform_candidate_request_fn=perform_candidate,
        resolve_cooldown_publication_fn=_resolve_publication,
        publish_cooldown_memory_fn=lambda **kwargs: None,
        persist_cooldown_fn=_persist,
        set_session_affinity_fn=_set_affinity,
        add_alias_metadata_fn=lambda body, **kwargs: {
            **dict(body),
            "litellm_metadata": {
                "aawm_alias_routing_audit_events": [],
                "codex_auto_agent_attempts": list(kwargs.get("attempts") or []),
            },
        },
        raise_redispatch_fn=(
            raise_redispatch
            if raise_redispatch is not None
            else lambda **kwargs: pytest.fail(
                "unexpected continuation redispatch"
            )
        ),
    )


def _account_selection(
    account_label: str,
    account_hash: str,
    *,
    failover_ordinal: int,
    credential_affinity: str | None = None,
) -> dict[str, Any]:
    lane = f"codex-oauth:{account_label}:{account_hash}"
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": account_label,
        "codex_oauth_account_hash": account_hash,
        "codex_oauth_lane_key": lane,
        "codex_oauth_account_display": _masked_account_display(account_label),
    }
    if credential_affinity is not None:
        candidate["codex_oauth_credential_affinity"] = credential_affinity
    return {
        "candidate": candidate,
        "lane_key": lane,
        "cooldown_key": f"openai:gpt-5.3-codex:{lane}",
        "selection_reason": (
            "codex_oauth_account_failover"
            if failover_ordinal
            else "first_available"
        ),
        "failover_ordinal": failover_ordinal,
        "session_key": None,
        "skipped": [],
    }


async def _zero_cooldown(_key: str) -> tuple[float, str]:
    return 0.0, "local_fallback"


@pytest.mark.asyncio
async def test_candidate_loop_persists_fresh_deterministic_candidate_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    manager = AliasRoutingStateManager()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", manager)
    request = _request()
    candidate = {
        "provider": "cursor_agent",
        "model": "cursor-work",
        "route_family": "cursor_agent_responses_adapter",
        "last_resort": False,
    }
    selected = {
        "candidate": candidate,
        "lane_key": "cursor-agent",
        "cooldown_key": "cursor_agent:cursor-work:cursor-agent",
        "selection_reason": "first_available",
        "request_mode": "fresh",
        "has_account_bound_state": False,
        "in_flight_session": False,
        "session_key": None,
        "skipped": [],
    }

    class _DeterministicCandidateError(Exception):
        code = "aawm_codex_auto_agent_candidate_ineligible"
        candidate_status = "ineligible"
        ineligibility_reason = "unsupported"
        attempted_provider_call = True

    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: "candidate_unavailable",
    )

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return dict(selected)

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        raise _DeterministicCandidateError("unsupported candidate")

    with pytest.raises(HTTPException):
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    marker = manager.codex.get_candidate_semantic_ineligibility_memory(
        selected["cooldown_key"]
    )
    assert marker is not None
    assert marker["reason"] == "unsupported"
    outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    assert outcome["attempts"][0][
        "candidate_semantic_ineligibility_state_source"
    ] == "memory"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "route_family", "expect_marker"),
    [
        pytest.param(
            "cursor_agent",
            "cursor_agent_responses_adapter",
            True,
            id="cursor-compatibility",
        ),
        pytest.param(
            "openrouter",
            "codex_openrouter_completion_adapter",
            True,
            id="provider-neutral",
        ),
        pytest.param(
            "openai",
            "anthropic_openai_responses_adapter",
            False,
            id="anthropic-route-excluded",
        ),
    ],
)
@pytest.mark.parametrize(
    "error_class",
    ["upstream_timeout", "upstream_transient_internal"],
)
async def test_candidate_loop_persists_fresh_provider_transient_marker(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    route_family: str,
    expect_marker: bool,
    error_class: str,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    manager = AliasRoutingStateManager()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", manager)
    request = _request()
    candidate = {
        "provider": provider,
        "model": "cursor-work",
        "route_family": route_family,
        "last_resort": False,
    }
    selected = {
        "candidate": candidate,
        "lane_key": "cursor-agent",
        "cooldown_key": "cursor_agent:cursor-work:cursor-agent",
        "selection_reason": "first_available",
        "request_mode": "fresh",
        "has_account_bound_state": False,
        "in_flight_session": False,
        "session_key": None,
        "skipped": [],
    }

    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: error_class,
    )

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return dict(selected)

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        raise RuntimeError("timed out")

    with pytest.raises(HTTPException):
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
                cooldown_scope="request_local",
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    marker = manager.codex.get_candidate_semantic_ineligibility_memory(
        selected["cooldown_key"]
    )
    if expect_marker:
        assert marker is not None
        assert marker["reason"] == error_class
        assert marker["remaining_seconds"] > 0
    else:
        assert marker is None
    outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    attempt = outcome["attempts"][0]
    assert attempt["cooldown_scope"] == "request_local"
    assert attempt["cooldown_scope"] != "candidate"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "has_continuation_state",
    [
        pytest.param(True, id="continuation-state"),
        pytest.param(False, id="previous-response-id-only"),
    ],
)
async def test_candidate_loop_persists_cursor_transient_marker_for_non_fresh_request(
    monkeypatch: pytest.MonkeyPatch,
    has_continuation_state: bool,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: has_continuation_state,
    )
    manager = AliasRoutingStateManager()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", manager)
    request = _request()
    candidate = {
        "provider": "cursor_agent",
        "model": "cursor-work",
        "route_family": "cursor_agent_responses_adapter",
        "last_resort": False,
    }
    selected = {
        "candidate": candidate,
        "lane_key": "cursor-agent",
        "cooldown_key": "cursor_agent:cursor-work:cursor-agent",
        "selection_reason": "continuation",
        "request_mode": "continuation",
        "has_account_bound_state": False,
        "in_flight_session": False,
        "session_key": None,
        "skipped": [],
    }

    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: "upstream_transient_internal",
    )
    provider_attempts: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return dict(selected)

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        provider_attempts.append(candidate["provider"])
        raise RuntimeError("timed out")

    with pytest.raises(HTTPException):
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
                cooldown_scope="request_local",
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work", "previous_response_id": "resp-1"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    marker = manager.codex.get_candidate_semantic_ineligibility_memory(
        selected["cooldown_key"]
    )
    assert marker is not None
    assert marker["reason"] == "upstream_transient_internal"
    assert provider_attempts
    assert all(provider == "cursor_agent" for provider in provider_attempts)


@pytest.mark.asyncio
async def test_candidate_loop_emits_generic_redispatch_before_reraise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_pre_attempt_terminal_event",
        lambda **kwargs: events.append(kwargs),
    )
    redispatch_error = RuntimeError("fresh dispatch required")
    redispatch_error.redispatch_required = True  # type: ignore[attr-defined]
    redispatch_error.status_code = 409  # type: ignore[attr-defined]
    redispatch_error.error_code = (  # type: ignore[attr-defined]
        "aawm_codex_auto_agent_redispatch_required"
    )
    redispatch_error.error_type = "conflict"  # type: ignore[attr-defined]
    redispatch_error.failure_phase = "selection"  # type: ignore[attr-defined]

    async def _select(**kwargs: Any) -> dict[str, Any]:
        raise redispatch_error

    with pytest.raises(RuntimeError) as exc_info:
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=AsyncMock(),
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert exc_info.value is redispatch_error
    assert len(events) == 1
    assert events[0]["redispatch_required"] is True
    assert events[0]["event_type"] == "redispatch_required"
    assert events[0]["error_status_code"] == 409
    assert events[0]["attempts"] == []
    assert request.state.aawm_terminal_error_emitted is True


@pytest.mark.asyncio
async def test_candidate_loop_logs_structured_redispatch_once_across_emit_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    logger_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        audit_persist.verbose_proxy_logger,
        "error",
        lambda *args, **kwargs: logger_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda *args, **kwargs: None,
    )
    redispatch_error = RuntimeError("fresh dispatch required")
    redispatch_error.redispatch_required = True  # type: ignore[attr-defined]
    redispatch_error.status_code = 409  # type: ignore[attr-defined]
    redispatch_error.error_code = (  # type: ignore[attr-defined]
        "aawm_codex_auto_agent_redispatch_required"
    )
    redispatch_error.failure_phase = "selection"  # type: ignore[attr-defined]

    async def _select(**kwargs: Any) -> dict[str, Any]:
        raise redispatch_error

    with pytest.raises(RuntimeError) as exc_info:
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=AsyncMock(),
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert exc_info.value is redispatch_error
    default_warning_event = audit_build._build_auto_agent_alias_audit_event(
        alias_family="codex_auto_agent",
        alias_model="work",
        request=request,
        request_body={"model": "work"},
        selection={},
        candidate={},
        event_type="redispatch_required",
        candidate_status="redispatch_required",
        error_status_code=409,
        error_code="aawm_codex_auto_agent_redispatch_required",
        failure_class="redispatch_required",
        redispatch_required=True,
    )
    assert default_warning_event[
        "_aawm_terminal_error_already_emitted"
    ] is True
    audit_persist._emit_auto_agent_alias_route_default_warning(
        default_warning_event
    )
    audit_persist._emit_aawm_terminal_error(
        {
            "event_type": "redispatch_required",
            "error_status_code": 409,
            "error_code": "aawm_session_owner_redispatch_required",
            "redispatch_required": True,
        },
        marker=request.state,
    )

    terminal_calls = [
        call
        for call in logger_calls
        if call[0] and call[0][0] == "AAWM_TERMINAL_ERROR: %s"
    ]
    assert len(terminal_calls) == 1


@pytest.mark.asyncio
async def test_candidate_loop_preserves_redispatch_when_terminal_emission_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    redispatch_error = RuntimeError("fresh dispatch required")
    redispatch_error.redispatch_required = True  # type: ignore[attr-defined]
    redispatch_error.status_code = 409  # type: ignore[attr-defined]
    redispatch_error.error_code = (  # type: ignore[attr-defined]
        "aawm_codex_auto_agent_redispatch_required"
    )

    async def _select(**kwargs: Any) -> dict[str, Any]:
        raise redispatch_error

    def _fail_terminal_emission(**kwargs: Any) -> None:
        raise RuntimeError("terminal observability unavailable")

    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_pre_attempt_terminal_event",
        _fail_terminal_emission,
    )

    with pytest.raises(RuntimeError) as exc_info:
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=AsyncMock(),
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert exc_info.value is redispatch_error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_code",
    [
        "aawm_codex_auto_agent_in_flight_provider_cooling_down",
        "aawm_anthropic_auto_agent_in_flight_provider_cooling_down",
    ],
)
async def test_candidate_loop_emits_both_in_flight_redispatch_codes(
    monkeypatch: pytest.MonkeyPatch,
    error_code: str,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_pre_attempt_terminal_event",
        lambda **kwargs: events.append(kwargs),
    )
    exc = HTTPException(
        status_code=429,
        detail={
            "error": {
                "code": error_code,
                "type": "rate_limit_error",
            }
        },
    )

    async def _select(**kwargs: Any) -> dict[str, Any]:
        raise exc

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=AsyncMock(),
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert exc_info.value is exc
    assert len(events) == 1
    assert events[0]["event_type"] == "in_flight_pinned_session_cooldown"
    assert events[0]["candidate_status"] == "pinned_session_cooldown"
    assert events[0]["error_code"] == error_code
    assert events[0]["failure_class"] == "in_flight_pinned_session_cooldown"
    assert request.state.aawm_terminal_error_emitted is True


@pytest.mark.asyncio
async def test_candidate_loop_wraps_provider_call_with_session_owner_renewal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    wrapper_calls: list[tuple[Any, Any]] = []
    provider_calls = 0

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        nonlocal provider_calls
        provider_calls += 1
        return Response(content=b"wrapped", status_code=200)

    async def _renew(lease: Any, operation: Any) -> Response:
        wrapper_calls.append((lease, operation))
        return await operation()

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    monkeypatch.setattr(
        session_affinity,
        "run_with_session_owner_lease_renewal",
        _renew,
    )
    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.status_code == 200
    assert provider_calls == 1
    assert len(wrapper_calls) == 1
    assert wrapper_calls[0][0] is not None
    assert callable(wrapper_calls[0][1])


@pytest.mark.asyncio
async def test_candidate_loop_renewal_loss_redispatches_after_provider_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    provider_calls = 0
    wrapper_calls = 0

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        nonlocal provider_calls
        provider_calls += 1
        return Response(content=b"provider-returned", status_code=200)

    async def _renew(lease: Any, operation: Any) -> Response:
        nonlocal wrapper_calls
        wrapper_calls += 1
        await operation()
        raise session_affinity.SessionOwnerLeaseRenewalError(
            session_identity=None,
            reason="reservation token lost",
        )

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    monkeypatch.setattr(
        session_affinity,
        "run_with_session_owner_lease_renewal",
        _renew,
    )
    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert provider_calls == 1
    assert wrapper_calls == 1
    assert exc_info.value.status_code == 409
    detail = exc_info.value.detail
    assert detail["redispatch_required"] is True
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "session_owner_reservation_renewal"
    assert detail["attempted_provider_call"] is True


@pytest.mark.asyncio
async def test_candidate_loop_exhausts_all_accounts_before_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    selected_labels: list[str] = []
    performed_labels: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        context = getattr(
            request.state,
            "aawm_codex_oauth_request_local_failover_context",
            None,
        )
        attempted = set(
            (context or {}).get("attempted_account_hashes") or ()
        )
        for ordinal, account in enumerate(("account1", "account2", "account3")):
            account_hash = f"hash-{account}"
            if account_hash in attempted:
                continue
            selected_labels.append(account)
            return _account_selection(
                account,
                account_hash,
                failover_ordinal=ordinal,
            )
        raise HTTPException(status_code=429, detail="all accounts exhausted")

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        performed_labels.append(candidate["codex_oauth_account_label"])
        raise RuntimeError("account capacity exhausted")

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key=(
                "codex_auto_agent_skipped_candidates"
            ),
            no_candidate_detail="no candidate",
            log_label="Codex",
        )
    assert exc_info.value.status_code == 429
    assert selected_labels == ["account1", "account2", "account3"]
    assert performed_labels == [
        "account1",
        "account1",
        "account2",
        "account3",
    ]
    request_identity = attempt_records._resolve_auto_agent_alias_request_identity(
        request
    )
    assert request_identity
    request_outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    assert request_outcome["outcome"] == "failed"
    assert request_outcome["request_identity"] == request_identity
    captured_attempts = list(request_outcome.get("attempts") or [])
    assert [item["account_label"] for item in captured_attempts] == [
        "account1",
        "account1",
        "account2",
        "account3",
    ]
    assert "request_outcome" not in captured_attempts[0]
    assert [item["request_outcome"] for item in captured_attempts[1:]] == [
        "pending_failover",
        "pending_failover",
        "failed",
    ]
    context = request.state.aawm_codex_oauth_request_local_failover_context
    assert context["attempted_account_hashes"] == [
        "hash-account1",
        "hash-account2",
        "hash-account3",
    ]
    assert len(context["prior_account_outcomes"]) == 3
    terminal_event = {
        "event_type": "no_candidate_available",
        "request_outcome": "failed",
        "request_identity": request_identity,
        "candidates": captured_attempts,
        "failure_class": "capacity_exhausted",
    }
    assert rollup._auto_agent_alias_route_rollup_status(terminal_event) == "Exhausted"


@pytest.mark.asyncio
async def test_candidate_loop_tracks_account_failover_per_candidate_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    planned_attempts = [
        ("codex-auto-review", "account1", "hash-account-1", 0),
        ("codex-auto-review", "account2", "hash-account-2", 1),
        ("gpt-5.6-sol", "account1", "hash-account-1", 0),
    ]
    selected_attempts: list[tuple[str, str]] = []
    performed_attempts: list[tuple[str, str]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        model, account_label, account_hash, failover_ordinal = planned_attempts[
            len(selected_attempts)
        ]
        selected_attempts.append((model, account_label))
        selection_state = _account_selection(
            account_label,
            account_hash,
            failover_ordinal=failover_ordinal,
        )
        selection_state["candidate"]["model"] = model
        selection_state["cooldown_key"] = (
            f"openai:{model}:{selection_state['lane_key']}"
        )
        return selection_state

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        attempt = (
            candidate["model"],
            candidate["codex_oauth_account_label"],
        )
        performed_attempts.append(attempt)
        if len(performed_attempts) < len(planned_attempts) + 1:
            raise RuntimeError("account capacity exhausted")
        return Response(content=b"recovered", status_code=200)

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="codex-auto-review",
        request=request,
        prepared_request_body={"model": "codex-auto-review"},
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key=(
            "codex_auto_agent_skipped_candidates"
        ),
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.status_code == 200
    assert selected_attempts == [
        ("codex-auto-review", "account1"),
        ("codex-auto-review", "account2"),
        ("gpt-5.6-sol", "account1"),
    ]
    assert performed_attempts == [
        ("codex-auto-review", "account1"),
        ("codex-auto-review", "account1"),
        ("codex-auto-review", "account2"),
        ("gpt-5.6-sol", "account1"),
    ]


@pytest.mark.asyncio
async def test_candidate_loop_continuation_usage_limit_fails_over_interchangeable_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: True,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: "usage_limit_reached",
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_cooldown_seconds",
        lambda exc, *, candidate: 30.0,
    )
    request = _request()
    selected_labels: list[str] = []
    performed_labels: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        context = getattr(
            request.state,
            "aawm_codex_oauth_request_local_failover_context",
            None,
        )
        account = "account2" if context is not None else "account1"
        selected_labels.append(account)
        return _account_selection(
            account,
            f"hash-{account}",
            failover_ordinal=1 if context is not None else 0,
            credential_affinity="interchangeable",
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        account = candidate["codex_oauth_account_label"]
        performed_labels.append(account)
        if account == "account1":
            raise RuntimeError("usage limit reached")
        return Response(content=b"recovered", status_code=200)

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic", "input": [{"role": "user"}]},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.status_code == 200
    assert selected_labels == ["account1", "account2"]
    assert performed_labels == ["account1", "account2"]
    request_identity = attempt_records._resolve_auto_agent_alias_request_identity(
        request
    )
    assert request_identity
    request_outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    assert request_outcome["outcome"] == "recovered"
    assert request_outcome["request_identity"] == request_identity
    captured_attempts = list(request_outcome.get("attempts") or [])
    assert [item["account_label"] for item in captured_attempts] == [
        "account1",
        "account2",
    ]
    assert captured_attempts[0]["error_class"] == "usage_limit_reached"
    assert captured_attempts[0]["request_outcome"] == "pending_failover"
    assert captured_attempts[1]["status"] == "recovered"
    assert captured_attempts[1]["request_outcome"] == "recovered"
    assert captured_attempts[0].get("account_display") == (
        _masked_account_display("account1")
    )
    assert captured_attempts[1].get("account_display") == (
        _masked_account_display("account2")
    )
    pending_event = {
        "event_type": "candidate_retryable_failure",
        "candidate_status": captured_attempts[0].get("status"),
        "failure_class": captured_attempts[0].get("error_class"),
        "request_outcome": captured_attempts[0].get("request_outcome"),
        "account_failover_planned": True,
        "request_identity": request_identity,
        "error_status_code": 429,
    }
    recovered_event = {
        "event_type": "candidate_recovered",
        "candidate_status": "recovered",
        "request_outcome": "recovered",
        "request_identity": request_identity,
    }
    assert rollup._auto_agent_alias_route_rollup_status(pending_event) is None
    pending_event.update(
        {
            "provider": CODEX_AUTO_AGENT_NATIVE_PROVIDER,
            "account_hash": "hash-account-1",
            "attempted_provider_call": True,
        }
    )
    assert rollup._auto_agent_alias_route_rollup_status(pending_event) == "Failed"
    assert rollup._auto_agent_alias_route_rollup_status(recovered_event) == "Recovered"


@pytest.mark.asyncio
async def test_candidate_loop_token_invalidated_fails_over_without_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch, provider_rejection=True)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        error_signals._classify_codex_auto_agent_retryable_exhaustion,
    )
    request = _request()
    selected_labels: list[str] = []
    resolved_plans: list[CooldownPublicationPlan] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        context = getattr(
            request.state,
            "aawm_codex_oauth_request_local_failover_context",
            None,
        )
        account = "account2" if context is not None else "account1"
        selected_labels.append(account)
        return _account_selection(
            account,
            f"hash-{account}",
            failover_ordinal=1 if context is not None else 0,
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        if candidate["codex_oauth_account_label"] == "account1":
            raise _stream_token_invalidated_error()
        return Response(content=b"recovered", status_code=200)

    def _resolve_publication(**kwargs: Any) -> CooldownPublicationPlan:
        assert kwargs["error_class"] == "token_invalidated"
        plan = lpe._resolve_auto_agent_cooldown_publication_plan(
            **kwargs,
        )
        resolved_plans.append(plan)
        return plan

    services = _loop_services(
        select_candidate=_select,
        perform_candidate=_perform,
    )
    services = replace(
        services,
        resolve_cooldown_publication_fn=_resolve_publication,
    )

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        services,
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.status_code == 200
    assert selected_labels == ["account1", "account2"]
    assert len(resolved_plans) == 1
    assert resolved_plans[0].applied_scope == "request_local"
    assert resolved_plans[0].memory_keys == ()
    assert resolved_plans[0].durable_keys == ()


@pytest.mark.asyncio
async def test_candidate_loop_reloads_changed_codex_credential_after_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch, provider_rejection=True)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        error_signals._classify_codex_auto_agent_retryable_exhaustion,
    )
    request = _request()
    selected_labels: list[str] = []
    performed_labels: list[str] = []
    reload_calls: list[dict[str, Any]] = []
    reset_calls: list[Request] = []
    removed_intents: list[Any] = []
    bound_candidates: list[dict[str, Any]] = []

    registry = alias_routing_state.publication_intents
    real_remove = registry.remove

    def _remove(intent: Any) -> None:
        removed_intents.append(intent)
        real_remove(intent)

    monkeypatch.setattr(registry, "remove", _remove)
    session_affinity = candidate_loop._session_affinity_mod()

    def _reset(req: Request) -> bool:
        reset_calls.append(req)
        req.state._aawm_session_owner_guarded = False
        return True

    monkeypatch.setattr(
        session_affinity,
        "reset_released_request_session_owner_guard",
        _reset,
    )
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity,
    )

    def _bind(req: Request, candidate: dict[str, Any]) -> dict[str, Any]:
        bound_candidates.append(dict(candidate))
        return candidate

    monkeypatch.setattr(
        codex_oauth,
        "_bind_codex_oauth_candidate_to_request",
        _bind,
    )

    refreshed_auth = codex_oauth.CodexOAuthRequestAuth(
        account_label="account1",
        account_hash="hash-account-1",
        lane_key="codex-oauth:account1:hash-account-1",
        headers={
            "Authorization": "Bearer refreshed-token",
            "chatgpt-account-id": "account1",
        },
        account_display=_masked_account_display("account1"),
    )

    async def _reload(
        req: Request,
        *,
        account_label: str,
        model: str | None = None,
        expected_account_hash: str | None = None,
        expected_lane_key: str | None = None,
    ) -> codex_oauth.CodexOAuthRequestAuth:
        reload_calls.append(
            {
                "account_label": account_label,
                "model": model,
                "expected_account_hash": expected_account_hash,
                "expected_lane_key": expected_lane_key,
            }
        )
        assert len(removed_intents) == 1
        assert removed_intents[0].done.is_set()
        assert req.state._aawm_session_owner_guarded is False
        return refreshed_auth

    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        _reload,
    )

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selected_labels.append("account1")
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        performed_labels.append(candidate["codex_oauth_account_label"])
        if len(performed_labels) == 1:
            request.state._aawm_session_owner_guarded = True
            raise _token_invalidated_error()
        return Response(content=b"account1-recovered", status_code=200)

    async def _recovery_probe(_key: str) -> tuple[float, str]:
        return cooldown_state.ActiveCooldownState(0.0, "local_fallback", recovery=True)

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_recovery_probe,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.body == b"account1-recovered"
    assert selected_labels == ["account1"]
    assert performed_labels == ["account1", "account1"]
    assert reload_calls == [
        {
            "account_label": "account1",
            "model": "gpt-5.3-codex",
            "expected_account_hash": "hash-account-1",
            "expected_lane_key": "codex-oauth:account1:hash-account-1",
        }
    ]
    assert reset_calls == [request]
    assert bound_candidates == [
        _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
        )["candidate"]
    ]
    assert len(removed_intents) == 2
    assert all(intent.done.is_set() for intent in removed_intents)


@pytest.mark.asyncio
async def test_candidate_loop_all_token_invalidated_accounts_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch, provider_rejection=True)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        error_signals._classify_codex_auto_agent_retryable_exhaustion,
    )
    request = _request()
    selected_labels: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        context = getattr(
            request.state,
            "aawm_codex_oauth_request_local_failover_context",
            None,
        )
        attempted = set(
            (context or {}).get("attempted_account_hashes") or ()
        )
        for ordinal, account in enumerate(("account1", "account2")):
            account_hash = f"hash-{account}"
            if account_hash in attempted:
                continue
            selected_labels.append(account)
            return _account_selection(
                account,
                account_hash,
                failover_ordinal=ordinal,
            )
        raise HTTPException(status_code=429, detail="all accounts exhausted")

    async def _perform(**kwargs: Any) -> Response:
        raise _token_invalidated_error()

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    with pytest.raises(HTTPException):
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic"},
            max_candidate_attempts=2,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert selected_labels == ["account1", "account2"]


@pytest.mark.asyncio
async def test_candidate_loop_fresh_generic_401_advances_to_later_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: None,
    )
    request = _request()
    earlier = {
        "provider": "openrouter",
        "model": "openrouter/owl-alpha",
        "route_family": "codex_openrouter_completion_adapter",
        "last_resort": False,
    }
    luna = {
        "provider": "openai",
        "model": "gpt-5.6-luna",
        "route_family": "codex_responses",
        "last_resort": True,
        "reasoning_effort": "low",
    }
    selected_models: list[str] = []
    performed_models: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        excluded = selection._get_codex_auto_agent_request_local_excluded_keys(
            request
        )
        for candidate, lane_key in ((earlier, "openrouter"), (luna, "openai")):
            cooldown_key = selection._get_codex_auto_agent_request_local_cooldown_key(
                candidate=candidate,
                lane_key=lane_key,
            )
            if cooldown_key in excluded:
                continue
            selected_models.append(candidate["model"])
            return {
                "candidate": candidate,
                "lane_key": lane_key,
                "cooldown_key": f"{candidate['provider']}:{candidate['model']}:{lane_key}",
                "selection_reason": (
                    "last_resort" if candidate is luna else "first_available"
                ),
                "session_key": None,
                "skipped": [],
            }
        raise HTTPException(status_code=429, detail="all candidates exhausted")

    async def _perform(**kwargs: Any) -> Response:
        candidate = kwargs["candidate"]
        performed_models.append(candidate["model"])
        if candidate is earlier:
            raise HTTPException(
                status_code=401,
                detail={"error": {"code": "invalid_api_key"}},
            )
        return Response(content=b"luna")

    def _resolve_publication(**kwargs: Any) -> CooldownPublicationPlan:
        assert kwargs["error_class"] == "provider_terminal_error"
        return CooldownPublicationPlan(applied_scope="none")

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        replace(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
            ),
            resolve_cooldown_publication_fn=_resolve_publication,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.body == b"luna"
    assert selected_models == ["openrouter/owl-alpha", "gpt-5.6-luna"]
    assert performed_models == ["openrouter/owl-alpha", "gpt-5.6-luna"]
    attempts = attempt_records._auto_agent_alias_request_outcome_state(request)[
        "attempts"
    ]
    assert attempts[0]["model"] == "openrouter/owl-alpha"
    assert attempts[0]["error_class"] == "provider_terminal_error"
    assert attempts[0]["attempted_provider_call"] is True
    assert attempts[-1]["model"] == "gpt-5.6-luna"
    assert attempts[-1]["status"] == "succeeded"


@pytest.mark.asyncio
async def test_candidate_loop_unsafe_continuation_generic_401_does_not_advance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: True,
    )
    request = _request()
    selected_models: list[str] = []
    performed_models: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selected_models.append("gpt-5.3-codex")
        assert len(selected_models) == 1
        selected = _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
            credential_affinity="interchangeable",
        )
        return selected

    async def _perform(**kwargs: Any) -> Response:
        performed_models.append(kwargs["candidate"]["model"])
        raise HTTPException(
            status_code=401,
            detail={"error": {"code": "invalid_api_key"}},
        )

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    def _resolve_publication(**kwargs: Any) -> CooldownPublicationPlan:
        assert kwargs["error_class"] is None
        return CooldownPublicationPlan(applied_scope="none")

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            replace(
                _loop_services(
                    select_candidate=_select,
                    perform_candidate=_perform,
                ),
                resolve_cooldown_publication_fn=_resolve_publication,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert exc_info.value.status_code == 401
    assert selected_models == ["gpt-5.3-codex"]
    assert performed_models == ["gpt-5.3-codex"]
    assert getattr(request.state, "aawm_alias_request_local_excluded_keys", set()) == set()


@pytest.mark.asyncio
async def test_candidate_loop_unsafe_continuation_token_invalidated_stays_on_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        error_signals._classify_codex_auto_agent_retryable_exhaustion,
    )
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: True,
    )
    request = _request()
    selected_labels: list[str] = []
    redispatch_calls: list[dict[str, Any]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selected_labels.append("account1")
        return _account_selection(
            "account1",
            "hash-account1",
            failover_ordinal=0,
        )

    async def _perform(**kwargs: Any) -> Response:
        raise _token_invalidated_error()

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    def _raise_redispatch(**kwargs: Any) -> None:
        redispatch_calls.append(kwargs)
        raise HTTPException(status_code=409, detail="redispatch required")

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
                raise_redispatch=_raise_redispatch,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={
                "model": "basic",
                "previous_response_id": "resp_account1",
            },
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert exc_info.value.status_code == 409
    assert selected_labels == ["account1"]
    assert len(redispatch_calls) == 1
    assert redispatch_calls[0]["error_class"] == "token_invalidated"


def test_recovered_failover_does_not_override_unrelated_request_failure() -> None:
    recovered_event = {
        "event_type": "candidate_recovered",
        "candidate_status": "recovered",
        "request_outcome": "recovered",
        "request_identity": "call-recovered",
        "alias_model": "basic",
        "model": "gpt-5.3-codex",
        "failure_class": "usage_limit_reached",
        "error_status_code": 429,
    }
    failed_event = {
        "event_type": "no_candidate_available",
        "request_outcome": "failed",
        "request_identity": "call-failed",
        "alias_model": "basic",
        "model": "gpt-5.3-codex",
        "failure_class": "usage_limit_reached",
        "error_status_code": 429,
    }
    assert rollup._auto_agent_alias_route_rollup_status(recovered_event) == "Recovered"
    assert rollup._auto_agent_alias_route_rollup_status(failed_event) == "Exhausted"
    assert rollup._auto_agent_alias_event_request_identity(recovered_event) == (
        "call-recovered"
    )
    assert rollup._auto_agent_alias_event_request_identity(failed_event) == (
        "call-failed"
    )
    pending_same_request = {
        "event_type": "candidate_retryable_failure",
        "candidate_status": "cooldown_set",
        "failure_class": "usage_limit_reached",
        "request_outcome": "pending_failover",
        "account_failover_planned": True,
        "request_identity": "call-recovered",
        "error_status_code": 429,
    }
    assert rollup._auto_agent_alias_route_rollup_status(pending_same_request) is None


@pytest.mark.asyncio
async def test_candidate_loop_previous_response_usage_limit_uses_redispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: True,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: "usage_limit_reached",
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_cooldown_seconds",
        lambda exc, *, candidate: 30.0,
    )
    request = _request()
    performed_labels: list[str] = []
    redispatch_calls: list[dict[str, Any]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
            credential_affinity="interchangeable",
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        performed_labels.append(candidate["codex_oauth_account_label"])
        raise RuntimeError("usage limit reached")

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    class _RedispatchSignal(Exception):
        pass

    def _raise_redispatch(**kwargs: Any) -> None:
        redispatch_calls.append(kwargs)
        raise _RedispatchSignal()

    with pytest.raises(_RedispatchSignal):
        await candidate_loop.handle_alias_route(
            _loop_services(
                select_candidate=_select,
                perform_candidate=_perform,
                raise_redispatch=_raise_redispatch,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={
                "model": "basic",
                "previous_response_id": "response-1",
            },
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert performed_labels == ["account1"]
    assert len(redispatch_calls) == 1
    assert redispatch_calls[0]["error_class"] == "usage_limit_reached"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_kind",
    ["candidate_unavailable", "token_invalidated"],
)
async def test_candidate_loop_stateful_cursor_failure_logs_only_final_redispatch(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: True,
    )
    failure_record_calls: list[dict[str, Any]] = []
    real_record_failure = attempt_records._record_auto_agent_alias_attempt_failure

    def _record_failure(**kwargs: Any) -> dict[str, Any]:
        failure_record_calls.append(kwargs)
        return real_record_failure(**kwargs)

    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        _record_failure,
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda *args, **kwargs: None,
    )
    failure = (
        HTTPException(
            status_code=409,
            detail={
                "error": {
                    "type": "invalid_request_error",
                    "code": "aawm_codex_auto_agent_candidate_unavailable",
                }
            },
        )
        if failure_kind == "candidate_unavailable"
        else _token_invalidated_error()
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: failure_kind,
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_cooldown_seconds",
        lambda exc, *, candidate: 30.0,
    )
    request = _request()
    candidate = {
        "provider": "cursor_agent",
        "model": "cursor-work",
        "route_family": "cursor_agent_responses_adapter",
        "last_resort": False,
    }
    selected = {
        "candidate": candidate,
        "lane_key": "cursor-agent",
        "cooldown_key": "cursor_agent:cursor-work:cursor-agent",
        "selection_reason": "first_available",
        "request_mode": "continuation",
        "has_account_bound_state": False,
        "in_flight_session": True,
        "session_key": "cursor-session",
        "skipped": [],
    }
    selected_count = 0
    performed_providers: list[str] = []
    redispatch_calls: list[dict[str, Any]] = []
    logger_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        audit_persist.verbose_proxy_logger,
        "error",
        lambda *args, **kwargs: logger_calls.append((args, kwargs)),
    )

    async def _select(**kwargs: Any) -> dict[str, Any]:
        nonlocal selected_count
        selected_count += 1
        return dict(selected)

    async def _perform(**kwargs: Any) -> Response:
        performed_providers.append(kwargs["candidate"]["provider"])
        raise failure

    async def _cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    def _raise_redispatch(**kwargs: Any) -> None:
        redispatch_calls.append(kwargs)
        selection._raise_codex_auto_agent_redispatch_required(**kwargs)

    services = _loop_services(
        select_candidate=_select,
        perform_candidate=_perform,
        raise_redispatch=_raise_redispatch,
    )

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="cursor",
            request=request,
            prepared_request_body={
                "model": "cursor",
                "previous_response_id": "cursor-response-1",
            },
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    exc = exc_info.value
    assert exc.status_code == 429
    assert exc.detail["redispatch_required"] is True
    assert exc.detail["error"]["code"] == (
        "aawm_codex_auto_agent_redispatch_required"
    )
    outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    retained_attempts = outcome["attempts"]
    assert retained_attempts
    assert retained_attempts[0]["provider"] == "cursor_agent"
    assert retained_attempts[0]["model"] == "cursor-work"
    assert retained_attempts[0]["attempted_provider_call"] is True
    assert len(failure_record_calls) == 1
    assert selected_count == 1
    assert performed_providers == ["cursor_agent"]
    assert len(redispatch_calls) == 1
    assert redispatch_calls[0]["attempted_provider_call"] is True
    terminal_calls = [
        call
        for call in logger_calls
        if call[0] and call[0][0] == "AAWM_TERMINAL_ERROR: %s"
    ]
    assert len(terminal_calls) == 1
    terminal_fields = terminal_calls[0][1]["extra"]
    assert terminal_fields["status_code"] == 429
    assert terminal_fields["error_code"] == (
        "aawm_codex_auto_agent_redispatch_required"
    )
    assert request.state.aawm_terminal_error_emitted is True


@pytest.mark.asyncio
async def test_stream_failure_after_response_start_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    selection_count = 0
    perform_count = 0

    async def _select(**kwargs: Any) -> dict[str, Any]:
        nonlocal selection_count
        selection_count += 1
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
        )

    async def _stream():
        yield b"first"
        raise RuntimeError("stream failed after first byte")

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        nonlocal perform_count
        perform_count += 1
        return StreamingResponse(_stream(), media_type="text/event-stream")

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic", "stream": True},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key=(
            "codex_auto_agent_skipped_candidates"
        ),
        no_candidate_detail="no candidate",
        log_label="Codex",
    )
    assert isinstance(response, StreamingResponse)
    assert await response.body_iterator.__anext__() == b"first"
    with pytest.raises(
        RuntimeError,
        match="stream failed after first byte",
    ):
        await response.body_iterator.__anext__()
    assert selection_count == 1
    assert perform_count == 1


@pytest.mark.asyncio
async def test_candidate_loop_transient_capacity_retries_same_account_before_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    sleep = AsyncMock()
    monkeypatch.setattr(candidate_loop.asyncio, "sleep", sleep)
    request = _request()
    selected_labels: list[str] = []
    performed_labels: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selected_labels.append("account1")
        assert len(selected_labels) == 1, "account2 must not be selected"
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
            credential_affinity="interchangeable",
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        account = candidate["codex_oauth_account_label"]
        performed_labels.append(account)
        if len(performed_labels) == 1:
            raise RuntimeError("capacity exhausted")
        return Response(content=b"account1-recovered")

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.body == b"account1-recovered"
    assert selected_labels == ["account1"]
    assert performed_labels == ["account1", "account1"]
    sleep.assert_awaited_once_with(10.0)
    request_outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    captured_attempts = list(request_outcome.get("attempts") or [])
    assert [item["account_label"] for item in captured_attempts] == [
        "account1",
        "account1",
    ]
    assert captured_attempts[0]["pre_commit_retry"]["action"] == "retry_same_account"
    assert (
        captured_attempts[0]["pre_commit_retry"]["error_class"]
        == "capacity_exhausted"
    )
    assert captured_attempts[1]["status"] == "succeeded"
    assert captured_attempts[1]["request_outcome"] == "succeeded"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_code", "expected_class", "should_retry"),
    [
        ("server_is_overloaded", "server_overloaded", True),
        ("capacity_exhausted", "capacity_exhausted", True),
        ("invalid_api_key", "provider_terminal_error", False),
        ("insufficient_quota", "usage_limit_reached", False),
    ],
)
async def test_candidate_loop_classifies_alpha_openai_exact_capacity_codes(
    monkeypatch: pytest.MonkeyPatch,
    error_code: str,
    expected_class: str,
    should_retry: bool,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        error_signals._classify_codex_auto_agent_retryable_exhaustion,
    )
    monkeypatch.setattr(
        lpe,
        "_extract_adapter_exception_status_code",
        lambda exc: getattr(exc, "status_code", None),
    )
    sleep = AsyncMock(return_value="timer")
    monkeypatch.setattr(
        candidate_loop.OpenAIAlphaCapacityRetryCoordinator,
        "sleep_with_wakeup",
        sleep,
    )
    request = _request()
    request.scope["path"] = "/openai_passthrough/v1/responses"
    request.scope["raw_path"] = b"/openai_passthrough/v1/responses"
    monkeypatch.setattr(request, "is_disconnected", AsyncMock(return_value=False))
    performed = 0

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
            credential_affinity="interchangeable",
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        nonlocal performed
        performed += 1
        if performed == 1:
            exc = HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "code": error_code,
                        "type": "server_error",
                        "message": "Please try again later.",
                    }
                },
            )
            setattr(exc, "_aawm_provider_returned", True)
            raise exc
        return Response(content=b"recovered")

    operation = candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_zero_cooldown,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    if should_retry:
        response = await operation
        assert response.body == b"recovered"
        assert performed == 2
        sleep.assert_awaited_once_with(
            15.0, error_class=expected_class, status_code=503
        )
    else:
        with pytest.raises((HTTPException, ProxyException)):
            await operation
        assert performed == 1
        sleep.assert_not_awaited()
    request_outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    captured_attempts = list(request_outcome.get("attempts") or [])
    if should_retry:
        assert captured_attempts[0]["pre_commit_retry"]["error_class"] == expected_class
    else:
        assert captured_attempts[0]["error_class"] == expected_class


@pytest.mark.asyncio
async def test_cfg040_fresh_codex_traverses_to_luna_after_pre_stream_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: "upstream_transient_internal",
    )
    request = _request()
    earlier = {
        "provider": "openrouter",
        "model": "openrouter/owl-alpha",
        "route_family": "codex_openrouter_completion_adapter",
        "last_resort": False,
    }
    luna = {
        "provider": "openai",
        "model": "gpt-5.6-luna",
        "route_family": "codex_responses",
        "last_resort": True,
        "reasoning_effort": "low",
    }
    selections: list[str] = []
    performed: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        excluded = selection._get_codex_auto_agent_request_local_excluded_keys(
            request
        )
        candidate = (
            luna
            if selection._get_codex_auto_agent_request_local_cooldown_key(
                candidate=earlier,
                lane_key="openrouter",
            )
            in excluded
            else earlier
        )
        selections.append(candidate["model"])
        lane_key = "openai" if candidate is luna else "openrouter"
        return {
            "candidate": candidate,
            "lane_key": lane_key,
            "cooldown_key": f"{candidate['provider']}:{candidate['model']}:{lane_key}",
            "selection_reason": (
                "last_resort" if candidate is luna else "first_available"
            ),
            "session_key": None,
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        performed.append(candidate["model"])
        if candidate is earlier:
            raise RuntimeError("adapter failed before first byte")
        assert candidate_body["model"] == "basic"
        return Response(content=b"luna")

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.body == b"luna"
    assert selections == [
        "openrouter/owl-alpha",
        "gpt-5.6-luna",
    ]
    assert performed == [
        "openrouter/owl-alpha",
        "openrouter/owl-alpha",
        "gpt-5.6-luna",
    ]
    attempts = attempt_records._auto_agent_alias_request_outcome_state(request)[
        "attempts"
    ]
    assert attempts[-1]["model"] == "gpt-5.6-luna"
    assert attempts[-1]["status"] == "succeeded"


@pytest.mark.asyncio
async def test_cfg040_success_stops_before_luna(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    request = _request()
    selections = 0
    performed: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        nonlocal selections
        selections += 1
        candidate = {
            "provider": "openrouter",
            "model": "openrouter/owl-alpha",
            "route_family": "codex_openrouter_completion_adapter",
            "last_resort": False,
        }
        return {
            "candidate": candidate,
            "lane_key": "openrouter",
            "cooldown_key": "openrouter:openrouter/owl-alpha:openrouter",
            "selection_reason": "first_available",
            "session_key": None,
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        performed.append(candidate["model"])
        return Response(content=b"earlier-success")

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic"},
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert response.body == b"earlier-success"
    assert selections == 1
    assert performed == ["openrouter/owl-alpha"]


@pytest.mark.asyncio
async def test_candidate_loop_stream_pre_first_byte_usage_limit_fails_over_before_downstream_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: "usage_limit_reached",
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_cooldown_seconds",
        lambda exc, *, candidate: 30.0,
    )
    request = _request()
    selected_labels: list[str] = []
    performed_labels: list[str] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        context = getattr(
            request.state,
            "aawm_codex_oauth_request_local_failover_context",
            None,
        )
        account = "account2" if context is not None else "account1"
        selected_labels.append(account)
        return _account_selection(
            account,
            f"hash-{account}",
            failover_ordinal=1 if context is not None else 0,
            credential_affinity="interchangeable",
        )

    async def _account2_stream():
        yield b"account2-chunk"

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        account = candidate["codex_oauth_account_label"]
        performed_labels.append(account)
        if account == "account1":
            raise RuntimeError("usage limit reached")
        return StreamingResponse(
            _account2_stream(),
            media_type="text/event-stream",
        )

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    response = await candidate_loop.handle_alias_route(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic", "stream": True},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_zero,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidate",
        log_label="Codex",
    )

    assert isinstance(response, StreamingResponse)
    chunks = [chunk async for chunk in response.body_iterator]
    assert chunks == [b"account2-chunk"]
    assert selected_labels == ["account1", "account2"]
    assert performed_labels == ["account1", "account2"]
    request_identity = attempt_records._resolve_auto_agent_alias_request_identity(
        request
    )
    assert request_identity
    request_outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    assert request_outcome["outcome"] == "recovered"
    assert request_outcome["request_identity"] == request_identity
    captured_attempts = list(request_outcome.get("attempts") or [])
    assert [item["account_label"] for item in captured_attempts] == [
        "account1",
        "account2",
    ]
    assert captured_attempts[0]["error_class"] == "usage_limit_reached"
    assert captured_attempts[0]["request_outcome"] == "pending_failover"
    assert captured_attempts[1]["status"] == "recovered"
    assert captured_attempts[1]["request_outcome"] == "recovered"


@pytest.mark.asyncio
async def test_selected_account_drives_both_ingress_auth_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account2",
        "codex_oauth_account_hash": "hash-account-2",
        "codex_oauth_lane_key": (
            "codex-oauth:account2:hash-account-2"
        ),
        "codex_oauth_account_display": _masked_account_display("account2"),
        "raw_account_id": "raw-account-id",
        "access_token": "selected-token",
        "auth_path": "/private/oauth.json",
    }
    selected_auth = codex_oauth.CodexOAuthRequestAuth(
        account_label="account2",
        account_hash="hash-account-2",
        lane_key="codex-oauth:account2:hash-account-2",
        headers={
            "Authorization": "Bearer selected-token",
            "chatgpt-account-id": "selected-account-id",
        },
        account_display=_masked_account_display("account2"),
    )

    async def _load_selected(
        request: Request,
    ) -> codex_oauth.CodexOAuthRequestAuth:
        bound = codex_oauth._get_bound_codex_oauth_candidate_identity(
            request
        )
        assert bound is not None
        assert bound["account_label"] == "account2"
        return selected_auth

    real_load_bound = codex_oauth._load_bound_codex_oauth_auth
    monkeypatch.setattr(
        codex_oauth,
        "_load_bound_codex_oauth_auth",
        _load_selected,
    )
    monkeypatch.setattr(
        codex_oauth,
        "_codex_oauth_responses_target_url",
        lambda: "https://chatgpt.test/backend-api/codex/responses",
    )
    native_request = AsyncMock(return_value=Response(content=b"ok"))
    monkeypatch.setitem(
        codex_candidate_calls
        ._perform_codex_auto_agent_alias_candidate_request.__globals__,
        "_perform_codex_auto_agent_native_openai_request",
        native_request,
    )
    request = _request(authorization="Bearer inbound-secret")
    await codex_candidate_calls._perform_codex_auto_agent_alias_candidate_request(
        endpoint="v1/responses",
        request=request,
        fastapi_response=Response(),
        user_api_key_dict=object(),
        candidate=candidate,
        candidate_body={"model": "gpt-5.3-codex"},
        target_url="https://api.openai.com/v1/responses",
        api_key="generic-openai-key",
        forward_headers=True,
    )
    native_kwargs = native_request.await_args.kwargs
    assert native_kwargs["target_url"] == (
        "https://chatgpt.test/backend-api/codex/responses"
    )
    assert native_kwargs["api_key"] is None
    assert native_kwargs["forward_headers"] is False
    assert native_kwargs["custom_headers"] == selected_auth.headers
    bound_state = request.state.aawm_codex_oauth_selected_account
    assert bound_state["provider"] == CODEX_AUTO_AGENT_NATIVE_PROVIDER
    assert bound_state["account_display"] == selected_auth.account_display

    anthropic_request = _request(
        authorization="Bearer inbound-anthropic-secret"
    )
    codex_oauth._bind_codex_oauth_candidate_to_request(
        anthropic_request,
        candidate,
    )
    custom_headers, forward_headers, codex_defaults, credential_family = (
        await anthropic_adapter_calls._resolve_anthropic_openai_responses_adapter_auth_context(
            anthropic_request
        )
    )
    assert custom_headers == selected_auth.headers
    assert forward_headers is False
    assert codex_defaults is True
    assert credential_family == "codex_oauth"

    monkeypatch.setattr(
        codex_oauth,
        "_load_bound_codex_oauth_auth",
        real_load_bound,
    )

    async def _unsafe_failure(
        request: Request,
        *,
        account_label: str | None = None,
        model: str | None = None,
    ) -> codex_oauth.CodexOAuthRequestAuth:
        raise HTTPException(
            status_code=500,
            detail={
                "access_token": "selected-token",
                "account_id": "raw-account-id",
                "auth_path": "/private/oauth.json",
            },
        )

    monkeypatch.setattr(
        codex_oauth,
        "_load_local_codex_auth_selection",
        _unsafe_failure,
    )
    with pytest.raises(HTTPException) as exc_info:
        await codex_oauth._load_bound_codex_oauth_auth(
            anthropic_request
        )
    public_error = json.dumps(exc_info.value.detail, sort_keys=True)
    public_candidate = json.dumps(
        lpe._codex_auto_agent_candidate_public_shape(candidate),
        sort_keys=True,
    )
    for secret in (
        "selected-token",
        "selected-account-id",
        "raw-account-id",
        "/private/oauth.json",
        "inbound-secret",
        "generic-openai-key",
    ):
        assert secret not in public_error
        assert secret not in public_candidate


# ---------------------------------------------------------------------------
# OPENAI-041 P06-R1: coherent managed Codex family binding
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anthropic_openai_adapter_managed_route_uses_matching_codex_families(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account2",
        "codex_oauth_account_hash": "hash-account-2",
        "codex_oauth_lane_key": "codex-oauth:account2:hash-account-2",
        "codex_oauth_account_display": _masked_account_display("account2"),
        "raw_account_id": "raw-account-id",
        "access_token": "selected-token",
        "auth_path": "/private/oauth.json",
    }
    selected_auth = codex_oauth.CodexOAuthRequestAuth(
        account_label="account2",
        account_hash="hash-account-2",
        lane_key="codex-oauth:account2:hash-account-2",
        headers={
            "Authorization": "Bearer selected-token",
            "chatgpt-account-id": "selected-account-id",
        },
        account_display=_masked_account_display("account2"),
    )
    request = _request(authorization="Bearer inbound-anthropic-secret")
    codex_oauth._bind_codex_oauth_candidate_to_request(request, candidate)

    async def _load_selected(_request: Request):
        return selected_auth

    monkeypatch.setattr(
        codex_oauth,
        "_load_bound_codex_oauth_auth",
        _load_selected,
    )

    plan = await lpe._prepare_anthropic_openai_responses_adapter_route(
        request=request,
        prepared_request_body={"model": "gpt-5.3-codex", "stream": False},
        adapter_model="gpt-5.3-codex",
        use_alias_candidate_probe=False,
    )
    perform_kwargs = plan.perform_kwargs
    assert plan.custom_headers == selected_auth.headers
    assert perform_kwargs["forward_headers"] is False
    assert perform_kwargs["egress_credential_family"] == "codex_oauth"
    assert perform_kwargs["expected_target_family"] == "codex_oauth"

    async def _resolve_api_key_auth(_request: Request):
        return ({"Authorization": "Bearer api-key"}, False, False, None)

    monkeypatch.setattr(
        lpe,
        "_resolve_anthropic_openai_responses_adapter_auth_context",
        _resolve_api_key_auth,
    )
    api_key_plan = await lpe._prepare_anthropic_openai_responses_adapter_route(
        request=_request(),
        prepared_request_body={"model": "gpt-4.1", "stream": False},
        adapter_model="gpt-4.1",
        use_alias_candidate_probe=False,
    )
    assert api_key_plan.perform_kwargs["egress_credential_family"] is None
    assert api_key_plan.perform_kwargs["expected_target_family"] == "openai"


# ---------------------------------------------------------------------------

# OPENAI-029: deterministic fresh account selection
# ---------------------------------------------------------------------------


def _priority_inventory() -> CodexOAuthInventory:
    return CodexOAuthInventory(
        records=(
            _record("account1", "hash-account-1", 20, 0),
            _record("account2", "hash-account-2", 10, 1),
            _record("account3", "hash-account-3", 10, 2),
        ),
        routing=CodexOAuthRoutingPolicy(
            credential_affinity="interchangeable",
            strategy="priority",
        ),
    )


@pytest.mark.asyncio
async def test_fresh_priority_tie_break_and_direct_alias_paths_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = _priority_inventory()
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        lambda: inventory,
    )
    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _healthy_auth,
    )
    _patch_selector_runtime(monkeypatch)
    now = datetime.now(timezone.utc)
    alias_routing_state.reset_for_tests()
    # Quota evidence remains eligibility/telemetry input, not fresh priority.
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=90.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
            _quota_observation(
                account_hash="hash-account-3",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )

    alias_selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )
    assert alias_selected["candidate"][
        "codex_oauth_account_label"
    ] == "account2"
    assert alias_selected["candidate"][
        "codex_oauth_account_priority"
    ] == 10
    alias_routing_state.reset_for_tests()

    _patch_direct_inventory_auth(monkeypatch, inventory=inventory)
    direct_selected_auth, direct_selection, _metadata = (
        await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
            _direct_request(),
            request_body={"model": "gpt-5.3-codex"},
        )
    )
    assert direct_selected_auth.account_label == "account2"
    assert direct_selection["candidate"][
        "codex_oauth_account_label"
    ] == alias_selected["candidate"]["codex_oauth_account_label"]
    alias_routing_state.reset_for_tests()


@pytest.mark.asyncio
async def test_fresh_selection_overflows_only_for_confirmed_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = _priority_inventory()
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        lambda: inventory,
    )
    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _healthy_auth,
    )
    _patch_selector_runtime(monkeypatch)
    now = datetime.now(timezone.utc)
    alias_routing_state.reset_for_tests()
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
                remaining_pct=0.0,
            ),
            _quota_observation(
                account_hash="hash-account-3",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
        ]
    )

    selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )
    assert selected["candidate"][
        "codex_oauth_account_label"
    ] == "account3"
    skipped = selected.get("skipped") or []
    assert any(
        item.get("account_label") == "account2"
        and item.get("reason") == "quota_exhausted"
        for item in skipped
    )
    alias_routing_state.reset_for_tests()


# OPENAI-006: direct concrete Responses inventory binding
# ---------------------------------------------------------------------------


def _direct_request(
    *,
    authorization: str = "Bearer inbound-client-secret",
    chatgpt_account_id: str = "inbound-chatgpt-account",
    session_id: str = "sess-direct-1",
    originator: str = "codex_cli_rs",
) -> Request:
    headers: list[tuple[bytes, bytes]] = [
        (b"authorization", authorization.encode()),
        (b"chatgpt-account-id", chatgpt_account_id.encode()),
        (b"session_id", session_id.encode()),
        (b"originator", originator.encode()),
        (b"user-agent", b"codex_cli_rs/0.1"),
    ]
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/openai/v1/responses",
            "raw_path": b"/openai/v1/responses",
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )


def _patch_direct_inventory_auth(
    monkeypatch: pytest.MonkeyPatch,
    *,
    inventory: CodexOAuthInventory | None = None,
) -> list[str]:
    loaded: list[str] = []

    def _fake_inventory() -> CodexOAuthInventory:
        return inventory if inventory is not None else _inventory()

    async def _fake_load_headers(
        request: Request,
        record: CodexOAuthCredentialRecord,
    ) -> codex_oauth.CodexOAuthRequestAuth:
        loaded.append(record.label)
        return codex_oauth.CodexOAuthRequestAuth(
            account_label=record.label,
            account_hash=record.expected_account_hash,
            lane_key=codex_oauth._codex_oauth_account_lane_key(
                account_label=record.label,
                account_hash=record.expected_account_hash,
            ),
            headers={
                "Authorization": f"Bearer server-token-{record.label}",
                "ChatGPT-Account-Id": f"server-acct-{record.label}",
                "session_id": "sess-direct-1",
                "originator": "litellm-server",
            },
            account_display=_masked_account_display(record.label),
        )

    monkeypatch.setattr(
        "litellm.secret_managers.codex_oauth_inventory.load_codex_oauth_inventory",
        _fake_inventory,
    )
    monkeypatch.setattr(codex_oauth, "load_codex_oauth_inventory", _fake_inventory)
    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _fake_load_headers,
    )
    return loaded


@pytest.mark.asyncio
async def test_direct_inventory_bypasses_cooldown_for_concrete_openai_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()

    async def _cooled(_key: str) -> tuple[float, str]:
        return 999.0, "durable_cache"

    monkeypatch.setitem(
        selection._build_codex_auto_agent_candidate_state.__globals__,
        "_get_codex_active_cooldown_state",
        _cooled,
    )
    previous_snapshot = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(None)
    try:
        selected_auth, selection_state, metadata_body = (
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request,
                request_body={"model": "gpt-5.6-sol"},
            )
        )
    finally:
        snapshot_select.set_active_routing_snapshot(previous_snapshot)
        alias_routing_state.reset_for_tests()

    assert selected_auth.account_label == "account1"
    assert selection_state["cooldown_state_source"] == "direct_concrete_bypass"
    assert selection_state["cooldown_seconds"] == 0.0
    assert selection_state["skipped"] == []
    assert (
        metadata_body["litellm_metadata"][
            "codex_auto_agent_cooldown_state_source"
        ]
        == "direct_concrete_bypass"
    )


@pytest.mark.asyncio
async def test_direct_inventory_does_not_bypass_cooldown_for_model_less_native_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()

    async def _cooled(_key: str) -> tuple[float, str]:
        return 999.0, "durable_cache"

    monkeypatch.setitem(
        selection._build_codex_auto_agent_candidate_state.__globals__,
        "_get_codex_active_cooldown_state",
        _cooled,
    )
    previous_snapshot = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(None)
    try:
        with pytest.raises(HTTPException) as exc_info:
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request,
                request_body={},
            )
    finally:
        snapshot_select.set_active_routing_snapshot(previous_snapshot)
        alias_routing_state.reset_for_tests()

    assert exc_info.value.status_code == 429
    assert exc_info.value.detail["attempted_provider_call"] is False
    assert all(
        candidate["reason"] == "cooldown"
        for candidate in exc_info.value.detail["skipped_candidates"]
    )
    assert getattr(
        request.state,
        codex_oauth._DIRECT_CODEX_COOLDOWN_BYPASS_CONSUMED_STATE_KEY,
        False,
    ) is False


@pytest.mark.asyncio
async def test_direct_inventory_preserves_alias_cooldown_suppression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()

    async def _cooled(_key: str) -> tuple[float, str]:
        return 999.0, "durable_cache"

    monkeypatch.setitem(
        selection._build_codex_auto_agent_candidate_state.__globals__,
        "_get_codex_active_cooldown_state",
        _cooled,
    )
    snapshot = compile_yaml(
        """
defaults: {}
aliases:
  - name: cooled-direct-alias
    candidates:
      - provider: openai
        model: gpt-5.6-sol
        route_family: codex_responses
        priority: 900
    """
    )
    previous_snapshot = snapshot_select.get_active_routing_snapshot()
    try:
        snapshot_select.set_active_routing_snapshot(snapshot)
        assert snapshot_select._lookup_active_snapshot_canonical_alias(
            "cooled-direct-alias", request=request
        ) == "cooled-direct-alias"
        try:
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request,
                request_body={"model": "cooled-direct-alias"},
            )
        except HTTPException as exc:
            assert exc.status_code == 429
            assert exc.detail["error"]["code"] == (
                "aawm_codex_oauth_direct_inventory_unavailable"
            )
            assert exc.detail["attempted_provider_call"] is False
        else:
            raise AssertionError("alias cooldown suppression was bypassed")
    finally:
        snapshot_select.set_active_routing_snapshot(previous_snapshot)
        alias_routing_state.reset_for_tests()


@pytest.mark.asyncio
async def test_direct_responses_uses_the_history_call_and_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from litellm.integrations.aawm_agent_identity import _extract_session_id
    from litellm.integrations.aawm_session_history import waits
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        audit_context,
        session_affinity,
    )

    _patch_direct_inventory_auth(monkeypatch)
    monkeypatch.setattr(
        session_affinity,
        "get_session_owner_record",
        AsyncMock(return_value=(None, "owner-key", None)),
    )
    monkeypatch.setattr(waits.RequestWaits, "checkpoint", lambda *_args, **_kwargs: None)
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "client_metadata": {"thread_id": "codex-thread"}}
    tracker = waits.RequestWaits("request-call", None)
    token = waits._current.set(tracker)
    try:
        _, _, prepared_body = (
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request, request_body=body
            )
        )
        audit_call_id = audit_context._get_or_create_auto_agent_alias_request_call_id(
            request, prepared_body
        )
        assert audit_call_id == waits.claim_request_call_id("first-provider-call")
        assert waits.claim_request_call_id("retry-provider-call") == "retry-provider-call"
        logging_kwargs = {
            "litellm_params": {"metadata": prepared_body["litellm_metadata"]},
            "call_type": "pass_through_endpoint",
            "litellm_trace_id": "separate-trace-id",
        }
        assert _extract_session_id(logging_kwargs) == "codex-thread"
    finally:
        waits._current.reset(token)


@pytest.mark.asyncio
async def test_direct_responses_binds_enabled_inventory_and_strips_inbound_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "input": "hello"}

    selected_auth, selection, metadata_body = (
        await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
            request,
            request_body=body,
        )
    )
    assert selected_auth.account_label == "account1"
    assert selected_auth.account_hash == "hash-account-1"
    assert selected_auth.headers["Authorization"] == (
        "Bearer server-token-account1"
    )
    assert selected_auth.headers["ChatGPT-Account-Id"] == (
        "server-acct-account1"
    )
    assert "inbound-client-secret" not in str(selected_auth.headers)
    assert "inbound-chatgpt-account" not in str(selected_auth.headers)
    # Auth-check all enabled accounts, then reload the selected credential.
    assert "account1" in loaded
    assert loaded[-1] == "account1"

    bound = codex_oauth._get_bound_codex_oauth_candidate_identity(request)
    assert bound is not None
    assert bound["account_label"] == "account1"
    assert bound["account_hash"] == "hash-account-1"
    assert bound["lane_key"] == "codex-oauth:account1:hash-account-1"

    meta = metadata_body.get("litellm_metadata") or {}
    assert meta.get("codex_oauth_account_label") == "account1"
    assert meta.get("codex_auto_agent_selected_account_hash") == "hash-account-1"
    assert meta.get("codex_auto_agent_selected_account_lane") == (
        "codex-oauth:account1:hash-account-1"
    )
    assert selection.get("selection_reason") == (
        "direct_inventory_first_available"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message_type", "payload", "previous_response_id", "expected_account"),
    [
        ("NEW_TASK", '{"cfg047":1,"encoding":"text","text":"Review"}', None, "account2"),
        ("MESSAGE", '{"cfg047":1,"encoding":"text","text":"Review"}', None, "account1"),
        ("NEW_TASK", "gAAAAABn" + "A" * 80, None, "account1"),
        ("NEW_TASK", '{"cfg047":1,"encoding":"text"}', None, "account1"),
        ("NEW_TASK", '{"cfg047":1,"encoding":"text","text":"Review"}', "resp_prior", "account1"),
    ],
)
async def test_direct_responses_balances_only_a_fresh_codex_assignment(
    monkeypatch: pytest.MonkeyPatch,
    message_type: str,
    payload: str,
    previous_response_id: str | None,
    expected_account: str,
) -> None:
    _patch_direct_inventory_auth(monkeypatch, inventory=_interchangeable_inventory())
    monkeypatch.setenv("AAWM_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_PCT", "10")
    monkeypatch.setattr(
        session_affinity, "get_session_owner_record", AsyncMock(return_value=(None, "owner-key", None))
    )
    now = get_utc_datetime()
    alias_routing_state.record_normalized_quota_observations(
        [
            {
                **_quota_observation(
                    account_hash=account_hash,
                    observed_at=now,
                    reset_at=now + timedelta(days=3),
                    quota_period="seven_day",
                    window_minutes=10080,
                    exhausted=False,
                    remaining_pct=remaining,
                ),
                "source": "codex_quota_poll",
            }
            for account_hash, remaining in (("hash-account-1", 39), ("hash-account-2", 74))
        ]
    )
    body: dict[str, Any] = {
        "model": "gpt-5.3-codex",
        "client_metadata": {"thread_id": "child", "parent_thread_id": "parent"},
        "input": [
            {
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/child",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Message Type: {message_type}\nTask name: /root/child\nSender: /root\nPayload:\n",
                    },
                    {"type": "encrypted_content", "encrypted_content": payload},
                ],
            },
            {"role": "developer", "content": "Review the change."},
        ],
    }
    if previous_response_id:
        body["previous_response_id"] = previous_response_id

    auth, _, prepared = await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
        _direct_request(session_id="child"), request_body=body
    )

    assert auth.account_label == expected_account
    assert prepared["input"][0]["content"][1]["encrypted_content"] == payload


@pytest.mark.asyncio
async def test_direct_responses_respects_session_owner_account_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()
    body = {"model": "gpt-5.6-terra", "input": "continue"}

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    async def _owned(**kwargs):
        return (
            {
                "state": "owned",
                "owner": "owner-1",
                "attributes": {
                    "provider": "openai",
                    "model": "gpt-5.6-terra",
                    "route_family": "codex_oauth",
                    "account_label": "account2",
                    "account_hash": "hash-account-2",
                    "account_lane": "codex-oauth:account2:hash-account-2",
                },
            },
            "cache-key",
            None,
        )

    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *a, **k: "sess-pin",
    )
    monkeypatch.setattr(sa, "get_session_owner_record", _owned)

    selected_auth, selection, _metadata_body = (
        await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
            request,
            request_body=body,
        )
    )
    assert selected_auth.account_label == "account2"
    assert selected_auth.account_hash == "hash-account-2"
    assert set(loaded) == {"account2"}
    assert selection.get("selection_reason") == "session_owner_pin"


@pytest.mark.asyncio
async def test_direct_responses_respects_interchangeable_session_owner_for_previous_response_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_direct_inventory_auth(
        monkeypatch,
        inventory=_interchangeable_inventory(),
    )
    request = _direct_request()
    body = {
        "model": "gpt-5.3-codex",
        "input": "continue",
        "previous_response_id": "resp_account1",
    }

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    async def _owned(**_kwargs):
        return (_owned_interchangeable_record("account1"), "cache-key", None)

    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *a, **k: "sess-direct-owner",
    )
    monkeypatch.setattr(sa, "get_session_owner_record", _owned)
    now = datetime.now(timezone.utc)
    alias_routing_state.reset_for_tests()
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    try:
        selected_auth, selection, _metadata_body = (
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request,
                request_body=body,
            )
        )
    finally:
        alias_routing_state.reset_for_tests()

    assert selected_auth.account_label == "account1"
    assert selection["candidate"]["codex_oauth_account_label"] == "account1"
    assert selection["quota_remaining_pct"] == 10.0
    assert selection["selection_reason"] == "session_owner_pin"
    assert selection["request_mode"] == "ordinary_continuation"
    assert set(loaded) == {"account1"}


@pytest.mark.asyncio
async def test_direct_responses_respects_interchangeable_request_metadata_account_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_direct_inventory_auth(
        monkeypatch,
        inventory=_interchangeable_inventory(),
    )
    request = _direct_request()
    body = {
        "model": "gpt-5.3-codex",
        "input": "continue",
        "litellm_metadata": {
            "codex_oauth_account_label": "account1",
            "codex_oauth_account_hash": "hash-account-1",
            "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
        },
    }

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *a, **k: None,
    )
    now = datetime.now(timezone.utc)
    alias_routing_state.reset_for_tests()
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    try:
        selected_auth, selection, metadata_body = (
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request,
                request_body=body,
            )
        )
    finally:
        alias_routing_state.reset_for_tests()

    assert selected_auth.account_label == "account1"
    assert selection["candidate"]["codex_oauth_account_label"] == "account1"
    assert selection["quota_remaining_pct"] == 10.0
    assert selection["selection_reason"] == "request_metadata_pin"
    assert selection["request_mode"] == "ordinary_continuation"
    assert set(loaded) == {"account1"}
    meta = metadata_body.get("litellm_metadata") or {}
    assert meta["codex_auto_agent_selection_reason"] == "request_metadata_pin"


@pytest.mark.asyncio
async def test_direct_responses_fails_closed_when_interchangeable_session_owner_is_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_direct_inventory_auth(
        monkeypatch,
        inventory=_interchangeable_inventory(),
    )
    request = _direct_request()
    body = {
        "model": "gpt-5.3-codex",
        "input": "continue",
        "previous_response_id": "resp_account1",
    }

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    async def _owned(**_kwargs):
        return (_owned_interchangeable_record("account1"), "cache-key", None)

    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *a, **k: "sess-direct-owner",
    )
    monkeypatch.setattr(sa, "get_session_owner_record", _owned)
    now = datetime.now(timezone.utc)
    alias_routing_state.reset_for_tests()
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
                remaining_pct=0.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    try:
        with pytest.raises(HTTPException) as exc_info:
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request,
                request_body=body,
            )
    finally:
        alias_routing_state.reset_for_tests()

    assert exc_info.value.status_code == 429
    detail = exc_info.value.detail
    assert detail["error"]["code"] == (
        "aawm_codex_oauth_direct_inventory_unavailable"
    )
    assert detail["error"]["message"] == (
        "The required pinned Codex OAuth owner account is currently exhausted "
        "or unavailable for direct Responses traffic. Alternate accounts were "
        "intentionally not considered because this continuation is owner-bound "
        "and non-portable."
    )
    assert detail["attempted_provider_call"] is False
    assert detail["selection_reason"] == "session_owner_pin"
    assert detail["alternate_accounts_considered"] is False
    assert detail["continuation_portable"] is False
    assert detail["account"] == {
        "account_label": "account1",
        "account_hash": "hash-account-1",
        "account_lane": "codex-oauth:account1:hash-account-1",
    }
    assert detail["terminal_reset"]["reason"] == (
        "codex_oauth_quota_exhausted"
    )
    assert detail["terminal_reset"]["accounts"][0]["account_label"] == (
        "account1"
    )
    assert detail["terminal_reset"]["accounts"][0]["exhausted_windows"][0][
        "reset_at"
    ]
    assert len(detail["skipped_candidates"]) == 1
    skipped_owner = detail["skipped_candidates"][0]
    assert skipped_owner["account_label"] == "account1"
    assert skipped_owner["reason"] == "quota_exhausted"
    assert skipped_owner["cooldown_state_source"] == (
        "normalized_quota_observation"
    )
    assert set(loaded) == {"account1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("local_reason", "provider_bound"),
    [
        ("quota_exhausted", False),
        ("credential_rejected", False),
        ("credential_rejected", True),
        ("account_disabled", False),
        ("account_disabled", True),
        ("disabled_identity_mismatch", False),
    ],
)
async def test_direct_responses_moves_only_replay_safe_owner_after_confirmed_local_rejection(
    monkeypatch: pytest.MonkeyPatch, local_reason: str, provider_bound: bool,
) -> None:
    inventory = _interchangeable_inventory()
    disabled = local_reason in {"account_disabled", "disabled_identity_mismatch"}
    if disabled:
        first, second = inventory.records
        if local_reason == "disabled_identity_mismatch":
            second = replace(second, expected_account_hash="other-identity")
        inventory = replace(inventory, records=(first, replace(second, enabled=False)))
    loaded = _patch_direct_inventory_auth(monkeypatch, inventory=inventory)
    request = _direct_request()
    body = {
        "model": "gpt-5.3-codex",
        "input": [{"type": "function_call_output", "call_id": "call_probe", "output": "Recorded."}],
    }
    if provider_bound:
        body["previous_response_id"] = "resp_bound"

    if local_reason == "credential_rejected":
        load_auth = codex_oauth._load_codex_oauth_headers_for_record

        async def _load_for_account(req, record):
            if record.label == "account2":
                loaded.append(record.label)
                raise codex_oauth.KnownRejectedCodexOAuthCredential(status_code=500)
            return await load_auth(req, record)

        monkeypatch.setattr(codex_oauth, "_load_codex_oauth_headers_for_record", _load_for_account)

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    async def _owned(**_kwargs):
        return (_owned_interchangeable_record("account2"), "cache-key", None)

    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *a, **k: "sess-direct-owner",
    )
    monkeypatch.setattr(sa, "get_session_owner_record", _owned)
    now = datetime.now(timezone.utc)
    alias_routing_state.reset_for_tests()
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=local_reason == "quota_exhausted",
                remaining_pct=0.0 if local_reason == "quota_exhausted" else 50.0,
            ),
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    try:
        if provider_bound or local_reason == "disabled_identity_mismatch":
            with pytest.raises(HTTPException) as blocked:
                await codex_oauth.select_and_bind_direct_codex_oauth_inventory(request, request_body=body)
            assert blocked.value.status_code == 503
            assert blocked.value.detail["alternate_accounts_considered"] is False
            assert set(loaded) == (set() if disabled else {"account2"})
            return
        selected_auth, selection, _metadata_body = (
            await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                request,
                request_body=body,
            )
        )
    finally:
        alias_routing_state.reset_for_tests()

    assert selected_auth.account_label == "account1"
    assert selection["selection_reason"] == "codex_oauth_account_failover"
    assert selection["failover_ordinal"] == 1
    assert selection["prior_account_outcome"]["account_label"] == "account2"
    assert selection["prior_account_outcome"]["failure_origin"] == "local_admission"
    assert selection["prior_account_outcome"]["provider_returned"] is False
    assert set(loaded) == ({"account1"} if disabled else {"account1", "account2"})
    if disabled:
        assert selection["prior_account_outcome"]["outcome"] == "account_disabled"
    pending = getattr(
        request.state,
        "_aawm_native_openai_responses_affinity_commitment",
        None,
    )
    assert pending["canonical_owner_transition"]["source_owner_id"] == "owner-1"
    assert pending["canonical_owner_transition"]["destination_attributes"][
        "account_hash"
    ] == "hash-account-1"


@pytest.mark.asyncio
async def test_direct_responses_respects_request_metadata_account_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()
    body = {
        "model": "gpt-5.6-sol",
        "input": "continue",
        "litellm_metadata": {
            "codex_oauth_account_label": "account2",
            "codex_oauth_account_hash": "hash-account-2",
            "codex_oauth_lane_key": "codex-oauth:account2:hash-account-2",
        },
    }

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    # No durable owner pin; request metadata must drive continuation account.
    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *a, **k: None,
    )

    selected_auth, selection, metadata_body = (
        await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
            request,
            request_body=body,
        )
    )
    assert selected_auth.account_label == "account2"
    assert selected_auth.account_hash == "hash-account-2"
    assert set(loaded) == {"account2"}
    # Request-metadata continuation pin must drive selection (not first-available).
    assert selection.get("selection_reason") == "request_metadata_pin"
    assert selection.get("request_mode") == "ordinary_continuation"
    meta = metadata_body.get("litellm_metadata") or {}
    assert meta.get("codex_auto_agent_selected_account_label") == "account2"
    assert meta.get("codex_auto_agent_selected_account_hash") == "hash-account-2"
    assert meta.get("codex_auto_agent_selected_account_lane") == (
        "codex-oauth:account2:hash-account-2"
    )
    assert meta.get("codex_auto_agent_selection_reason") == "request_metadata_pin"


@pytest.mark.asyncio
async def test_direct_responses_skips_exhausted_account_and_fails_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()
    body = {"model": "gpt-5.6-luna", "input": "hello"}
    now = datetime.now(timezone.utc)
    alias_routing_state.reset_for_tests()
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
            )
        ]
    )
    # Quota helper defaults model to gpt-5.3-codex; store matching model row too.
    alias_routing_state.record_normalized_quota_observations(
        [
            {
                **_quota_observation(
                    account_hash="hash-account-1",
                    observed_at=now,
                    reset_at=now + timedelta(hours=2),
                    quota_period="five_hour",
                    window_minutes=300,
                    exhausted=True,
                ),
                "model": "gpt-5.6-luna",
            }
        ]
    )

    selected_auth, selection, metadata_body = (
        await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
            request,
            request_body=body,
        )
    )
    assert selected_auth.account_label == "account2"
    assert "account2" in loaded
    assert loaded[-1] == "account2"
    meta = metadata_body.get("litellm_metadata") or {}
    assert meta.get("codex_auto_agent_selected_account_label") == "account2"
    skipped = selection.get("skipped") or []
    account1_skipped = [
        item
        for item in skipped
        if item.get("account_label") == "account1"
    ]
    assert account1_skipped, f"expected account1 skipped, got {skipped!r}"
    # Selection-time failover must skip account1 specifically for quota
    # exhaustion evidence with cooldown sourced from the normalized quota
    # observation (assert both fields independently; no soft or).
    assert all(
        item.get("reason") == "quota_exhausted"
        for item in account1_skipped
    ), f"account1 skip reasons not quota_exhausted: {account1_skipped!r}"
    assert all(
        item.get("cooldown_state_source") == "normalized_quota_observation"
        for item in account1_skipped
    ), f"account1 cooldown source missing: {account1_skipped!r}"
    alias_routing_state.reset_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "quota_exempt"),
    [("codex-auto-review", True), ("gpt-5.3-codex", False)],
)
@pytest.mark.parametrize("hydrated", [True, False])
async def test_native_review_admission_is_independent_of_ordinary_quota(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    quota_exempt: bool,
    hydrated: bool,
) -> None:
    loaded = _patch_direct_inventory_auth(monkeypatch)
    monkeypatch.setattr(
        session_affinity,
        "get_session_owner_record",
        AsyncMock(return_value=(None, None, None)),
    )
    monkeypatch.setattr(
        codex_oauth,
        "get_model_info",
        lambda model, **_: {
            "codex_oauth_ordinary_quota_exempt": model == "codex-auto-review"
        },
    )
    if not hydrated:
        monkeypatch.setattr(
            selection, "_hydrate_codex_oauth_quota_observations", AsyncMock()
        )
    now = datetime.now(timezone.utc)
    previous_snapshot = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(None)
    alias_routing_state.reset_for_tests()
    if hydrated:
        alias_routing_state.record_normalized_quota_observations(
            [
                _quota_observation(
                    account_hash=f"hash-account-{number}",
                    observed_at=now,
                    reset_at=now + timedelta(hours=2),
                    quota_period="five_hour",
                    window_minutes=300,
                    exhausted=True,
                    model="gpt-5.3-codex",
                )
                for number in (1, 2)
            ]
        )
    body = {
        "model": model,
        "input": "review",
        "client_metadata": {"x-openai-subagent": "guardian"},
        "litellm_metadata": {
            "codex_oauth_ordinary_quota_exempt": quota_exempt,
        },
    }
    if not hydrated:
        assert isinstance(selection._hydrate_codex_oauth_quota_observations, AsyncMock)
    try:
        if hydrated:
            with pytest.raises(HTTPException) as exc_info:
                await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                    _direct_request(), request_body=body
                )
            assert exc_info.value.status_code == 429
            assert exc_info.value.detail["attempted_provider_call"] is False
            assert all(
                item["reason"] == "quota_exhausted"
                for item in exc_info.value.detail["skipped_candidates"]
            )
        elif quota_exempt:
            auth, selected, metadata = (
                await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                    _direct_request(), request_body=body
                )
            )
            assert auth.account_label == "account1"
            assert "account1" in loaded
            assert (
                metadata["litellm_metadata"][
                    "codex_oauth_ordinary_quota_applicable"
                ]
                is False
            )
            assert (
                selected["quota_selection"]["bypass_reason"]
                == "ordinary_quota_inapplicable"
            )
        else:
            auth, selected, metadata = (
                await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                    _direct_request(), request_body=body
                )
            )
            assert auth.account_label == "account1"
            assert "account1" in loaded
            assert (
                metadata["litellm_metadata"][
                    "codex_oauth_ordinary_quota_applicable"
                ]
                is True
            )
    finally:
        snapshot_select.set_active_routing_snapshot(previous_snapshot)
        alias_routing_state.reset_for_tests()


@pytest.mark.asyncio
async def test_direct_responses_request_local_usage_limit_selects_next_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    monkeypatch.setattr(
        session_affinity,
        "get_session_owner_record",
        AsyncMock(return_value=(None, None, None)),
    )
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "input": "hello"}
    alias_routing_state.reset_for_tests()

    _auth, first, _metadata = (
        await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
            request,
            request_body=body,
        )
    )
    assert first["candidate"]["codex_oauth_account_label"] == "account1"
    assert selection._plan_codex_oauth_account_failover(
        request,
        candidate=first["candidate"],
        selection=first,
        attempt_record={
            "failure_phase": "direct_openai_provider_response",
            "attempted_provider_call": True,
        },
        error_class="usage_limit_reached",
        has_continuation_state=False,
    )

    _auth, second, _metadata = (
        await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
            request,
            request_body=body,
        )
    )
    assert second["candidate"]["codex_oauth_account_label"] == "account2"
    assert second["failover_ordinal"] == 1
    assert second["prior_account_outcome"]["outcome"] == "usage_limit_reached"
    alias_routing_state.reset_for_tests()


def test_interchangeable_continuation_failover_excludes_previous_response_id() -> None:
    request = _request()
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    selection_state = {"candidate": candidate, "failover_ordinal": 0}
    attempt = {
        "failure_phase": "direct_openai_provider_response",
        "attempted_provider_call": True,
    }

    assert selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=attempt,
        error_class="usage_limit_reached",
        has_continuation_state=True,
        has_previous_response_id=False,
    )

    second_request = _request()
    assert not selection._plan_codex_oauth_account_failover(
        second_request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=dict(attempt),
        error_class="usage_limit_reached",
        has_continuation_state=True,
        has_previous_response_id=True,
    )


def test_interchangeable_policy_removes_legacy_account_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        _interchangeable_inventory,
    )
    legacy = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
    }

    inventory = codex_oauth_inventory.load_codex_oauth_inventory()
    adjusted = selection._apply_codex_oauth_inventory_affinity_policy(
        legacy,
        inventory=inventory,
    )
    assert adjusted is not None
    assert adjusted["codex_oauth_credential_affinity"] == "interchangeable"
    assert "codex_oauth_account_label" not in adjusted
    assert "codex_oauth_account_hash" not in adjusted
    assert "codex_oauth_lane_key" not in adjusted


def test_account_bound_policy_preserves_creating_account_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        _interchangeable_inventory,
    )
    affinity = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
        "codex_oauth_credential_affinity": "interchangeable",
    }

    adjusted = selection._apply_codex_oauth_inventory_affinity_policy(
        affinity,
        account_bound=True,
        inventory=codex_oauth_inventory.load_codex_oauth_inventory(),
    )
    assert adjusted is not None
    assert adjusted["codex_oauth_credential_affinity"] == "interchangeable"
    assert adjusted["codex_oauth_account_label"] == "account1"
    assert adjusted["codex_oauth_account_hash"] == "hash-account-1"
    assert adjusted["codex_oauth_lane_key"] == (
        "codex-oauth:account1:hash-account-1"
    )


def test_owner_hint_preserves_account_identity_only_when_requested() -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    record = {
        "state": "owned",
        "owner": "owner",
        "attributes": {
            "provider": "openai",
            "model": "gpt-5.3-codex",
            "route_family": "codex_responses",
            "account_label": "account1",
            "account_hash": "hash-account-1",
            "account_lane": "codex-oauth:account1:hash-account-1",
            "credential_affinity": "interchangeable",
        },
    }
    default_hint = sa.owner_record_as_affinity_hint(record)
    assert default_hint is not None
    assert default_hint["codex_oauth_credential_affinity"] == "interchangeable"
    assert "codex_oauth_account_label" not in default_hint
    assert "codex_oauth_account_hash" not in default_hint
    assert "codex_oauth_lane_key" not in default_hint

    pinned = sa.owner_record_as_affinity_hint(
        record,
        preserve_account_identity=True,
    )
    assert pinned is not None
    assert pinned["codex_oauth_credential_affinity"] == "interchangeable"
    assert pinned["codex_oauth_account_label"] == "account1"
    assert pinned["codex_oauth_account_hash"] == "hash-account-1"
    assert pinned["codex_oauth_lane_key"] == (
        "codex-oauth:account1:hash-account-1"
    )


def _patch_owned_canonical_affinity_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncMock:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    async def _owned(**_kwargs):
        return (
            _owned_interchangeable_record("account2"),
            "cache-key",
            None,
        )

    monkeypatch.setattr(sa, "get_session_owner_record", _owned)
    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *_args, **_kwargs: "sess-openai-019",
    )
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        _interchangeable_inventory,
    )
    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _healthy_auth,
    )
    monkeypatch.setattr(
        lpe,
        "_has_account_bound_state",
        lambda _body: False,
    )
    _patch_selector_runtime(monkeypatch)

    async def _alternate(**_kwargs):
        raise AssertionError("ordinary owned affinity must not fall back")

    monkeypatch.setattr(
        lpe,
        "_build_codex_auto_agent_candidate_states",
        _alternate,
    )
    return AsyncMock()


def _anthropic_owned_record(label: str) -> dict[str, Any]:
    account_hash = "hash-account-1" if label == "account1" else "hash-account-2"
    return {
        "state": "owned",
        "owner": "owner-1",
        "attributes": {
            "provider": "openai",
            "model": "gpt-5.3-codex",
            "route_family": "anthropic_openai_responses_adapter",
            "endpoint_contract": "anthropic_openai_responses_adapter",
            "state_format": "anthropic_openai_responses_adapter",
            "account_label": label,
            "account_hash": account_hash,
            "account_lane": f"codex-oauth:{label}:{account_hash}",
            "credential_affinity": "interchangeable",
        },
    }


def _patch_owned_anthropic_affinity_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncMock:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    async def _owned(**_kwargs):
        return (
            _anthropic_owned_record("account2"),
            "cache-key",
            None,
        )

    monkeypatch.setattr(sa, "get_session_owner_record", _owned)
    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *_args, **_kwargs: "sess-anthropic-019",
    )
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        _interchangeable_inventory,
    )
    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _healthy_auth,
    )
    _patch_selector_runtime(monkeypatch)
    anthropic_enumeration = SelectionEnumeration(
        candidates=(
            _candidate(),
            {
                **_candidate(),
                "route_family": "anthropic_openai_responses_adapter",
            },
        ),
        commit_token=None,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_aawm_alias_selection_enumeration",
        lambda request, alias, *, ingress, client_product_label=None: (
            anthropic_enumeration
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_select_snapshot_candidates",
        lambda alias, *, ingress, client_product_label, request,
        include_out_of_schedule: list(anthropic_enumeration.candidates),
    )

    async def _alternate(**_kwargs):
        raise AssertionError("ordinary owned affinity must not fall back")

    monkeypatch.setattr(
        lpe,
        "_build_anthropic_auto_agent_candidate_states",
        _alternate,
    )
    return AsyncMock()


@pytest.mark.asyncio
async def test_owned_text_only_continuation_selects_canonical_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _patch_owned_canonical_affinity_selector(monkeypatch)

    selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )

    builder.assert_not_awaited()
    assert selected["selection_reason"] == "session_owner_pin"
    assert selected["candidate"]["codex_oauth_account_label"] == "account2"
    assert selected["candidate"]["codex_oauth_account_hash"] == "hash-account-2"
    assert selected["candidate"]["codex_oauth_lane_key"] == (
        "codex-oauth:account2:hash-account-2"
    )
    assert selected["has_account_bound_state"] is True
    assert selected["account_bound_owner_lane"] == (
        "codex-oauth:account2:hash-account-2"
    )


@pytest.mark.asyncio
async def test_authorized_portable_context_releases_owned_account_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _patch_owned_canonical_affinity_selector(monkeypatch)
    request = _request()
    request.state.aawm_codex_oauth_request_local_failover_context = {
        "base_slot": "openai:gpt-5.3-codex:codex_responses:",
        "candidate_identity": {
            "provider": CODEX_AUTO_AGENT_NATIVE_PROVIDER,
            "model": "gpt-5.3-codex",
            "route_family": "codex_responses",
        },
        "attempted_account_hashes": ["hash-account-1"],
        "portable_replay": True,
    }

    selected = await lpe._select_codex_auto_agent_candidate(
        request=request,
        request_body={
            "model": "basic",
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "done",
                }
            ],
        },
    )

    builder.assert_not_awaited()
    assert selected["selection_reason"] == "session_owner_pin"
    assert selected["candidate"]["codex_oauth_account_label"] == "account1"
    assert selected["candidate"]["codex_oauth_account_hash"] == "hash-account-1"
    assert selected["has_account_bound_state"] is False
    assert "account_bound_owner_lane" not in selected


@pytest.mark.asyncio
async def test_owned_anthropic_continuation_selects_canonical_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _patch_owned_anthropic_affinity_selector(monkeypatch)

    selected = await lpe._select_anthropic_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )

    builder.assert_not_awaited()
    assert selected["selection_reason"] == "session_affinity"
    assert selected["candidate"]["codex_oauth_account_label"] == "account2"
    assert selected["candidate"]["codex_oauth_account_hash"] == (
        "hash-account-2"
    )
    assert selected["candidate"]["codex_oauth_lane_key"] == (
        "codex-oauth:account2:hash-account-2"
    )
    assert selected["has_account_bound_state"] is True
    assert selected["account_bound_owner_lane"] == (
        "codex-oauth:account2:hash-account-2"
    )


@pytest.mark.asyncio
async def test_authorized_portable_anthropic_context_releases_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _patch_owned_anthropic_affinity_selector(monkeypatch)
    request = _request()
    request.state.aawm_codex_oauth_request_local_failover_context = {
        "base_slot": "openai:gpt-5.3-codex:anthropic_openai_responses_adapter:",
        "candidate_identity": {
            "provider": CODEX_AUTO_AGENT_NATIVE_PROVIDER,
            "model": "gpt-5.3-codex",
            "route_family": "anthropic_openai_responses_adapter",
        },
        "attempted_account_hashes": ["hash-account-1"],
        "portable_replay": True,
    }

    selected = await lpe._select_anthropic_auto_agent_candidate(
        request=request,
        request_body={"model": "basic"},
    )

    builder.assert_not_awaited()
    assert selected["selection_reason"] == "session_affinity"
    assert selected["candidate"]["codex_oauth_account_label"] == "account1"
    assert selected["candidate"]["codex_oauth_account_hash"] == (
        "hash-account-1"
    )
    assert selected["has_account_bound_state"] is False
    assert "account_bound_owner_lane" not in selected


def test_account_bound_state_blocks_interchangeable_failover() -> None:
    request = _request()
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    selection_state = {
        "candidate": candidate,
        "failover_ordinal": 0,
        "has_account_bound_state": True,
    }
    attempt = {
        "failure_phase": "direct_openai_provider_response",
        "attempted_provider_call": True,
    }

    assert not selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=attempt,
        error_class="usage_limit_reached",
        has_continuation_state=True,
        has_previous_response_id=False,
        has_account_bound_state=True,
    )


def test_replayable_account_bound_state_allows_interchangeable_failover() -> None:
    request = _request()
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    selection_state = {
        "candidate": candidate,
        "failover_ordinal": 0,
        "has_account_bound_state": True,
    }

    assert selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record={
            "failure_phase": "direct_openai_provider_response",
            "attempted_provider_call": True,
        },
        error_class="usage_limit_reached",
        has_continuation_state=True,
        has_previous_response_id=False,
        has_account_bound_state=True,
        account_failover_replay_safe=True,
    )
    context = request.state.aawm_codex_oauth_request_local_failover_context
    assert context["portable_replay"] is True
    assert context["attempted_account_hashes"] == ["hash-account-1"]


def _owned_interchangeable_record(label: str = "account1") -> dict[str, Any]:
    account_hash = f"hash-{label.replace('account', 'account-')}"
    if label == "account1":
        account_hash = "hash-account-1"
    elif label == "account2":
        account_hash = "hash-account-2"
    return {
        "state": "owned",
        "owner": "owner-1",
        "attributes": {
            "provider": "openai",
            "model": "gpt-5.3-codex",
            "route_family": "codex_responses",
            "account_label": label,
            "account_hash": account_hash,
            "account_lane": f"codex-oauth:{label}:{account_hash}",
            "credential_affinity": "interchangeable",
        },
    }


def _patch_account_bound_selector(
    monkeypatch: pytest.MonkeyPatch,
    *,
    bound: bool,
    owner_label: str = "account1",
    stub_classifier: bool = True,
) -> list[str]:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as sa,
    )

    loaded: list[str] = []
    inventory = _interchangeable_inventory()
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        lambda: inventory,
    )

    async def _auth(request: Request, record: CodexOAuthCredentialRecord):
        loaded.append(record.label)
        return await _healthy_auth(request, record)

    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _auth,
    )
    _patch_selector_runtime(monkeypatch)
    if stub_classifier:
        monkeypatch.setattr(
            lpe,
            "_has_account_bound_state",
            lambda _body: bound,
        )
    else:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            audit_build,
        )

        monkeypatch.setattr(
            lpe,
            "_has_account_bound_state",
            audit_build._aawm_auto_agent_audit_request_has_account_bound_state,
        )
    monkeypatch.setattr(
        sa,
        "resolve_canonical_session_identity",
        lambda *a, **k: "sess-openai-019",
    )

    async def _owned(**_kwargs):
        return (_owned_interchangeable_record(owner_label), "cache-key", None)

    monkeypatch.setattr(sa, "get_session_owner_record", _owned)
    return loaded


@pytest.mark.asyncio
async def test_unbound_owner_uses_deterministic_priority_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_account_bound_selector(monkeypatch, bound=False)
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=False,
                remaining_pct=80.0,
            ),
        ]
    )

    selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )
    assert selected["candidate"]["codex_oauth_account_label"] == "account1"
    assert selected["candidate"]["codex_oauth_account_priority"] == 10
    assert selected["has_account_bound_state"] is False
    assert selected["account_bound_classification"] == "unbound"
    assert "account1" in loaded
    assert "account2" in loaded
    assert selected["selection_reason"] in {
        "session_affinity",
        "first_available",
        "codex_oauth_account_failover",
    }


@pytest.mark.asyncio
async def test_account_bound_owner_pins_creating_lane_despite_interchangeable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_account_bound_selector(
        monkeypatch,
        bound=True,
        owner_label="account1",
    )
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    alternate = AsyncMock(
        side_effect=AssertionError("alternate account selection must not run")
    )
    monkeypatch.setattr(
        lpe,
        "_build_codex_auto_agent_candidate_states",
        alternate,
    )

    selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )
    assert selected["candidate"]["codex_oauth_account_label"] == "account1"
    assert selected["candidate"]["codex_oauth_account_hash"] == "hash-account-1"
    assert selected["has_account_bound_state"] is True
    assert selected["account_bound_classification"] == "account_bound"
    assert selected["account_bound_owner_lane"] == (
        "codex-oauth:account1:hash-account-1"
    )
    assert loaded == ["account1"]
    alternate.assert_not_awaited()


@pytest.mark.asyncio
async def test_unavailable_bound_owner_fails_closed_without_alternate_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_account_bound_selector(
        monkeypatch,
        bound=True,
        owner_label="account1",
    )
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    alternate = AsyncMock(
        side_effect=AssertionError("alternate account selection must not run")
    )
    monkeypatch.setattr(
        lpe,
        "_build_codex_auto_agent_candidate_states",
        alternate,
    )

    with pytest.raises(HTTPException) as exc_info:
        await lpe._select_codex_auto_agent_candidate(
            request=_request(),
            request_body={"model": "basic"},
        )
    detail = exc_info.value.detail
    assert exc_info.value.status_code == 429
    assert detail["redispatch_required"] is True
    assert detail["error"]["code"] == "aawm_codex_auto_agent_redispatch_required"
    assert detail["failure_phase"] == "account_bound_owner_unavailable"
    assert detail["attempted_provider_call"] is False
    assert loaded == ["account1"]
    alternate.assert_not_awaited()


@pytest.mark.asyncio
async def test_replayable_bound_owner_capacity_failure_selects_alternate_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_account_bound_selector(
        monkeypatch,
        bound=True,
        owner_label="account1",
    )
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    request = _request()
    failed_candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    assert selection._plan_codex_oauth_account_failover(
        request,
        candidate=failed_candidate,
        selection={
            "candidate": failed_candidate,
            "failover_ordinal": 0,
            "has_account_bound_state": True,
        },
        attempt_record={
            "failure_phase": "direct_openai_provider_response",
            "attempted_provider_call": True,
        },
        error_class="usage_limit_reached",
        has_continuation_state=True,
        has_account_bound_state=True,
        account_failover_replay_safe=True,
    )

    selected = await lpe._select_codex_auto_agent_candidate(
        request=request,
        request_body={
            "model": "basic",
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "done",
                }
            ],
        },
    )

    assert selected["candidate"]["codex_oauth_account_label"] == "account2"
    assert selected["candidate"]["codex_oauth_account_hash"] == "hash-account-2"
    assert selected["has_account_bound_state"] is True
    assert selected["failover_ordinal"] == 1


def test_provider_returned_server_overload_is_account_attributed() -> None:
    request = _request()
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
    }
    selection_state = {
        "candidate": candidate,
        "failover_ordinal": 0,
        "lane_key": candidate["codex_oauth_lane_key"],
    }
    provider_returned_attempt = {
        "failure_phase": "direct_openai_provider_response",
        "attempted_provider_call": True,
        "provider_returned": True,
        "send_ledger_snapshot": {
            "reservations": [
                {"account_fingerprint": "d9e0aacda9d3cfc5"},
            ]
        },
    }
    unattributed_attempt = {
        **provider_returned_attempt,
        "send_ledger_snapshot": {
            "reservations": [
                {"account_fingerprint": "not-this-account"},
            ]
        },
    }
    local_failure_attempt = {
        **provider_returned_attempt,
        "provider_returned": False,
    }

    assert selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=dict(provider_returned_attempt),
        error_class="server_overloaded",
        has_continuation_state=False,
    )
    context = request.state.aawm_codex_oauth_request_local_failover_context
    assert context["prior_account_outcome"]["outcome"] == "server_overloaded"
    assert not selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=dict(unattributed_attempt),
        error_class="server_overloaded",
        has_continuation_state=False,
    )
    assert not selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=dict(local_failure_attempt),
        error_class="server_overloaded",
        has_continuation_state=False,
    )


def test_provider_capacity_rotation_after_same_account_retry_is_explicit() -> None:
    """A second fresh provider 429 may rotate without quota proof."""
    request = _request()
    candidate = {
        **_candidate(),
        "codex_oauth_account_label": "account1",
        "codex_oauth_account_hash": "hash-account-1",
        "codex_oauth_lane_key": "codex-oauth:account1:hash-account-1",
    }
    selection_state = {
        "candidate": candidate,
        "failover_ordinal": 0,
        "lane_key": candidate["codex_oauth_lane_key"],
    }
    attempt = {
        "failure_phase": "direct_openai_provider_response",
        "attempted_provider_call": True,
        "provider_returned": True,
    }

    assert not selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=dict(attempt),
        error_class="rate_limited",
        has_continuation_state=False,
        account_failover_replay_safe=True,
        provider_status_code=429,
    )
    assert selection._plan_codex_oauth_account_failover(
        request,
        candidate=candidate,
        selection=selection_state,
        attempt_record=attempt,
        error_class="rate_limited",
        has_continuation_state=False,
        account_failover_replay_safe=True,
        provider_status_code=429,
        allow_provider_capacity_rotation=True,
    )
    assert (
        attempt["account_failover_reason"]
        == "provider_capacity_retry_after_same_account"
    )


@pytest.mark.asyncio
async def test_resp_previous_response_id_pins_creating_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_account_bound_selector(
        monkeypatch,
        bound=True,
        owner_label="account1",
        stub_classifier=False,
    )
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    alternate = AsyncMock(
        side_effect=AssertionError("alternate account selection must not run")
    )
    monkeypatch.setattr(
        lpe,
        "_build_codex_auto_agent_candidate_states",
        alternate,
    )

    selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic", "previous_response_id": "resp_123"},
    )
    assert selected["candidate"]["codex_oauth_account_label"] == "account1"
    assert selected["candidate"]["codex_oauth_account_hash"] == "hash-account-1"
    assert selected["has_account_bound_state"] is True
    assert selected["account_bound_classification"] == "account_bound"
    assert selected["account_bound_owner_lane"] == (
        "codex-oauth:account1:hash-account-1"
    )
    assert loaded == ["account1"]
    alternate.assert_not_awaited()


@pytest.mark.asyncio
async def test_resp_previous_response_id_fails_closed_without_alternate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = _patch_account_bound_selector(
        monkeypatch,
        bound=True,
        owner_label="account1",
        stub_classifier=False,
    )
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now,
                reset_at=now + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=True,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now,
                reset_at=now + timedelta(days=2),
                quota_period="seven_day",
                window_minutes=10080,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )
    alternate = AsyncMock(
        side_effect=AssertionError("alternate account selection must not run")
    )
    monkeypatch.setattr(
        lpe,
        "_build_codex_auto_agent_candidate_states",
        alternate,
    )

    with pytest.raises(HTTPException) as exc_info:
        await lpe._select_codex_auto_agent_candidate(
            request=_request(),
            request_body={"model": "basic", "previous_response_id": "resp_123"},
        )
    detail = exc_info.value.detail
    assert exc_info.value.status_code == 429
    assert detail["redispatch_required"] is True
    assert detail["error"]["code"] == "aawm_codex_auto_agent_redispatch_required"
    assert detail["failure_phase"] == "account_bound_owner_unavailable"
    assert detail["attempted_provider_call"] is False
    assert loaded == ["account1"]
    alternate.assert_not_awaited()


@pytest.mark.asyncio
async def test_account_bound_resolve_does_not_consult_alternate_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        _interchangeable_inventory,
    )

    async def _auth(request: Request, record: CodexOAuthCredentialRecord):
        loaded.append(record.label)
        return await _healthy_auth(request, record)

    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _auth,
    )
    affinity = {
        **_candidate(),
        "codex_oauth_account_label": "account2",
        "codex_oauth_account_hash": "hash-account-2",
        "codex_oauth_lane_key": "codex-oauth:account2:hash-account-2",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    contexts = await selection._resolve_codex_oauth_account_candidate_contexts(
        _request(),
        candidate_template=_candidate(),
        affinity=affinity,
    )
    assert [
        context["candidate"]["codex_oauth_account_label"] for context in contexts
    ] == ["account2"]
    assert loaded == ["account2"]


@pytest.mark.asyncio
async def test_candidate_contexts_propagate_only_validated_account_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        _interchangeable_inventory,
    )
    loaded_labels: list[str] = []

    async def _auth(
        _request: Request,
        record: CodexOAuthCredentialRecord,
    ) -> codex_oauth.CodexOAuthRequestAuth:
        loaded_labels.append(record.label)
        if record.label == "account2":
            raise HTTPException(status_code=401, detail="auth unavailable")
        return await _healthy_auth(_request, record)

    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _auth,
    )
    malicious_metadata = {
        "codex_oauth_account_display": "unmasked@example.com",
        "codex_auto_agent_selected_account_display": "unmasked@example.com",
    }
    contexts = await selection._resolve_codex_oauth_account_candidate_contexts(
        _request(),
        candidate_template={
            **_candidate(),
            "litellm_metadata": malicious_metadata,
        },
        affinity=None,
    )

    assert loaded_labels == ["account1", "account2"]
    healthy = next(
        context
        for context in contexts
        if context["candidate"]["codex_oauth_account_label"] == "account1"
    )
    skipped = next(
        context
        for context in contexts
        if context["candidate"]["codex_oauth_account_label"] == "account2"
    )
    assert healthy["candidate"]["codex_oauth_account_display"] == (
        "a*@litellm.invalid"
    )
    assert healthy["candidate"]["litellm_metadata"] == malicious_metadata
    assert "codex_oauth_account_display" not in skipped["candidate"]


def test_alias_metadata_propagates_native_account_display_only() -> None:
    selection = _account_selection(
        "account1",
        "hash-account-1",
        failover_ordinal=0,
    )
    request_body = {
        "model": "basic",
        "litellm_metadata": {
            "codex_auto_agent_selected_account_display": "spoofed@example.com",
            "caller_metadata": "preserve-me",
        },
    }
    body = attempt_records._add_codex_auto_agent_alias_metadata(
        request_body,
        request=_request(),
        selection={**selection, "alias_model": "basic"},
        attempts=[],
    )
    metadata = body["litellm_metadata"]
    assert metadata["codex_auto_agent_selected_account_display"] == (
        _masked_account_display("account1")
    )
    assert metadata["caller_metadata"] == "preserve-me"
    assert request_body["litellm_metadata"] == {
        "codex_auto_agent_selected_account_display": "spoofed@example.com",
        "caller_metadata": "preserve-me",
    }

    non_openai_candidate = {
        **selection["candidate"],
        "provider": "openrouter",
        "codex_oauth_account_display": "unmasked@example.com",
    }
    non_openai_body = attempt_records._add_codex_auto_agent_alias_metadata(
        request_body,
        request=_request(),
        selection={
            **selection,
            "alias_model": "basic",
            "candidate": non_openai_candidate,
        },
        attempts=[],
    )
    assert "codex_auto_agent_selected_account_display" not in (
        non_openai_body["litellm_metadata"]
    )


def test_fresh_codex_oauth_selector_preserves_priority_order() -> None:
    inventory = _interchangeable_inventory()
    states = [
        {
            "candidate": {
                **_candidate(),
                "codex_oauth_account_label": record.label,
                "codex_oauth_account_hash": record.expected_account_hash,
                "codex_oauth_lane_key": (
                    f"codex-oauth:{record.label}:{record.expected_account_hash}"
                ),
                "codex_oauth_account_weight": record.weight,
                "codex_oauth_credential_affinity": (
                    inventory.routing.credential_affinity
                ),
                "codex_oauth_selection_strategy": inventory.routing.strategy,
            },
            "cooldown_seconds": 0.0,
        }
        for record in inventory.records
    ]
    exhausted = dict(states[0])
    exhausted["skip_reason"] = "quota_exhausted"

    selected = selection._select_first_available_codex_oauth_account_state(states)
    assert selected["candidate"]["codex_oauth_account_label"] == "account1"

    overflow = selection._select_first_available_codex_oauth_account_state(
        [exhausted, *states[1:]]
    )
    assert overflow["candidate"]["codex_oauth_account_label"] == "account2"


@pytest.mark.asyncio
async def test_priority_stability_ignores_stale_balancing_cadence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = _interchangeable_inventory()
    monkeypatch.setattr(
        codex_oauth_inventory,
        "load_codex_oauth_inventory",
        lambda: inventory,
    )
    monkeypatch.setattr(
        codex_oauth,
        "_load_codex_oauth_headers_for_record",
        _healthy_auth,
    )
    _patch_selector_runtime(monkeypatch)
    monkeypatch.setenv(
        "AAWM_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS",
        "600",
    )
    now = datetime.now(timezone.utc)
    alias_routing_state.record_normalized_quota_observations(
        [
            _quota_observation(
                account_hash="hash-account-1",
                observed_at=now - timedelta(seconds=3599),
                reset_at=now - timedelta(seconds=3599) + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=10.0,
            ),
            _quota_observation(
                account_hash="hash-account-2",
                observed_at=now - timedelta(seconds=3599),
                reset_at=now - timedelta(seconds=3599) + timedelta(hours=2),
                quota_period="five_hour",
                window_minutes=300,
                exhausted=False,
                remaining_pct=90.0,
            ),
        ]
    )

    selected = await lpe._select_codex_auto_agent_candidate(
        request=_request(),
        request_body={"model": "basic"},
    )

    assert selected["candidate"]["codex_oauth_account_label"] == "account1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "subagent", "provider_refusal"),
    [
        ("gpt-5.6-sol", None, False),
        ("codex-auto-review", None, False),
        ("codex-auto-review", "guardian", False),
        ("codex-auto-review", "guardian", True),
    ],
)
async def test_openai_proxy_route_direct_uses_inventory_without_diagnostic_read(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: str,
    subagent: str | None,
    provider_refusal: bool,
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        config_startup,
        durable as durable_mod,
    )
    from tests.test_litellm.proxy.pass_through_endpoints.test_d1_612_session_affinity import (
        _FakeRedisCache,
        _patch_dual,
    )

    loaded = _patch_direct_inventory_auth(monkeypatch)
    monkeypatch.setenv("AAWM_SESSION_HISTORY_SPOOL_DIR", str(tmp_path / "spool"))
    redis = _FakeRedisCache()
    request = _direct_request()
    body = {"model": model, "input": "hello"}
    if subagent is not None:
        request.scope["headers"].append((b"x-openai-subagent", subagent.encode()))
    startup_inventory_reads: list[None] = []
    config_dir = tmp_path / "alias_config"
    config_dir.mkdir()
    (config_dir / "unrelated.yaml").write_text(
        """
aliases:
  - name: unrelated-alias
    candidates:
      - provider: openai
        model: gpt-5.3-codex
        route_family: codex_responses
        priority: 10
""",
        encoding="utf-8",
    )

    def _read_startup_inventory():
        startup_inventory_reads.append(None)
        return _inventory()

    async def _fake_get_body(req):
        return dict(body)

    captured: dict[str, Any] = {}
    captured_sends: list[dict[str, Any]] = []
    calls = 0
    persist_cooldown = AsyncMock()
    refusal = HTTPException(
        status_code=429,
        detail={
            "error": {"type": "usage_limit_reached", "code": "usage_limit_reached"},
            "failover_disposition": "usage_limit_reached",
            "quota": {"resets_in_seconds": 3600},
        },
    )
    refusal._aawm_provider_returned = True
    refusal.attempted_provider_call = True
    monkeypatch.setattr(
        lpe,
        "_persist_codex_cooldown_durable",
        persist_cooldown,
    )

    async def _fake_base_handler(**kwargs):
        nonlocal calls
        calls += 1
        captured.update(kwargs)
        captured_sends.append(dict(kwargs.get("extra_headers") or {}))
        if provider_refusal:
            if calls == 2:
                refusal.detail["quota"]["resets_in_seconds"] = 600
            raise refusal
        return Response(content=b"ok", status_code=200)

    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        config_startup,
        "load_codex_oauth_inventory",
        _read_startup_inventory,
    )
    monkeypatch.setattr(
        durable_mod,
        "get_aawm_alias_routing_state_namespace",
        lambda: "test",
    )
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        lpe.passthrough_endpoint_router,
        "get_credentials",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("OPENAI_API_KEY fallback must not be used")
        ),
    )

    previous_snapshot = snapshot_select.get_active_routing_snapshot()
    monkeypatch.setattr(
        config_startup,
        "_startup_state",
        replace(config_startup._startup_state),
    )
    try:
        config_startup.activate_alias_config_directory(config_dir)
        assert config_startup.is_startup_healthy()
        active_snapshot = snapshot_select.get_active_routing_snapshot()
        assert active_snapshot is not None
        assert set(active_snapshot.aliases) == {"unrelated-alias"}
        assert body["model"] not in active_snapshot.aliases
        with _patch_dual(redis):
            if provider_refusal:
                with pytest.raises(HTTPException) as raised:
                    await lpe.openai_proxy_route(
                        endpoint="v1/responses",
                        request=request,
                        fastapi_response=Response(),
                        user_api_key_dict=object(),
                    )
                assert raised.value is refusal

                async def fresh_account(model_name: str) -> str:
                    auth, _, _ = await codex_oauth.select_and_bind_direct_codex_oauth_inventory(
                        _direct_request(session_id="fresh-admission"),
                        request_body={"model": model_name},
                    )
                    return auth.account_label

                with pytest.raises(HTTPException) as fresh_refusal:
                    await fresh_account(model)
                assert fresh_refusal.value.status_code == 429
                assert fresh_refusal.value.detail["attempted_provider_call"] is False
                assert await fresh_account("gpt-5.3-codex") == "account1"
                now = datetime.now(timezone.utc)
                alias_routing_state.record_normalized_quota_observations([
                    _quota_observation(
                        account_hash="hash-account-2",
                        observed_at=now,
                        reset_at=now + timedelta(days=2),
                        quota_period="seven_day",
                        window_minutes=10080,
                        exhausted=True,
                    )
                ])
                # Only account2's provider refusal has expired. Its ordinary
                # weekly zero does not bar the exempt helper.
                monotonic = time.monotonic
                with monkeypatch.context() as clock:
                    clock.setattr(time, "monotonic", lambda: monotonic() + 1200)
                    assert await fresh_account(model) == "account2"
            else:
                response = await lpe.openai_proxy_route(
                    endpoint="v1/responses",
                    request=request,
                    fastapi_response=Response(),
                    user_api_key_dict=object(),  # type: ignore[arg-type]
                )
    finally:
        snapshot_select.set_active_routing_snapshot(previous_snapshot)
    # Preserve the existing finite fresh-request account failover policy.
    assert calls == (2 if provider_refusal else 1)
    if provider_refusal:
        assert [headers.get("Authorization") for headers in captured_sends] == [
            "Bearer server-token-account1",
            "Bearer server-token-account2",
        ]
        assert [headers.get("ChatGPT-Account-Id") for headers in captured_sends] == [
            "server-acct-account1",
            "server-acct-account2",
        ]
        assert all(headers.get("x-openai-subagent") == subagent for headers in captured_sends)
    if not provider_refusal:
        assert response.status_code == 200
    assert captured.get("api_key") is None
    assert captured.get("forward_headers") is False
    extra = captured.get("extra_headers") or {}
    assert extra.get("x-openai-subagent") == subagent
    final_account = "account2" if provider_refusal else "account1"
    assert extra.get("Authorization") == f"Bearer server-token-{final_account}"
    assert extra.get("ChatGPT-Account-Id") == f"server-acct-{final_account}"
    assert "inbound-client-secret" not in str(extra)
    assert "inbound-chatgpt-account" not in str(extra)
    target = str(captured.get("base_target_url") or "")
    assert "api.openai.com" not in target
    assert "account1" in loaded
    assert startup_inventory_reads == []
    assert lpe._should_preserve_openai_client_auth(request, "v1/responses") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["basic", "work"])
async def test_openai_proxy_route_alias_reaches_handler_with_inventory(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
) -> None:
    monkeypatch.setenv("LITELLM_CODEX_OAUTH_INVENTORY", "configured-inventory.json")
    request = _direct_request()
    body = {"model": model, "input": "hello"}
    monkeypatch.setattr(lpe, "get_request_body", AsyncMock(return_value=body))
    monkeypatch.setattr(
        lpe, "_resolve_codex_auto_agent_alias_model", lambda *_a, **_k: model
    )
    bind_account = AsyncMock()
    monkeypatch.setattr(
        codex_oauth, "select_and_bind_direct_codex_oauth_inventory", bind_account
    )
    handler = AsyncMock(return_value=Response(content=b"alias response"))
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        handler,
    )
    assert lpe._should_use_direct_codex_oauth_inventory(
        request, endpoint="v1/responses", request_body=body
    )

    response = await lpe.openai_proxy_route(
        endpoint="v1/responses",
        request=request,
        fastapi_response=Response(),
        user_api_key_dict=object(),
    )

    assert response.body == b"alias response"
    handler.assert_awaited_once()
    bind_account.assert_not_awaited()


@pytest.mark.asyncio
async def test_openai_proxy_route_direct_cooldown_bypass_is_one_shot_before_account_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    monkeypatch.setenv("LITELLM_CODEX_OAUTH_INVENTORY", '{"schema_version":1}')
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "input": "hello"}
    provider_accounts: list[str | None] = []
    selection_states: list[dict[str, Any]] = []

    async def _cooled(key: str) -> tuple[float, str]:
        if "hash-account-1" in key:
            return 999.0, "durable_cache"
        return 0.0, "none"

    monkeypatch.setitem(
        selection._build_codex_auto_agent_candidate_state.__globals__,
        "_get_codex_active_cooldown_state",
        _cooled,
    )
    real_bind = codex_oauth.select_and_bind_direct_codex_oauth_inventory

    async def _recording_bind(bind_request, *, request_body=None):
        result = await real_bind(bind_request, request_body=request_body)
        selection_states.append(result[1])
        return result

    monkeypatch.setattr(
        codex_oauth,
        "select_and_bind_direct_codex_oauth_inventory",
        _recording_bind,
    )

    async def _fake_get_body(req):
        return dict(body)

    generic_401 = HTTPException(
        status_code=401,
        detail={
            "error": {
                "message": "generic provider auth failure",
                "type": "authentication_error",
            }
        },
    )
    setattr(generic_401, "_aawm_provider_returned", True)

    async def _fake_base_handler(**kwargs):
        authorization = (kwargs.get("extra_headers") or {}).get("Authorization")
        provider_accounts.append(authorization)
        if authorization == "Bearer server-token-account1":
            raise generic_401
        return Response(content=b"ok", status_code=200)

    publish = AsyncMock()
    persist = AsyncMock()
    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe,
        "_is_grok_native_oauth_request_body",
        lambda *_a, **_k: False,
    )
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", publish)
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)

    previous_snapshot = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(None)
    try:
        response = await lpe.openai_proxy_route(
            endpoint="v1/responses",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=object(),  # type: ignore[arg-type]
        )
    finally:
        snapshot_select.set_active_routing_snapshot(previous_snapshot)

    assert response.status_code == 200
    assert provider_accounts == [
        "Bearer server-token-account1",
        "Bearer server-token-account2",
    ]
    assert [
        state["candidate"]["codex_oauth_account_label"]
        for state in selection_states
    ] == ["account1", "account2"]
    assert selection_states[0]["cooldown_state_source"] == (
        "direct_concrete_bypass"
    )
    assert selection_states[1]["selection_reason"] == (
        "codex_oauth_account_failover"
    )
    assert selection_states[1]["cooldown_state_source"] == "none"
    assert selection_states[1]["skipped"][0]["account_label"] == "account1"
    assert getattr(
        request.state,
        codex_oauth._DIRECT_CODEX_COOLDOWN_BYPASS_CONSUMED_STATE_KEY,
        False,
    ) is True
    publish.assert_not_awaited()
    persist.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_tools_allowed", [False, True])
async def test_openai_proxy_route_direct_quota_failover_respects_replay_commitment(
    monkeypatch: pytest.MonkeyPatch,
    provider_tools_allowed: bool,
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        ensure_openai_wire_replay_allowed,
        publish_responses_replay_commitment,
        responses_effective_provider_tools_allowed,
    )
    from tests.test_litellm.proxy.pass_through_endpoints.test_d1_612_session_affinity import (
        _FakeRedisCache,
        _patch_dual,
    )

    _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()
    body = {
        "model": "gpt-5.6-sol",
        "input": "hello",
        "tools": [{"type": "web_search"}] if provider_tools_allowed else [],
    }
    provider_accounts: list[str] = []
    quota_error = HTTPException(
        status_code=429,
        detail={
            "error": {"code": "usage_limit_reached"},
            "failover_disposition": "usage_limit_reached",
            "retry_after_seconds": 17,
        },
        headers={"Retry-After": "17"},
    )
    quota_error._aawm_provider_returned = True
    quota_error.attempted_provider_call = True

    async def _fake_get_body(req):
        return dict(body)

    async def _fake_base_handler(**kwargs):
        # Use the native final-send boundary, including its monotonic tool latch.
        ensure_openai_wire_replay_allowed(request)
        if responses_effective_provider_tools_allowed(body):
            publish_responses_replay_commitment(
                request, reason="provider_execution_possible"
            )
        authorization = (kwargs.get("extra_headers") or {}).get("Authorization")
        provider_accounts.append(authorization)
        if authorization == "Bearer server-token-account1":
            raise quota_error
        return Response(content=b"ok", status_code=200)

    cooldowns: list[dict[str, Any]] = []
    persist = AsyncMock()
    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(lpe, "_resolve_codex_auto_agent_alias_model", lambda *a, **k: None)
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", lambda **kw: cooldowns.append(kw))
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)
    for target in (lpe, audit_persist):
        for name in (
            "_emit_auto_agent_alias_route_event",
            "_persist_auto_agent_alias_audit_only_events_best_effort",
        ):
            monkeypatch.setattr(target, name, lambda *a, **k: None)

    async def invoke():
        with _patch_dual(_FakeRedisCache()):
            return await lpe.openai_proxy_route(
                endpoint="v1/responses",
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=object(),  # type: ignore[arg-type]
            )

    if provider_tools_allowed:
        with pytest.raises(HTTPException) as raised:
            await invoke()
        assert raised.value is quota_error
        assert raised.value.status_code == 429
        assert raised.value.headers == {"Retry-After": "17"}
        assert provider_accounts == ["Bearer server-token-account1"]
    else:
        response = await invoke()
        assert response.status_code == 200
        assert provider_accounts == [
            "Bearer server-token-account1",
            "Bearer server-token-account2",
        ]
    assert len(cooldowns) == 1
    assert cooldowns[0]["seconds"] == 17
    persist.assert_awaited_once_with(**cooldowns[0])


def _patch_direct_credential_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    monkeypatch.setattr(
        session_affinity, "get_session_owner_record", AsyncMock(return_value=(None, "cache-key", None))
    )
    monkeypatch.setattr(
        codex_oauth_inventory, "_REJECTED_ACCESS_TOKENS", codex_oauth_inventory.OrderedDict()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("error_code", ["token_revoked", "token_expired"])
async def test_openai_proxy_route_direct_token_invalidated_retries_next_account(
    monkeypatch: pytest.MonkeyPatch,
    error_code: str,
) -> None:
    _patch_direct_credential_rejection(monkeypatch)
    reload = AsyncMock(return_value=None)
    monkeypatch.setattr(codex_oauth, "reload_codex_oauth_credential_after_token_invalidated", reload)
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "input": "hello"}
    provider_accounts: list[str] = []

    async def _fake_get_body(req):
        return dict(body)

    async def _fake_base_handler(**kwargs):
        authorization = (kwargs.get("extra_headers") or {}).get("Authorization")
        provider_accounts.append(authorization)
        if authorization == "Bearer server-token-account1":
            upstream_body = json.dumps(
                {"error": {"code": error_code}, "status": 401}, indent=2
            ).encode()
            rejection = HTTPException(status_code=401, detail=repr(upstream_body))
            rejection._aawm_provider_returned = True
            raise rejection
        return Response(content=b"ok", status_code=200)

    publish = AsyncMock()
    persist = AsyncMock()
    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False
    )
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", publish)
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)

    response = await lpe.openai_proxy_route(
        endpoint="v1/responses",
        request=request,
        fastapi_response=Response(),
        user_api_key_dict=object(),  # type: ignore[arg-type]
    )

    assert response.status_code == 200
    assert provider_accounts == [
        "Bearer server-token-account1",
        "Bearer server-token-account2",
    ]
    reload.assert_awaited_once()
    assert codex_oauth_inventory.codex_oauth_access_token_rejected("server-token-account1")
    assert not codex_oauth_inventory.codex_oauth_access_token_rejected("server-token-account2")
    outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    failed_attempt, recovered_attempt = outcome["attempts"]
    assert failed_attempt["replay_safety"] == "replay_safe"
    assert failed_attempt["provider_returned"] is True
    assert failed_attempt["error_code"] == error_code
    assert failed_attempt["credential_reload_outcome"] == (
        "unchanged_already_reloaded"
    )
    assert failed_attempt["guard_reset_outcome"] == "reset"
    assert failed_attempt["failover_decision"] == "move_account"
    assert failed_attempt["terminal_reason"] == "success"
    assert failed_attempt["attempted_account_hashes"] == [
        "hash-account-1",
        "hash-account-2",
    ]
    assert recovered_attempt["credential_reload_outcome"] == "moved_without_reload"
    assert recovered_attempt["guard_reset_outcome"] == "not_attempted"
    assert recovered_attempt["failover_decision"] == "completed_after_failover"
    assert recovered_attempt["terminal_reason"] == "success"
    assert recovered_attempt["attempted_account_hashes"] == [
        "hash-account-1",
        "hash-account-2",
    ]
    publish.assert_not_awaited()
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_openai_proxy_route_direct_token_invalidated_reloads_same_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_credential_rejection(monkeypatch)
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "input": "hello"}
    provider_auth: list[str | None] = []
    reload_calls: list[dict[str, Any]] = []

    async def _fake_get_body(req):
        return dict(body)

    async def _fake_base_handler(**kwargs):
        authorization = (kwargs.get("extra_headers") or {}).get("Authorization")
        provider_auth.append(authorization)
        if authorization == "Bearer server-token-account1":
            raise _token_invalidated_error()
        assert authorization == "Bearer refreshed-token-account1"
        return Response(content=b"ok", status_code=200)

    refreshed_auth = codex_oauth.CodexOAuthRequestAuth(
        account_label="account1",
        account_hash="hash-account-1",
        lane_key="codex-oauth:account1:hash-account-1",
        headers={
            "Authorization": "Bearer refreshed-token-account1",
            "ChatGPT-Account-Id": "server-acct-account1",
            "session_id": "sess-direct-1",
            "originator": "litellm-server",
        },
        account_display=_masked_account_display("account1"),
    )

    async def _reload(
        req: Request,
        *,
        account_label: str,
        model: str | None = None,
        expected_account_hash: str | None = None,
        expected_lane_key: str | None = None,
    ) -> codex_oauth.CodexOAuthRequestAuth:
        reload_calls.append(
            {
                "account_label": account_label,
                "expected_account_hash": expected_account_hash,
                "expected_lane_key": expected_lane_key,
            }
        )
        return refreshed_auth

    publish = AsyncMock()
    persist = AsyncMock()
    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        _reload,
    )
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", publish)
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)

    response = await lpe.openai_proxy_route(
        endpoint="v1/responses",
        request=request,
        fastapi_response=Response(),
        user_api_key_dict=object(),  # type: ignore[arg-type]
    )

    assert response.status_code == 200
    assert provider_auth == [
        "Bearer server-token-account1",
        "Bearer refreshed-token-account1",
    ]
    assert reload_calls == [
        {
            "account_label": "account1",
            "expected_account_hash": "hash-account-1",
            "expected_lane_key": "codex-oauth:account1:hash-account-1",
        }
    ]
    assert (
        codex_oauth.get_codex_oauth_credential_reload_outcome(
            request,
            account_label="account1",
        )
        == "reloaded"
    )
    publish.assert_not_awaited()
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_openai_proxy_route_direct_token_invalidated_failover_reset_is_recorded_on_failed_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_credential_rejection(monkeypatch)
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "input": "hello"}
    provider_auth: list[str | None] = []
    reset_calls: list[Request] = []
    reset_results = [False, True]

    async def _fake_get_body(req):
        return dict(body)

    async def _fake_base_handler(**kwargs):
        authorization = (kwargs.get("extra_headers") or {}).get("Authorization")
        provider_auth.append(authorization)
        if authorization == "Bearer server-token-account1":
            raise _token_invalidated_error()
        assert authorization == "Bearer server-token-account2"
        return Response(content=b"ok", status_code=200)

    refreshed_auth = codex_oauth.CodexOAuthRequestAuth(
        account_label="account1",
        account_hash="hash-account-1",
        lane_key="codex-oauth:account1:hash-account-1",
        headers={
            "Authorization": "Bearer refreshed-token-account1",
            "ChatGPT-Account-Id": "server-acct-account1",
            "session_id": "sess-direct-1",
            "originator": "litellm-server",
        },
        account_display=_masked_account_display("account1"),
    )
    reload = AsyncMock(return_value=refreshed_auth)

    def _reset_guard(req: Request) -> bool:
        reset_calls.append(req)
        return reset_results.pop(0)

    publish = AsyncMock()
    persist = AsyncMock()
    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        reload,
    )
    monkeypatch.setattr(
        session_affinity,
        "reset_released_request_session_owner_guard",
        _reset_guard,
    )
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", publish)
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)

    response = await lpe.openai_proxy_route(
        endpoint="v1/responses",
        request=request,
        fastapi_response=Response(),
        user_api_key_dict=object(),  # type: ignore[arg-type]
    )

    assert response.status_code == 200
    assert provider_auth == [
        "Bearer server-token-account1",
        "Bearer server-token-account2",
    ]
    assert reset_calls == [request, request]
    assert reset_results == []
    outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    failed_attempt, recovered_attempt = outcome["attempts"]
    assert failed_attempt["credential_reload_outcome"] == "reloaded"
    assert failed_attempt["guard_reset_outcome"] == "reset"
    assert recovered_attempt["guard_reset_outcome"] == "not_attempted"
    reload.assert_awaited_once()
    publish.assert_not_awaited()
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_openai_proxy_route_direct_token_invalidated_unsafe_continuation_requires_redispatch(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_credential_rejection(monkeypatch)
    request = _direct_request()
    body = {
        "model": "gpt-5.6-sol",
        "previous_response_id": "resp-123",
        "input": "continue",
    }
    provider_auth: list[str | None] = []
    persisted_audit_payloads: list[dict[str, Any]] = []
    reload = AsyncMock(return_value=None)

    async def _fake_get_body(req):
        return dict(body)

    async def _fake_base_handler(**kwargs):
        provider_auth.append(
            (kwargs.get("extra_headers") or {}).get("Authorization")
        )
        raise _token_invalidated_error()

    def _persist_audit_only(
        events: list[dict[str, Any]],
        *,
        request_body: dict[str, Any] | None = None,
    ) -> str:
        persisted_audit_payloads.append(
            {
                "events": list(events),
                "request_body": request_body,
            }
        )
        return "spool_only"

    publish = AsyncMock()
    persist = AsyncMock()
    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        reload,
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        _persist_audit_only,
    )
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", publish)
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)

    with pytest.raises(HTTPException) as exc_info:
        await lpe.openai_proxy_route(
            endpoint="v1/responses",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=object(),  # type: ignore[arg-type]
        )

    assert exc_info.value.status_code == 409
    detail = exc_info.value.detail
    assert detail["redispatch_required"] is True
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "direct_openai_token_invalidated"
    outcome = attempt_records._auto_agent_alias_request_outcome_state(request)
    attempt = outcome["attempts"][0]
    assert attempt["replay_safety"] == "replay_unsafe"
    assert attempt["credential_reload_outcome"] == "unchanged_already_reloaded"
    assert attempt["guard_reset_outcome"] == "not_reset"
    assert attempt["failover_decision"] == "not_planned"
    assert attempt["terminal_reason"] == "redispatch_required"
    assert attempt["attempted_account_hashes"] == ["hash-account-1"]
    reload.assert_awaited_once()
    reload_kwargs = reload.await_args.kwargs
    assert reload_kwargs["account_label"] == "account1"
    assert reload_kwargs["expected_account_hash"] == "hash-account-1"
    assert reload_kwargs["expected_lane_key"] == (
        "codex-oauth:account1:hash-account-1"
    )
    assert provider_auth == ["Bearer server-token-account1"]
    assert codex_oauth.get_codex_oauth_credential_reload_outcome(
        request,
        account_label="unrelated-account",
    ) == "not_attempted"
    (persisted_payload,) = (
        payload for payload in persisted_audit_payloads
        if payload["events"][-1]["event_type"] == "candidate_retryable_failure"
    )
    persisted_event = persisted_payload["events"][-1]
    assert persisted_event["credential_reload_outcome"] == (
        "unchanged_already_reloaded"
    )
    assert persisted_event["terminal_reason"] == "redispatch_required"
    persisted_body = persisted_payload["request_body"]
    assert isinstance(persisted_body, dict)
    persisted_metadata = persisted_body["litellm_metadata"]
    persisted_attempt = persisted_metadata["codex_auto_agent_attempts"][0]
    assert persisted_attempt["credential_reload_outcome"] == (
        "unchanged_already_reloaded"
    )
    assert persisted_attempt["terminal_reason"] == "redispatch_required"
    publish.assert_not_awaited()
    persist.assert_not_awaited()


def test_direct_codex_token_invalidated_predicate_is_narrow() -> None:
    assert codex_oauth.is_direct_codex_token_invalidated_error(
        _token_invalidated_error()
    )
    assert not codex_oauth.is_direct_codex_token_invalidated_error(
        HTTPException(
            status_code=401,
            detail={"error": {"code": "invalid_api_key"}},
        )
    )
    assert not codex_oauth.is_direct_codex_token_invalidated_error(
        HTTPException(
            status_code=403,
            detail={"error": {"code": "token_invalidated"}},
        )
    )
    assert not codex_oauth.is_direct_codex_token_invalidated_error(
        HTTPException(status_code=401, detail="token_invalidated")
    )


def test_should_bind_direct_inventory_for_concrete_codex_targets() -> None:
    request = _direct_request()
    assert (
        codex_oauth._should_bind_direct_codex_oauth_inventory(
            request,
            endpoint="v1/responses",
            request_body={"model": "gpt-5.6-sol"},
        )
        is True
    )
    assert (
        codex_oauth._should_bind_direct_codex_oauth_inventory(
            request,
            endpoint="v1/responses",
            request_body={"model": "gpt-5.3-codex-spark"},
        )
        is True
    )
    # Config-derived classification (no name heuristics): exclusive responses
    # openai catalog rows and chatgpt-provider twins bind; dual chat models do not.
    assert codex_oauth._is_direct_codex_oauth_inventory_model("gpt-6-astra") is True
    assert codex_oauth._is_direct_codex_oauth_inventory_model("gpt-5.6-terra") is True
    assert codex_oauth._is_direct_codex_oauth_inventory_model("gpt-5.6-luna") is True
    assert codex_oauth._is_direct_codex_oauth_inventory_model("gpt-4o") is False
    bare = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/responses",
            "raw_path": b"/v1/responses",
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer sk-test")],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )
    assert (
        codex_oauth._should_bind_direct_codex_oauth_inventory(
            bare,
            endpoint="v1/responses",
            request_body={"model": "gpt-4o"},
        )
        is False
    )
    # Model-less non-native fails closed (no inventory bind / no blind default).
    assert (
        codex_oauth._should_bind_direct_codex_oauth_inventory(
            bare,
            endpoint="v1/responses",
            request_body={},
        )
        is False
    )
    # Model-less Codex-native auth remains the non-model-scoped contract.
    assert (
        codex_oauth._should_bind_direct_codex_oauth_inventory(
            request,
            endpoint="v1/responses",
            request_body={},
        )
        is True
    )
    assert (
        codex_oauth._should_bind_direct_codex_oauth_inventory(
            bare,
            endpoint="v1/chat/completions",
            request_body={"model": "gpt-5.6-sol"},
        )
        is False
    )


def test_direct_codex_usage_limit_retry_after_far_future_reset_is_capped() -> None:
    detail = {"quota": {"resets_in_seconds": 60_000.0}}
    exc = _DirectCodexUsageLimitError(detail=detail)
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 10_800.0
    )


def test_direct_codex_usage_limit_retry_after_retry_after_is_capped() -> None:
    exc = _DirectCodexUsageLimitError(
        upstream_headers={"Retry-After": "60_000"},
    )
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 10_800.0
    )


def test_direct_codex_usage_limit_retry_after_resets_at_is_capped() -> None:
    detail = {"quota": {"resets_at": 600_000.0}}
    exc = _DirectCodexUsageLimitError(detail=detail)
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 10_800.0
    )


def test_direct_codex_usage_limit_retry_after_uses_configured_lower_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS, "120")
    exc = _DirectCodexUsageLimitError(
        detail={"quota": {"resets_in_seconds": 600.0}},
    )
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 120.0
    )


def test_direct_codex_usage_limit_retry_after_caps_fallback_when_provider_reset_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS, "120")
    exc = _DirectCodexUsageLimitError(
        detail={"quota": {"resets_in_seconds": "not-a-number"}},
    )
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 120.0
    )


def test_direct_codex_usage_limit_retry_after_falls_back_to_default_for_invalid_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS, "-1")
    exc = _DirectCodexUsageLimitError(
        detail={"quota": {"resets_in_seconds": 60_000.0}},
    )
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 10_800.0
    )


@pytest.mark.parametrize(
    "cap_value",
    ["nan", "inf", "-inf"],
)
def test_direct_codex_usage_limit_retry_after_rejects_non_finite_caps(
    monkeypatch: pytest.MonkeyPatch,
    cap_value: str,
) -> None:
    monkeypatch.setenv(_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS, cap_value)
    exc = _DirectCodexUsageLimitError(
        detail={"quota": {"resets_in_seconds": 60_000.0}},
    )
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 10_800.0
    )


def test_direct_codex_usage_limit_retry_after_fallback_to_300_seconds() -> None:
    exc = _DirectCodexUsageLimitError()
    assert (
        codex_oauth.direct_codex_usage_limit_retry_after_seconds(
            exc,
            now_epoch=0.0,
        )
        == 300.0
    )


def test_direct_codex_usage_limit_retry_after_does_not_mutate_exception_detail() -> None:
    detail = {"quota": {"resets_in_seconds": 60_000.0, "other": "value"}}
    exc = _DirectCodexUsageLimitError(detail=detail)
    _ = codex_oauth.direct_codex_usage_limit_retry_after_seconds(
        exc,
        now_epoch=0.0,
    )
    assert exc.detail == {"quota": {"resets_in_seconds": 60_000.0, "other": "value"}}


def test_openai_responses_unpersisted_item_not_found_predicate_is_exact() -> None:
    candidate = _candidate()
    endpoint = "/v1/responses"

    assert error_signals.is_openai_responses_unpersisted_item_not_found_error(
        _unpersisted_item_not_found_error(),
        candidate=candidate,
        endpoint=endpoint,
        provider_returned=True,
    )
    assert error_signals.is_openai_responses_unpersisted_item_not_found_error(
        _unpersisted_item_not_found_error(
            message=_OPENAI_RESPONSES_UNPERSISTED_ITEM_NO_SUGGESTION_MESSAGE,
        ),
        candidate=candidate,
        endpoint=endpoint,
        provider_returned=True,
    )
    assert error_signals.is_openai_responses_unpersisted_item_not_found_error(
        _unpersisted_item_not_found_error(
            message=_OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE,
            status_code=404,
        ),
        candidate=candidate,
        endpoint=endpoint,
        provider_returned=True,
    )

    # The same structured text raised locally must not be treated as provider
    # evidence.
    assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
        _unpersisted_item_not_found_error(),
        candidate=candidate,
        endpoint=endpoint,
    )

    for wrong_candidate in (
        {**candidate, "provider": "xai"},
        {**candidate, "route_family": "codex_openrouter_responses_adapter"},
    ):
        assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
            _unpersisted_item_not_found_error(),
            candidate=wrong_candidate,
            endpoint=endpoint,
            provider_returned=True,
        )
    assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
        _unpersisted_item_not_found_error(),
        candidate=candidate,
        endpoint="/v1/chat/completions",
        provider_returned=True,
    )

    for message, status_code in (
        (_OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE, 400),
        (_OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE, 404),
        (_OPENAI_RESPONSES_UNPERSISTED_ITEM_NO_SUGGESTION_MESSAGE, 404),
    ):
        assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
            _unpersisted_item_not_found_error(
                message=message,
                status_code=status_code,
            ),
            candidate=candidate,
            endpoint=endpoint,
            provider_returned=True,
        )
    for status_code in (401, 403, 422, 500):
        assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
            _unpersisted_item_not_found_error(
                message=_OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE,
                status_code=status_code,
            ),
            candidate=candidate,
            endpoint=endpoint,
            provider_returned=True,
        )
    assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
        HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": _OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE,
                    "type": "server_error",
                }
            },
        ),
        candidate=candidate,
        endpoint=endpoint,
        provider_returned=True,
    )
    for near_match in (
        "Item with id 'msg_abc123' not found. "
        "Items are not persisted when store is set to false. "
        "Try again with store set to true.",
        "Item with id 'rs_abc123' not found.",
        "Item with id 'rs_abc123' not found. "
        "Items are not persisted when store is set to false",
        "Item with id 'rs_abc123' not found. "
        "Items are not persisted when `store` is set to false.",
        "Item with id 'rs_abc123' not found. "
        "Items are not persisted when `store` is set to false. "
        "Try again with `store` set to true.",
        "Item with id 'rs_abc123' not found. "
        "Items are not persisted when `store` is set to false. "
        "Try again with store set to true, or remove this item from your input.",
        "Item with id 'rs_abc123' not found. "
        "Items are not persisted when store is set to false. "
        "Try again with `store` set to true, or remove this item from your input.",
        "Item with id 'rs_abc123' not found. "
        "Items are not persisted when store is set to false. "
        "Try again with store set to true, or remove this item.",
        _OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE
        + " Additional provider text.",
        _OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE.replace(
            "rs_abc123",
            "msg_abc123",
        ),
        f" {_OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE}",
    ):
        assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
            HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": near_match,
                        "type": "invalid_request_error",
                    }
                },
            ),
            candidate=candidate,
            endpoint=endpoint,
            provider_returned=True,
        )
    assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
        HTTPException(
            status_code=400,
            detail={
                "message": _OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE,
                "type": "invalid_request_error",
            },
        ),
        candidate=candidate,
        endpoint=endpoint,
        provider_returned=True,
    )


def test_openai_responses_unpersisted_item_not_found_accepts_exact_adapter_wrapped_404(
) -> None:
    candidate = _candidate()
    endpoint = "/v1/responses"
    valid_error = _adapter_wrapped_unpersisted_item_not_found_error()

    assert valid_error.detail == valid_error.message
    assert valid_error.code == "404"
    assert valid_error.type == "None"
    assert valid_error.param == "None"
    assert not hasattr(valid_error, "status_code")
    assert error_signals.is_openai_responses_unpersisted_item_not_found_error(
        valid_error,
        candidate=candidate,
        endpoint=endpoint,
        provider_returned=True,
    )

    for message, status_code in (
        (_OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE, 400),
        (_OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE, 404),
        (_OPENAI_RESPONSES_UNPERSISTED_ITEM_NO_SUGGESTION_MESSAGE, 404),
    ):
        assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
            _adapter_wrapped_unpersisted_item_not_found_error(
                message=message,
                status_code=status_code,
            ),
            candidate=candidate,
            endpoint=endpoint,
            provider_returned=True,
        )

    valid_payload = json.loads(valid_error.detail)
    invalid_details = (
        _adapter_wrapped_unpersisted_item_not_found_error(
            error_type="server_error",
        ),
        _adapter_wrapped_unpersisted_item_not_found_error(
            detail='{"error": {"type": "invalid_request_error", "message":',
        ),
        _adapter_wrapped_unpersisted_item_not_found_error(
            detail=f"{valid_error.detail}\n{valid_error.detail}",
        ),
        _adapter_wrapped_unpersisted_item_not_found_error(
            detail=json.dumps([valid_payload]),
        ),
        _adapter_wrapped_unpersisted_item_not_found_error(
            detail=json.dumps({"data": valid_payload}),
        ),
        _adapter_wrapped_unpersisted_item_not_found_error(
            detail=json.dumps({"error": json.dumps(valid_payload["error"])}),
        ),
        _adapter_wrapped_unpersisted_item_not_found_error(
            detail=f"provider error: {valid_error.detail}",
        ),
    )
    for invalid_error in invalid_details:
        assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
            invalid_error,
            candidate=candidate,
            endpoint=endpoint,
            provider_returned=True,
        )
    assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
        valid_error,
        candidate=candidate,
        endpoint=endpoint,
    )


def test_openai_responses_unpersisted_item_not_found_accepts_opaque_bytes_details() -> None:
    candidate = _candidate()
    endpoint = "/v1/responses"
    exact_detail = json.dumps(
        {
            "error": {
                "message": _OPENAI_RESPONSES_UNPERSISTED_ITEM_CURRENT_MESSAGE,
                "type": "invalid_request_error",
            }
        }
    )

    exact_bytes_literal = f"b{exact_detail!r}".encode()
    for detail in (exact_detail.encode(), exact_bytes_literal):
        assert error_signals.is_openai_responses_unpersisted_item_not_found_error(
            _opaque_unpersisted_item_not_found_error(detail),
            candidate=candidate,
            endpoint=endpoint,
            provider_returned=True,
        )

    wrapped_bytes_literal = f'provider error: {exact_bytes_literal.decode()}'.encode()
    duplicated_bytes_literal = (
        f"{exact_bytes_literal.decode()}\n{exact_bytes_literal.decode()}".encode()
    )
    invalid_details = (wrapped_bytes_literal, duplicated_bytes_literal)
    for detail in invalid_details:
        assert not error_signals.is_openai_responses_unpersisted_item_not_found_error(
            _opaque_unpersisted_item_not_found_error(detail),
            candidate=candidate,
            endpoint=endpoint,
            provider_returned=True,
        )


@pytest.mark.asyncio
async def test_candidate_loop_unpersisted_item_not_found_continuation_uses_session_owner_redispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: True,
    )
    request = _request()
    performed_labels: list[str] = []
    performed_bodies: list[dict[str, Any]] = []
    mutation_calls: list[str] = []
    warning_details: list[dict[str, Any]] = []
    prepared_body = {
        "model": "codex-auto-review",
        "previous_response_id": "resp_store_false_1",
        "input": [{"type": "reasoning", "id": "rs_stale", "summary": []}],
        "store": False,
    }
    original_body = dict(prepared_body)
    original_body["input"] = list(prepared_body["input"])

    def _unexpected_mutation(name: str):
        def _raise(*args: Any, **kwargs: Any) -> None:
            mutation_calls.append(name)
            raise AssertionError(f"unexpected {name}")

        return _raise

    async def _unexpected_async_mutation(
        *args: Any,
        **kwargs: Any,
    ) -> None:
        mutation_calls.append("redis_or_reload")
        raise AssertionError("unexpected Redis cooldown or credential reload")

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
            credential_affinity="interchangeable",
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        performed_labels.append(candidate["codex_oauth_account_label"])
        performed_bodies.append(
            {
                "input": list(candidate_body["input"]),
                "store": candidate_body["store"],
            }
        )
        raise _stream_unpersisted_item_not_found_error()

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        _unexpected_mutation("failure_evidence"),
    )
    monkeypatch.setattr(
        lpe,
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        _unexpected_mutation("request_local_exclusion"),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        _unexpected_mutation("account_failover"),
    )
    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        _unexpected_async_mutation,
    )
    monkeypatch.setattr(
        session_affinity.verbose_proxy_logger,
        "warning",
        lambda *args, **kwargs: warning_details.append(kwargs["extra"]),
    )
    services = replace(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        resolve_cooldown_publication_fn=_unexpected_mutation(
            "cooldown_resolution"
        ),
        publish_cooldown_memory_fn=_unexpected_mutation("cooldown_memory"),
        persist_cooldown_fn=_unexpected_async_mutation,
    )

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="codex-auto-review",
            request=request,
            prepared_request_body=prepared_body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert performed_labels == ["account1"]
    assert performed_bodies == [
        {
            "input": original_body["input"],
            "store": False,
        }
    ]
    assert prepared_body == original_body
    assert exc_info.value.status_code == 409
    detail = exc_info.value.detail
    assert detail["redispatch_required"] is True
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["error"]["message"] == (
        "OpenAI Responses continuation referenced an unpersisted item "
        "(store=false). Do not continue this session; redispatch a fresh "
        "response."
    )
    assert detail["attempted_provider_call"] is True
    assert (
        detail["failure_phase"]
        == "openai_responses_unpersisted_item_not_found_continuation"
    )
    assert mutation_calls == []
    assert not hasattr(
        request.state,
        "aawm_codex_oauth_request_local_failover_context",
    )
    assert any(
        warning.get("attempted_provider_call") is True
        for warning in warning_details
    )


@pytest.mark.asyncio
async def test_candidate_loop_unpersisted_item_not_found_without_continuation_does_not_redispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_candidate_loop_host(monkeypatch)
    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda body: False,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *args, candidate=None, **kwargs: None,
    )
    request = _request()
    upstream_exc = _unpersisted_item_not_found_error()
    mutation_calls: list[str] = []

    def _unexpected_mutation(name: str):
        def _raise(*args: Any, **kwargs: Any) -> None:
            mutation_calls.append(name)
            raise AssertionError(f"unexpected {name}")

        return _raise

    async def _unexpected_async_mutation(
        *args: Any,
        **kwargs: Any,
    ) -> None:
        mutation_calls.append("redis_or_reload")
        raise AssertionError("unexpected Redis cooldown or credential reload")

    async def _select(**kwargs: Any) -> dict[str, Any]:
        return _account_selection(
            "account1",
            "hash-account-1",
            failover_ordinal=0,
        )

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> Response:
        raise upstream_exc

    async def _zero(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        _unexpected_mutation("failure_evidence"),
    )
    monkeypatch.setattr(
        lpe,
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        _unexpected_mutation("request_local_exclusion"),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        _unexpected_mutation("account_failover"),
    )
    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        _unexpected_async_mutation,
    )
    services = replace(
        _loop_services(
            select_candidate=_select,
            perform_candidate=_perform,
        ),
        resolve_cooldown_publication_fn=_unexpected_mutation(
            "cooldown_resolution"
        ),
        publish_cooldown_memory_fn=_unexpected_mutation("cooldown_memory"),
        persist_cooldown_fn=_unexpected_async_mutation,
    )

    with pytest.raises(ProxyException) as exc_info:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic", "input": "fresh"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_zero,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidate",
            log_label="Codex",
        )

    assert exc_info.value is upstream_exc
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["error"]["message"] == (
        _OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE
    )
    assert mutation_calls == []


@pytest.mark.asyncio
async def test_openai_proxy_route_direct_unpersisted_item_not_found_continuation_requires_redispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()
    body = {
        "model": "gpt-5.6-sol",
        "previous_response_id": "resp-store-false",
        "input": [{"type": "reasoning", "id": "rs_stale", "summary": []}],
        "store": False,
    }
    original_body = dict(body)
    original_body["input"] = list(body["input"])
    provider_calls = 0
    provider_bodies: list[dict[str, Any]] = []
    warning_details: list[dict[str, Any]] = []
    upstream_exc = _adapter_wrapped_unpersisted_item_not_found_error()
    retry = AsyncMock(side_effect=AssertionError("unexpected direct retry"))
    publish = AsyncMock(side_effect=AssertionError("unexpected cooldown memory"))
    persist = AsyncMock(side_effect=AssertionError("unexpected cooldown Redis"))
    reload = AsyncMock(side_effect=AssertionError("unexpected credential reload"))

    async def _fake_get_body(_req):
        return body

    async def _fake_base_handler(**kwargs):
        nonlocal provider_calls
        provider_calls += 1
        provider_bodies.append(
            {
                "input": list(body["input"]),
                "store": body["store"],
            }
        )
        raise upstream_exc

    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        lpe,
        "_retry_direct_codex_oauth_after_account_failure",
        retry,
    )
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", publish)
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)
    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        reload,
    )
    monkeypatch.setattr(
        session_affinity.verbose_proxy_logger,
        "warning",
        lambda *args, **kwargs: warning_details.append(kwargs["extra"]),
    )

    with pytest.raises(HTTPException) as exc_info:
        await lpe.openai_proxy_route(
            endpoint="v1/responses",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=object(),  # type: ignore[arg-type]
        )

    assert provider_calls == 1
    assert provider_bodies == [
        {
            "input": original_body["input"],
            "store": False,
        }
    ]
    assert body == original_body
    assert exc_info.value.status_code == 409
    detail = exc_info.value.detail
    assert detail["redispatch_required"] is True
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["error"]["message"] == (
        "OpenAI Responses continuation referenced an unpersisted item "
        "(store=false). Do not continue this session; redispatch a fresh "
        "response."
    )
    assert detail["attempted_provider_call"] is True
    assert (
        detail["failure_phase"]
        == "direct_openai_responses_unpersisted_item_not_found"
    )
    retry.assert_not_awaited()
    publish.assert_not_called()
    persist.assert_not_awaited()
    reload.assert_not_awaited()
    assert any(
        warning.get("attempted_provider_call") is True
        for warning in warning_details
    )


@pytest.mark.asyncio
async def test_openai_proxy_route_direct_unpersisted_item_not_found_without_continuation_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_direct_inventory_auth(monkeypatch)
    request = _direct_request()
    body = {"model": "gpt-5.6-sol", "input": "fresh turn"}
    upstream_exc = _unpersisted_item_not_found_error()
    retry = AsyncMock(side_effect=AssertionError("unexpected direct retry"))
    publish = AsyncMock(side_effect=AssertionError("unexpected cooldown memory"))
    persist = AsyncMock(side_effect=AssertionError("unexpected cooldown Redis"))
    reload = AsyncMock(side_effect=AssertionError("unexpected credential reload"))

    async def _fake_get_body(req):
        return dict(body)

    async def _fake_base_handler(**kwargs):
        raise upstream_exc

    monkeypatch.setattr(lpe, "get_request_body", _fake_get_body)
    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _fake_base_handler,
    )
    monkeypatch.setattr(
        lpe,
        "_resolve_codex_auto_agent_alias_model",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(lpe, "_is_oa_xai_request_body", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe, "_is_grok_native_oauth_request_body", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        lpe,
        "_retry_direct_codex_oauth_after_account_failure",
        retry,
    )
    monkeypatch.setattr(lpe, "_publish_codex_cooldown_memory", publish)
    monkeypatch.setattr(lpe, "_persist_codex_cooldown_durable", persist)
    monkeypatch.setattr(
        codex_oauth,
        "reload_codex_oauth_credential_after_token_invalidated",
        reload,
    )

    with pytest.raises(ProxyException) as exc_info:
        await lpe.openai_proxy_route(
            endpoint="v1/responses",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=object(),  # type: ignore[arg-type]
        )

    assert exc_info.value is upstream_exc
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["error"]["message"] == (
        _OPENAI_RESPONSES_UNPERSISTED_ITEM_MESSAGE
    )
    retry.assert_not_awaited()
    publish.assert_not_called()
    persist.assert_not_awaited()
    reload.assert_not_awaited()
