"""Shared auto-agent alias candidate retry loop (Wave 2 extraction + R3-1 + CFG-004).

This is the moved body of ``llm_passthrough_endpoints._handle_auto_agent_alias_route``
restructured for R3-1 exact-key single-flight publication and CFG-004
intent-based probing:

- Single-flight is enforced via manager-owned PublicationIntents.  The leader
  creates an intent under the selected probe lock BEFORE provider I/O.
  Followers that acquire the same probe lock while the intent is active await
  its completion and retry selection (no second provider call).
- On failure the leader resolves the immutable publication plan, attaches it
  to the intent, RELEASES the probe lock, then enters cooldown mutation with
  NO pre-held lock.  The mutation acquires the family lock + sorted probe
  locks internally (canonical order: never enter family lock while retaining
  a pre-acquired probe lock).
- AFTER the mutation, the loop applies ``plan.request_local_action``, updates
  the attempt record with ``plan.applied_scope``, signals redispatch, and runs
  the native-grok backoff ``asyncio.sleep`` (never inside any lock).
- D1-586 stamps a shadow-only ``shadow_failure_action`` observability field on
  retryable attempt records; enforcement of class-keyed retry/failover remains
  disabled.

Memory and durable targets are derived once from the same plan so telemetry,
waiter visibility, and Redis state cannot disagree, and no target-key logic is
duplicated between the in-lock and post-release paths.

The god-module is imported lazily inside :func:`handle_alias_route` to avoid a
module-scope import cycle (the god-module imports this package); the loop
otherwise depends only on the typed :class:`AliasRouteServices` seams.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import time
import weakref
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import httpx
from fastapi import HTTPException

from litellm.integrations.aawm_session_history.waits import (
    record_candidate_selection_failure,
    record_terminal_alias_failure,
)
from litellm.llms.kimi_code.failure_policy import kimi_code_terminal_http_detail
from litellm.llms.kimi_code.parallel_admission import KimiParallelGate
from litellm.llms.kimi_code.request_path import (
    KimiParallelLimitError,
    kimi_retry_disposition,
    run_kimi_parallel_attempt,
)
from litellm.llms.cohere.cancellation import COHERE_CANCELLATION_FAILURE_CLASS
from litellm.llms.cohere.common_utils import CohereError
from litellm.llms.zai_coding_plan.chat.transformation import (
    ZAICodingPlanAuthenticationError,
)
from litellm.llms.zai_coding_plan.failure_classification import (
    ZAICodingPlanFailureKind,
    classify_zai_coding_plan_failure,
)
from litellm.proxy._types import ProxyException
from litellm.proxy.aawm_route_logging import (
    register_aawm_route_rollup_access_log_replacement,
)
from litellm.proxy.pass_through_endpoints.provider_failure_classifiers.cohere import (
    classify_cohere_failure,
)
from litellm.proxy.pass_through_endpoints.provider_failure_classifiers.opencode_go import (
    apply_opencode_go_failure_classification,
    classify_opencode_go_failure,
)
from litellm.llms.xai.managed_send_counter import (
    get_managed_xai_actual_send_counter,
    get_or_create_managed_xai_actual_send_counter,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
    authorize_capacity_recovery_replay,
    ProviderCallLedgerExhausted,
    ProviderCallReplayBlocked,
    bind_openai_candidate_context,
    get_request_provider_call_ledger,
    get_request_openai_wire_commitment,
    is_openai_capacity_recovery_safe,
    is_openai_wire_replay_prohibited,
)
from litellm.secret_managers.grok_native_version_contract import (
    GrokNativeVersionPreflightError,
)
from litellm.secret_managers.kimi_native_contract import KimiNativeContractError
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.capacity_recovery import (
    CapacityRecoveryAction,
    CapacityRecoveryDecision,
    CapacityRecoveryObservation,
    annotate_capacity_recovery,
    get_or_create_capacity_recovery_owner,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.deferred_success import (
    finalize_deferred_success,
)
from litellm.secret_managers.xai_oauth_inventory import (
    XaiOAuthIdentityMismatchError,
)

from . import codex_oauth as _codex_oauth_mod
from . import dev_fault_plan as _dev_fault_plan
from . import error_signals as _error_signals
from . import opencode_go_preflight as _opencode_go_preflight
from .codex_quota_balance import snapshot_selection
from .cohere_monthly_cooldown import (
    apply_cohere_monthly_cooldown_horizon,
    cohere_monthly_publication_duration,
    stamp_cohere_billing_ceiling_marker,
    stamp_cohere_monthly_quota_marker,
)
from .interfaces import (
    AliasRouteServices,
    ClassifyKimiFailureFn,
    ClassifyRetryableFailureFn,
    CooldownPublicationPlan,
    GetCooldownSecondsFn,
    GetActiveCooldownStateFn,
    GetKimiFailureMetadataFn,
    IsGrokAccountQuotaFailureFn,
    MatchProviderAttributedModelUnavailableFn,
    RecordCodexFailureEvidenceFn,
    ResolveCooldownPublicationFn,
)
from .lane_keys import (
    cohere_credential_lane_cooldown_key,
    read_cohere_attempt_credential_sentinel,
    read_zen_account_sentinel,
    zen_account_cooldown_key,
)
from .durable import get_aawm_alias_routing_state_namespace
from .policy import (
    CODEX_AUTO_AGENT_OPENROUTER_PROVIDER,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS,
)
from .pre_commit_retry import (
    ClientDisconnectedCancellation,
    OpenAIAlphaCapacityRetryBudget,
    OpenAIAlphaCapacityRetryCoordinator,
    _build_openai_capacity_target_identity,
    await_with_client_disconnect,
    get_or_create_openai_alpha_capacity_retry_coordinator,
)
from .schema_rejections import (
    SCHEMA_REJECTION_KEY,
    normalize_schema_rejection,
    resolve_schema_rejection_failure_identity,
)
from .admission import resolve_candidate_account_hash
from .policy import canonicalize_openrouter_native_responses_route_family
from .state import (
    ClaimOutcome,
    alias_routing_state,
    validate_alias_family,
)


def _make_issued_reasoning_proof_observer(
    *,
    session_affinity: Any,
    session_key: str,
    session_identity: str,
    candidate: Mapping[str, Any],
) -> Any:
    candidate_snapshot = dict(candidate)

    async def observe(event_type: str, event_payload: dict[str, Any]) -> None:
        if event_type != "response.output_item.done":
            return
        item = event_payload.get("item")
        encrypted = (
            item.get("encrypted_content")
            if isinstance(item, Mapping) and item.get("type") == "reasoning"
            else None
        )
        if isinstance(encrypted, str) and encrypted:
            await session_affinity.record_issued_reasoning_proof(
                session_key=session_key,
                session_identity=session_identity,
                encrypted_content=encrypted,
                candidate=candidate_snapshot,
            )

    return observe

_MAX_ATTEMPT_FAILURE_PHASE_LENGTH = 128
_ALPHA_PROBE_INJECTION_COUNT_STATE_KEY = (
    "aawm_openai_alpha_probe_injection_count"
)


class _AlphaProbeCandidateSkip(Exception):
    """Short-circuit one synthetic no-I/O candidate after reservation."""


_NO_IO_SKIP_CLEAR_RESERVATION = "skipped_clear_reservation"
_NO_IO_SKIP_FOLLOWER = "skipped_follower"
_NO_IO_SKIP_PRECHECK_COOLDOWN = "skipped_precheck_cooldown"
_NO_IO_SKIP_TOCTOU_COOLDOWN = "skipped_toctou_cooldown"


def _record_no_io_skipped_selection(
    attempt_record: dict[str, Any],
    *,
    reason: str,
) -> None:
    """Stamp one bounded no-I/O skip without overwriting a later reason."""
    if attempt_record.get("attempted_provider_call") is True:
        return
    attempt_record.setdefault("terminal_disposition", "skipped")
    attempt_record.setdefault("skip_reason", reason)
    attempt_record.setdefault("status", reason)
    attempt_record.setdefault("attempted_provider_call", False)


def _codex_auto_agent_terminal_retry_after_headers(
    *,
    alias_family: str,
    selected_candidate: Any,
    last_attempt: Any,
    exc: Exception,
) -> Optional[dict[str, str]]:
    """Preserve only a proven upstream Codex alias throttle's Retry-After."""
    # The selected candidate may be newer than the row which produced the
    # terminal error. Use route identity from the attempt carrying evidence.
    _ = selected_candidate
    if not (
        alias_family == "codex_auto_agent"
        and isinstance(last_attempt, Mapping)
        and last_attempt.get("provider") == "openai"
        and last_attempt.get("route_family") == "codex_responses"
        and last_attempt.get("attempted_provider_call") is True
        and last_attempt.get("error_class") == "rate_limited"
        and last_attempt.get("error_status_code") == 429
        and last_attempt.get("provider_status_code") == 429
        and last_attempt.get("failure_origin") == "upstream"
        and last_attempt.get("provider_failure_class") == "rate_limit"
        and last_attempt.get("failure_source") == "provider_response"
        and str(last_attempt.get("error_type") or "").strip().lower()
        == "rate_limit_error"
        and str(last_attempt.get("error_code") or "").strip().lower()
        == "rate_limit_exceeded"
    ):
        return None

    upstream_headers = _error_signals._extract_adapter_upstream_headers(exc)
    retry_after_value = _error_signals._get_adapter_header_value(
        upstream_headers,
        "Retry-After",
    )
    from litellm.proxy.pass_through_endpoints import (
        pass_through_endpoints as _passthrough_helpers,
    )

    retry_after_header = (
        _passthrough_helpers._sanitize_passthrough_terminal_retry_after(
            retry_after_value
        )
    )
    if retry_after_header is None:
        return None
    return {"Retry-After": retry_after_header}


def _admission_identities_are_independent(
    denied: Any,
    *,
    remaining_candidate: Optional[Mapping[str, Any]] = None,
    remaining_selection: Optional[Mapping[str, Any]] = None,
) -> bool:
    """True when a denied lane may yield to a different admission identity.

    Compare the denied decision to a remaining-lane identity, not to the
    denied candidate itself. Missing remaining identity is independent.
    """
    denied_hash = getattr(denied, "account_hash", None)
    denied_fingerprint = getattr(denied, "lane_fingerprint", None)
    denied_provider = str(getattr(denied, "provider", "") or "").strip().lower()
    if remaining_candidate is None:
        return True
    remaining_hash = resolve_candidate_account_hash(
        remaining_candidate, selection=remaining_selection
    )
    remaining_fingerprint = None
    if remaining_selection is not None:
        remaining_fingerprint = remaining_selection.get("admission_lane_fingerprint")
    if remaining_fingerprint is None:
        remaining_fingerprint = remaining_candidate.get("admission_lane_fingerprint")
    remaining_provider = str(remaining_candidate.get("provider") or "").strip().lower()
    if (
        isinstance(denied_hash, str)
        and denied_hash.strip()
        and isinstance(remaining_hash, str)
        and remaining_hash.strip()
        and denied_hash.strip() == remaining_hash.strip()
    ):
        return False
    if (
        isinstance(denied_fingerprint, str)
        and denied_fingerprint.strip()
        and isinstance(remaining_fingerprint, str)
        and remaining_fingerprint.strip()
        and denied_fingerprint.strip() == remaining_fingerprint.strip()
    ):
        return False
    if denied_provider and remaining_provider and denied_provider != remaining_provider:
        return True
    if (
        isinstance(denied_hash, str)
        and denied_hash.strip()
        and isinstance(remaining_hash, str)
        and remaining_hash.strip()
    ):
        return denied_hash.strip() != remaining_hash.strip()
    return True


def _admission_denial_shares_account_hash(
    decision: Any,
    *,
    remaining_candidate: Optional[Mapping[str, Any]] = None,
    remaining_selection: Optional[Mapping[str, Any]] = None,
) -> bool:
    """True when a denied lane shares admission identity with remaining work."""
    if remaining_candidate is None:
        return False
    return not _admission_identities_are_independent(
        decision,
        remaining_candidate=remaining_candidate,
        remaining_selection=remaining_selection,
    )


def _codex_oauth_provider_capacity_failover_is_confirmed(
    *,
    candidate: Mapping[str, Any],
    selection: Mapping[str, Any],
    attempt_record: Mapping[str, Any],
    error_class: Optional[str],
    provider_status_code: Optional[int],
) -> bool:
    """Return whether a provider capacity failure proves account exhaustion.

    A provider-returned 429/overload is normally transient capacity.  Account
    rotation is allowed only for the same read-only attribution predicate used
    by the mutating failover planner; keeping this check separate prevents the
    preliminary preference gate from suppressing a valid same-account retry.
    """
    if error_class == "rate_limited":
        return False
    if error_class not in {"capacity_exhausted", "server_overloaded"}:
        return False
    from . import selection as _selection

    return _selection._codex_oauth_account_exhaustion_is_confirmed(
        candidate=dict(candidate),
        selection=selection,
        attempt_record=attempt_record,
        error_class=str(error_class),
        provider_status_code=provider_status_code,
    )


def _candidate_admission_identity_key(
    candidate: Mapping[str, Any],
    selection: Optional[Mapping[str, Any]] = None,
) -> tuple[str, str, str, str, str]:
    """Stable non-secret identity for skipping the already-denied lane."""
    lane_key = None
    if selection is not None:
        lane_key = selection.get("lane_key")
    if not lane_key:
        lane_key = (
            candidate.get("codex_oauth_lane_key")
            or candidate.get("xai_oauth_lane_key")
            or candidate.get("lane_key")
        )
    account_hash = resolve_candidate_account_hash(candidate, selection=selection)
    return (
        str(candidate.get("provider") or "").strip().lower(),
        str(candidate.get("model") or "").strip(),
        str(candidate.get("route_family") or "").strip(),
        str(lane_key or "").strip(),
        str(account_hash or "").strip(),
    )


def _xai_admission_lane_kind(
    candidate: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """Classify an xAI candidate as native Grok or managed xAI OAuth."""
    if not isinstance(candidate, Mapping):
        return None
    if str(candidate.get("provider") or "").strip().lower() != "xai":
        return None
    route_family = str(candidate.get("route_family") or "").strip().lower()
    if "grok_native" in route_family:
        return "native"
    if "xai_oauth" in route_family:
        return "managed"
    return None


def _native_and_managed_xai_lanes(
    denied_candidate: Mapping[str, Any],
    remaining_candidate: Mapping[str, Any],
) -> bool:
    """True when the denied and remaining lanes are native vs managed xAI."""
    return {
        _xai_admission_lane_kind(denied_candidate),
        _xai_admission_lane_kind(remaining_candidate),
    } == {"native", "managed"}


def _request_enumerated_candidates(
    request: Any,
    *,
    alias_model: str,
    alias_family: str,
) -> Sequence[Mapping[str, Any]]:
    """Return the request-local snapshot enumeration, if one exists."""
    ingress = "codex" if validate_alias_family(alias_family) == "codex" else "anthropic"
    context = getattr(
        getattr(request, "state", None),
        "aawm_alias_selection_context",
        None,
    )
    if isinstance(context, dict):
        cached = context.get((ingress, alias_model))
        candidates = getattr(cached, "candidates", None) if cached is not None else None
        if candidates:
            return tuple(candidates)
    try:
        from .snapshot_select import _resolve_aawm_alias_selection_enumeration

        enumeration = _resolve_aawm_alias_selection_enumeration(
            request,
            alias_model,
            ingress=ingress,
        )
        return tuple(enumeration.candidates or ())
    except Exception:
        return ()


def _peek_request_local_excluded_keys(request: Any) -> set[str]:
    try:
        from .selection import _peek_codex_auto_agent_request_local_excluded_keys

        return set(_peek_codex_auto_agent_request_local_excluded_keys(request))
    except Exception:
        excluded = getattr(
            getattr(request, "state", None),
            "aawm_alias_request_local_excluded_keys",
            None,
        )
        return set(excluded) if isinstance(excluded, (set, frozenset, list, tuple)) else set()


def _remaining_admission_canonical_lane_key(
    remaining: Mapping[str, Any],
) -> Optional[str]:
    """Selector-canonical leftover lane, never a missing-field ``__default__``."""
    explicit = (
        remaining.get("codex_oauth_lane_key")
        or remaining.get("xai_oauth_lane_key")
        or remaining.get("lane_key")
    )
    if isinstance(explicit, str) and explicit.strip() and explicit.strip() != "__default__":
        return explicit.strip()
    try:
        from .policy import (
            CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY,
            CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER,
            CODEX_AUTO_AGENT_XAI_LANE_KEY,
            CODEX_AUTO_AGENT_XAI_OAUTH_LANE_KEY,
            CODEX_AUTO_AGENT_XAI_PROVIDER,
        )
        from .lane_keys import _resolve_codex_auto_agent_xai_lane_key
    except Exception:
        return None
    provider = str(remaining.get("provider") or "").strip().lower()
    if provider == CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER:
        return CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY
    if provider == CODEX_AUTO_AGENT_XAI_PROVIDER:
        try:
            return _resolve_codex_auto_agent_xai_lane_key(dict(remaining))
        except Exception:
            route_family = str(remaining.get("route_family") or "")
            if "xai_oauth" in route_family:
                return CODEX_AUTO_AGENT_XAI_OAUTH_LANE_KEY
            return CODEX_AUTO_AGENT_XAI_LANE_KEY
    return None


def _remaining_admission_candidate_key(
    remaining: Mapping[str, Any],
) -> Optional[str]:
    lane_key = _remaining_admission_canonical_lane_key(remaining)
    if lane_key is None:
        return None
    try:
        from .selection import _get_codex_auto_agent_request_local_cooldown_key

        return _get_codex_auto_agent_request_local_cooldown_key(
            candidate=dict(remaining),
            lane_key=lane_key,
        )
    except Exception:
        try:
            from .lane_keys import _codex_auto_agent_candidate_key

            return _codex_auto_agent_candidate_key(
                dict(remaining),
                lane_key,
                cooldown_identity_tag=remaining.get("cooldown_identity_tag"),
            )
        except Exception:
            return None


def _remaining_admission_candidate_is_eligible(
    remaining: Mapping[str, Any],
    *,
    alias_family: str,
    excluded: set[str],
) -> bool:
    """Skip cooled, skipped, and request-local excluded leftovers."""
    if remaining.get("skip_reason"):
        return False
    cooldown_seconds = remaining.get("cooldown_seconds")
    if isinstance(cooldown_seconds, (int, float)) and cooldown_seconds > 0:
        return False
    remaining_key = _remaining_admission_candidate_key(remaining)
    if remaining_key is None:
        return False
    if remaining_key in excluded:
        return False
    try:
        remaining_cool = alias_routing_state.family(
            validate_alias_family(alias_family)
        ).peek_cooldown_remaining(remaining_key)
    except Exception:
        remaining_cool = 0.0
    return remaining_cool <= 0


def _peek_remaining_admission_candidate(
    request: Any,
    *,
    alias_model: str,
    alias_family: str,
    denied_candidate: Mapping[str, Any],
    denied_selection: Optional[Mapping[str, Any]] = None,
) -> Optional[Mapping[str, Any]]:
    """Return the next eligible remaining lane, not the denied candidate.

    Cooled, skipped, and request-local excluded leftovers are ignored. When
    the denied lane is native or managed xAI, remaining is the next eligible
    opposite native/managed identity, not the first leftover snapshot member.
    """
    denied_key = _candidate_admission_identity_key(
        denied_candidate, denied_selection
    )
    denied_kind = _xai_admission_lane_kind(denied_candidate)
    excluded = _peek_request_local_excluded_keys(request)
    eligible: list[Mapping[str, Any]] = []
    for remaining in _request_enumerated_candidates(
        request,
        alias_model=alias_model,
        alias_family=alias_family,
    ):
        if not isinstance(remaining, Mapping):
            continue
        if _candidate_admission_identity_key(remaining) == denied_key:
            continue
        if not _remaining_admission_candidate_is_eligible(
            remaining,
            alias_family=alias_family,
            excluded=excluded,
        ):
            continue
        eligible.append(remaining)
    if denied_kind in {"native", "managed"}:
        opposite = "managed" if denied_kind == "native" else "native"
        for remaining in eligible:
            if _xai_admission_lane_kind(remaining) == opposite:
                return remaining
        return None
    denied_hash = resolve_candidate_account_hash(
        denied_candidate, selection=denied_selection
    )
    if isinstance(denied_hash, str) and denied_hash.strip():
        for remaining in eligible:
            remaining_hash = resolve_candidate_account_hash(remaining)
            if (
                isinstance(remaining_hash, str)
                and remaining_hash.strip() == denied_hash.strip()
            ):
                return remaining
    return eligible[0] if eligible else None



def _session_affinity_mod():
    """Lazy session_affinity import (safe under module rebinding)."""
    import sys

    mod = sys.modules.get(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity"
    )
    if mod is not None:
        return mod
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as mod,
    )
    return mod


def _request_endpoint_path(request: Any) -> Optional[str]:
    try:
        path = getattr(getattr(request, "url", None), "path", None)
    except Exception:
        path = None
    return path if isinstance(path, str) else None


def _is_native_openai_responses_candidate(
    *,
    request: Any,
    candidate: Mapping[str, Any],
) -> bool:
    endpoint = (_request_endpoint_path(request) or "").lower()
    return (
        str(candidate.get("provider") or "").strip().lower() == "openai"
        and str(candidate.get("route_family") or "").strip().lower()
        == "codex_responses"
        and "responses" in endpoint
    )


def _stage_native_openai_responses_affinity_commitment(
    *,
    request: Any,
    session_key: Optional[str],
    candidate: Mapping[str, Any],
    setter: Any,
    canonical_owner_transition: Optional[Mapping[str, Any]] = None,
) -> None:
    state = getattr(request, "state", None)
    if state is None:
        return
    try:
        existing = getattr(
            state,
            "_aawm_native_openai_responses_affinity_commitment",
            None,
        )
        preserved_transition = (
            existing.get("canonical_owner_transition")
            if isinstance(existing, Mapping)
            else None
        )
        transition = (
            canonical_owner_transition
            if isinstance(canonical_owner_transition, Mapping)
            else preserved_transition
        )
        commitment: dict[str, Any] = {
            "session_key": session_key,
            "candidate": dict(candidate),
            "setter": setter,
        }
        if isinstance(transition, Mapping) and transition:
            commitment["canonical_owner_transition"] = copy.deepcopy(
                dict(transition)
            )
        setattr(
            state,
            "_aawm_native_openai_responses_affinity_commitment",
            commitment,
        )
    except Exception:
        return


def _build_native_openai_responses_owner_attributes(
    *,
    candidate: Mapping[str, Any],
    requested_model: Optional[str],
) -> dict[str, Any]:
    """Build the exact managed OpenAI shape used by final-send validation."""

    model = str(candidate.get("model") or requested_model or "").strip()
    route_family = (
        str(candidate.get("route_family") or "codex_responses").strip()
        or "codex_responses"
    )
    session_affinity = _session_affinity_mod()
    return dict(
        session_affinity.build_session_owner_attributes(
            provider="openai",
            model=model,
            route_family=route_family,
            account_label=candidate.get("codex_oauth_account_label"),
            account_hash=candidate.get("codex_oauth_account_hash"),
            account_lane=candidate.get("codex_oauth_lane_key"),
            endpoint_contract=route_family,
            state_format=route_family,
            ingress="pass_through_request",
            requested_model=model,
            credential_affinity=candidate.get(
                "codex_oauth_credential_affinity"
            ),
        )
    )


def _store_attempt_failure_state(
    attempt_record: dict[str, Any],
    exc: Any,
) -> bool:
    detail = getattr(exc, "detail", None)
    detail_mapping = detail if isinstance(detail, dict) else {}
    attempted_provider_call = attempt_record.get("attempted_provider_call")
    if not isinstance(attempted_provider_call, bool):
        attempted_provider_call = getattr(exc, "attempted_provider_call", None)
    if not isinstance(attempted_provider_call, bool):
        attempted_provider_call = detail_mapping.get("attempted_provider_call")
    if not isinstance(attempted_provider_call, bool):
        attempted_provider_call = True
    attempt_record["attempted_provider_call"] = attempted_provider_call
    provider_returned = attempt_record.get("provider_returned")
    if not isinstance(provider_returned, bool):
        provider_returned = (
            getattr(exc, "_aawm_provider_returned", False) is True
            or getattr(exc, "provider_returned", False) is True
            or detail_mapping.get("provider_returned") is True
        )
    attempt_record["provider_returned"] = provider_returned

    failure_phase = None
    for value in (
        attempt_record.get("failure_phase"),
        getattr(exc, "failure_phase", None),
        "provider_attempt",
    ):
        if (
            isinstance(value, str)
            and value
            and len(value) <= _MAX_ATTEMPT_FAILURE_PHASE_LENGTH
            and all(character.isalnum() or character in "._-" for character in value)
        ):
            failure_phase = value
            break
    attempt_record["failure_phase"] = failure_phase
    preflight_reason = getattr(exc, "preflight_reason", None)
    if (
        not isinstance(preflight_reason, str)
        or preflight_reason not in _opencode_go_preflight.OPENCODE_GO_PREFLIGHT_REASONS
    ):
        preflight_reason = detail_mapping.get("preflight_reason")
    if (
        isinstance(preflight_reason, str)
        and preflight_reason in _opencode_go_preflight.OPENCODE_GO_PREFLIGHT_REASONS
    ):
        attempt_record["preflight_reason"] = preflight_reason
    call_mode = getattr(exc, "opencode_go_call_mode", None)
    if (
        not isinstance(call_mode, str)
        or call_mode not in _opencode_go_preflight.OPENCODE_GO_PREFLIGHT_CALL_MODES
    ):
        call_mode = detail_mapping.get("opencode_go_call_mode")
    if (
        isinstance(call_mode, str)
        and call_mode in _opencode_go_preflight.OPENCODE_GO_PREFLIGHT_CALL_MODES
    ):
        attempt_record["opencode_go_call_mode"] = call_mode
    return attempted_provider_call


def _is_nous_credential_preflight_failure(
    exc: Any,
    *,
    candidate: Mapping[str, Any],
) -> bool:
    """Match the typed local Nous credential rejection without upstream errors."""
    detail = getattr(exc, "detail", None)
    error = detail.get("error") if isinstance(detail, Mapping) else None
    phase = error.get("phase") if isinstance(error, Mapping) else None
    return bool(
        str(candidate.get("provider") or "").strip().lower() == "nous"
        and getattr(exc, "status_code", None) == 400
        and isinstance(error, Mapping)
        and error.get("code") == "nous_credential_preflight"
        and isinstance(phase, str)
        and phase
        and len(phase) <= _MAX_ATTEMPT_FAILURE_PHASE_LENGTH
        and all(character.isalnum() or character in "._-" for character in phase)
        and getattr(exc, "failure_phase", None) == phase
        and getattr(exc, "attempted_provider_call", None) is False
        and getattr(exc, "provider_cooldown", None) is False
        and getattr(exc, "provider_attempt_charge", None) is False
    )


def _is_grok_native_version_preflight_failure(
    exc: Any,
    *,
    candidate: Mapping[str, Any],
) -> bool:
    """Match the request-local preflight signal only on the native Grok route."""
    if (
        str(candidate.get("provider") or "").strip().lower() != "xai"
        or str(candidate.get("route_family") or "").strip().lower()
        != "codex_grok_native_responses_adapter"
    ):
        return False
    return isinstance(exc, GrokNativeVersionPreflightError)


def _is_kimi_code_contract_preflight_failure(
    exc: Any,
    *,
    candidate: Mapping[str, Any],
) -> bool:
    """Match only a local Kimi contract refusal before provider egress."""
    if (
        str(candidate.get("provider") or "").strip().lower() != "kimi_code"
        or str(candidate.get("route_family") or "").strip().lower()
        != "codex_kimi_chat_completions_adapter"
        or getattr(exc, "status_code", None) != 503
        or getattr(exc, "attempted_provider_call", None) is True
    ):
        return False
    return isinstance(getattr(exc, "__cause__", None), KimiNativeContractError)


def _admission_mod():
    """Lazy admission import (safe under module rebinding)."""
    import sys

    mod = sys.modules.get(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.admission"
    )
    if mod is not None:
        return mod
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        admission as mod,
    )
    return mod


if TYPE_CHECKING:  # pragma: no cover - typing only
    from fastapi import Request
    from starlette.responses import Response

    from .types import Payload


# ---------------------------------------------------------------------------
# Injected lane-identity calculator (CFG-004 Wave A facade boundary)
# ---------------------------------------------------------------------------
#
# The candidate loop must NOT import ``cooldown_apply`` directly: that module
# owns the publication transaction and is a sibling owner.  The identity
# calculator is injected through this seam during god-module facade setup
# (``configure_candidate_loop_runtime``); the fallback below reproduces the
# canonical public-identity hash so the loop stays correct standalone and in
# tests that do not wire the integrator.


def _default_lane_identity_hash(*, candidate: dict[str, Any]) -> str:
    """Secret-safe identity hash from public candidate identity (fallback).

    Mirrors ``cooldown_apply.resolve_lane_identity_hash``: snapshot candidates
    use ``cooldown_identity_tag`` while static candidates retain the
    ``provider:model:route_family`` fallback. Identity never includes lane keys
    or credentials.
    """
    identity_input = str(candidate.get("cooldown_identity_tag") or "")
    if not identity_input:
        provider = str(candidate.get("provider") or "")
        model = str(candidate.get("model") or "")
        raw_route_family = candidate.get("route_family") or ""
        route_family = str(
            canonicalize_openrouter_native_responses_route_family(raw_route_family)
            or raw_route_family
        )
        identity_input = f"{provider}:{model}:{route_family}"
    return hashlib.sha256(identity_input.encode("utf-8")).hexdigest()


_resolve_lane_identity_hash_fn = _default_lane_identity_hash


def configure_candidate_loop_runtime(
    *,
    resolve_lane_identity_hash_fn: Optional[Any] = None,
) -> None:
    """Inject the canonical lane-identity calculator (facade boundary).

    The integrator wires ``cooldown_apply.resolve_lane_identity_hash`` here
    during god-module facade setup so the loop uses the single canonical
    implementation without importing ``cooldown_apply``.  Passing ``None``
    restores the built-in fallback.
    """
    global _resolve_lane_identity_hash_fn
    _resolve_lane_identity_hash_fn = (
        resolve_lane_identity_hash_fn
        if resolve_lane_identity_hash_fn is not None
        else _default_lane_identity_hash
    )


def _active_lane_identity_hash(*, candidate: dict[str, Any]) -> str:
    return _resolve_lane_identity_hash_fn(candidate=candidate)


_CODEX_COHERE_PROVIDER = "cohere"
_CODEX_COHERE_ROUTE_FAMILY = "codex_cohere_chat_completions_adapter"
_CODEX_COHERE_CHAT_V2_URL = httpx.URL("https://api.cohere.com/v2/chat")
_COHERE_COOLDOWN_SCOPE_DECISIONS = frozenset({"credential", "candidate", "none"})
_COHERE_COOLDOWN_SCOPE_ATTR = "_aawm_cohere_cooldown_scope"
_cohere_cooldown_scopes: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_CODEX_ZAI_CODING_PLAN_PROVIDER = "zai_coding_plan"
_CODEX_ZAI_CODING_PLAN_ROUTE_FAMILY = "codex_zai_coding_plan_chat_completions_adapter"
_CODEX_OPENCODE_GO_PROVIDER = "opencode_go"
_CODEX_OPENCODE_GO_ROUTE_FAMILY = "codex_opencode_go_adapter"


def _accepts_excluded_candidate_keys(select_candidate_fn: Any) -> bool:
    """Support CFG-040 legacy selectors without weakening the typed seam.

    Type-erased callbacks still receive the new keyword. Explicit historical
    keyword-only callbacks reject it, as do callbacks whose signature cannot
    be inspected safely, so omit it before selector traversal.
    """
    try:
        signature = inspect.signature(select_candidate_fn)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get("excluded_candidate_keys")
    if parameter is not None:
        return parameter.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
        )
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


_IN_FLIGHT_REDISPATCH_ERROR_CODES = frozenset(
    {
        "aawm_codex_auto_agent_in_flight_provider_cooling_down",
        "aawm_anthropic_auto_agent_in_flight_provider_cooling_down",
    }
)
_TYPED_REDISPATCH_ERROR_CODES = frozenset(
    {
        "aawm_codex_auto_agent_redispatch_required",
        "aawm_anthropic_auto_agent_redispatch_required",
        "aawm_session_owner_redispatch_required",
        "cursor_replay_state_bound_exceeded",
    }
)
_SUPPORTED_REDISPATCH_ERROR_CODES = (
    _IN_FLIGHT_REDISPATCH_ERROR_CODES | _TYPED_REDISPATCH_ERROR_CODES
)
_CURSOR_SESSION_CONTINUATION_FAILURE_MARKER = (
    "_cursor_session_continuation_failure"
)
_CURSOR_RETAINED_TRANSPORT_FAILURE_MARKER = "_cursor_retained_transport_failure"
_CURSOR_CONTINUATION_EVIDENCE_FIELD = "cursor_continuation_evidence"
_CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD = "cursor_sanitized_proto_structure"
_CURSOR_PROTO_STRUCTURE_MAX_DEPTH = 3
_CURSOR_PROTO_STRUCTURE_MAX_ITEMS = 64
_TERMINAL_ERROR_ALREADY_EMITTED_REQUEST_STATE_KEY = (
    "aawm_terminal_error_emitted"
)


def _request_terminal_error_already_emitted(request: Any) -> bool:
    state = getattr(request, "state", None)
    if state is None:
        return False
    try:
        return (
            getattr(
                state,
                _TERMINAL_ERROR_ALREADY_EMITTED_REQUEST_STATE_KEY,
                False,
            )
            is True
        )
    except Exception:
        return False


def _mark_request_terminal_error_emitted(request: Any) -> None:
    state = getattr(request, "state", None)
    if state is None:
        return
    try:
        setattr(state, _TERMINAL_ERROR_ALREADY_EMITTED_REQUEST_STATE_KEY, True)
    except Exception:
        pass


def _is_cursor_session_continuation_failure(
    exc: Any,
    *,
    candidate: Optional[Mapping[str, Any]] = None,
) -> bool:
    return bool(
        isinstance(candidate, Mapping)
        and candidate.get("provider") == "cursor_agent"
        and (
            getattr(exc, _CURSOR_SESSION_CONTINUATION_FAILURE_MARKER, False)
            or getattr(exc, _CURSOR_RETAINED_TRANSPORT_FAILURE_MARKER, False)
        )
    )


def _extract_cursor_sanitized_proto_structure(
    exc: Any,
    *,
    candidate: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    if candidate.get("provider") != "cursor_agent":
        return None
    detail = getattr(exc, "detail", None)
    if not isinstance(detail, Mapping):
        return None
    structure = detail.get(_CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD)
    if not isinstance(structure, Mapping):
        return None
    raw_fields = structure.get("fields")
    if not isinstance(raw_fields, list):
        return None

    item_count = 0

    def _copy_fields(
        fields: Any,
        *,
        depth: int,
    ) -> Optional[list[dict[str, Any]]]:
        nonlocal item_count
        if not isinstance(fields, list) or depth > _CURSOR_PROTO_STRUCTURE_MAX_DEPTH:
            return None

        copied_fields: list[dict[str, Any]] = []
        for raw_field in fields:
            if (
                item_count >= _CURSOR_PROTO_STRUCTURE_MAX_ITEMS
                or not isinstance(raw_field, Mapping)
            ):
                return None
            field_number = raw_field.get("field_number")
            wire_type = raw_field.get("wire_type")
            payload_length = raw_field.get("payload_length")
            if (
                isinstance(field_number, bool)
                or not isinstance(field_number, int)
                or field_number <= 0
                or isinstance(wire_type, bool)
                or not isinstance(wire_type, int)
                or not 0 <= wire_type <= 7
                or isinstance(payload_length, bool)
                or not isinstance(payload_length, int)
                or payload_length < 0
            ):
                return None

            item_count += 1
            copied_field: dict[str, Any] = {
                "field_number": field_number,
                "wire_type": wire_type,
                "payload_length": payload_length,
            }
            nested_fields = raw_field.get("nested_fields")
            if nested_fields is not None:
                if depth >= _CURSOR_PROTO_STRUCTURE_MAX_DEPTH:
                    return None
                copied_nested_fields = _copy_fields(
                    nested_fields,
                    depth=depth + 1,
                )
                if copied_nested_fields is None:
                    return None
                copied_field["nested_fields"] = copied_nested_fields
            copied_fields.append(copied_field)
        return copied_fields

    copied_fields = _copy_fields(raw_fields, depth=0)
    if copied_fields is None:
        return None
    return {"fields": copied_fields}


def _redispatch_error_codes(
    exc: Exception,
    detail_mapping: Mapping[str, Any],
) -> set[str]:
    detail_error = detail_mapping.get("error")
    detail_error = detail_error if isinstance(detail_error, Mapping) else {}
    return {
        str(value)
        for value in (
            detail_error.get("code"),
            detail_mapping.get("error_code"),
            getattr(exc, "error_code", None),
            getattr(exc, "code", None),
        )
        if value is not None
    }


def _validated_redispatch_terminal_metadata(
    exc: Exception,
    *,
    request: Any = None,
) -> Optional[dict[str, Any]]:
    """Extract only structured redispatch fields from an exception/detail."""
    detail = getattr(exc, "detail", None)
    detail_mapping = detail if isinstance(detail, Mapping) else {}
    detail_error = detail_mapping.get("error")
    detail_error = detail_error if isinstance(detail_error, Mapping) else {}
    redispatch_error_codes = _redispatch_error_codes(exc, detail_mapping)
    if not (
        bool(redispatch_error_codes & _SUPPORTED_REDISPATCH_ERROR_CODES)
    ):
        return None

    def _first_value(*values: Any) -> Any:
        for value in values:
            if value is not None:
                return value
        return None

    raw_status_code = _first_value(
        getattr(exc, "status_code", None),
        detail_mapping.get("error_status_code"),
        detail_mapping.get("status_code"),
        detail_error.get("status_code"),
    )
    try:
        status_code = int(raw_status_code)
    except (TypeError, ValueError):
        status_code = 409
    if isinstance(raw_status_code, bool) or not 400 <= status_code <= 599:
        status_code = 409

    error_code = _first_value(
        detail_error.get("code"),
        detail_mapping.get("error_code"),
        getattr(exc, "error_code", None),
        getattr(exc, "code", None),
    )
    error_type = _first_value(
        detail_error.get("type"),
        detail_mapping.get("error_type"),
        getattr(exc, "error_type", None),
        getattr(exc, "type", None),
    )
    failure_phase = _first_value(
        detail_mapping.get("failure_phase"),
        getattr(exc, "failure_phase", None),
    )
    code_text = str(error_code) if error_code is not None else ""
    is_in_flight = code_text in _IN_FLIGHT_REDISPATCH_ERROR_CODES
    event_type = (
        "in_flight_pinned_session_cooldown"
        if is_in_flight
        else "redispatch_required"
    )
    candidate_status = (
        "pinned_session_cooldown" if is_in_flight else "redispatch_required"
    )
    failure_class = _first_value(
        detail_mapping.get("failure_class"),
        detail_mapping.get("error_class"),
        getattr(exc, "failure_class", None),
        "in_flight_pinned_session_cooldown" if is_in_flight else "redispatch_required",
    )
    candidate = _first_value(
        detail_mapping.get("candidate"),
        getattr(exc, "candidate", None),
    )
    if not isinstance(candidate, Mapping):
        candidate = None
    extra_fields: dict[str, Any] = {}
    if _request_terminal_error_already_emitted(request):
        extra_fields["_aawm_terminal_error_already_emitted"] = True
    return {
        "detail": detail,
        "candidate": dict(candidate) if isinstance(candidate, Mapping) else None,
        "event_type": event_type,
        "candidate_status": candidate_status,
        "failure_phase": str(
            failure_phase
            or ("session_affinity_cooldown" if is_in_flight else "candidate_selection")
        ),
        "error_status_code": status_code,
        "error_code": error_code,
        "error_type": error_type,
        "failure_class": str(failure_class),
        "extra_fields": extra_fields,
    }


def _emit_validated_redispatch_terminal_event(
    *,
    exc: Exception,
    request: Any,
    alias_family: str,
    alias_model: str,
    request_body: dict[str, Any],
    selection: Optional[Mapping[str, Any]] = None,
    attempts: list[dict[str, Any]],
    emit_pre_attempt_terminal_event: Any,
) -> bool:
    metadata = _validated_redispatch_terminal_metadata(exc, request=request)
    if metadata is None:
        return False
    if metadata["extra_fields"].get("_aawm_terminal_error_already_emitted"):
        return True
    terminal_candidate = metadata["candidate"]
    if terminal_candidate is None and isinstance(selection, Mapping):
        selected_candidate = selection.get("candidate")
        if isinstance(selected_candidate, Mapping):
            terminal_candidate = dict(selected_candidate)
    try:
        emit_pre_attempt_terminal_event(
            alias_family=alias_family,
            alias_model=alias_model,
            request=request,
            request_body=request_body,
            event_type=metadata["event_type"],
            candidate_status=metadata["candidate_status"],
            failure_phase=metadata["failure_phase"],
            error_status_code=metadata["error_status_code"],
            error_code=metadata["error_code"],
            candidate=terminal_candidate,
            selection=selection,
            attempts=attempts,
            detail=metadata["detail"],
            failure_class=metadata["failure_class"],
            error_type=metadata["error_type"],
            redispatch_required=True,
            extra_fields=metadata["extra_fields"],
        )
    except Exception:
        # Terminal observability must not replace the validated client error.
        return True
    _mark_request_terminal_error_emitted(request)
    return True


def _remember_cohere_cooldown_scope(exc: Exception, scope: str) -> None:
    """Remember a Cohere scope decision without storing credential material."""

    if scope not in _COHERE_COOLDOWN_SCOPE_DECISIONS:
        return
    try:
        setattr(exc, _COHERE_COOLDOWN_SCOPE_ATTR, scope)
    except (AttributeError, TypeError):
        pass
    try:
        _cohere_cooldown_scopes[exc] = scope
    except TypeError:
        return


def _recall_cohere_cooldown_scope(exc: Exception) -> Optional[str]:
    """Read a remembered scope, including exceptions that cannot be weak-referenced.

    ``WeakKeyDictionary.get`` raises ``TypeError`` for ordinary ``Exception``,
    ``ValueError``, ``TypeError``, and ``RuntimeError`` instances. The writer
    already stores the decision as an attribute in that case.
    """

    scope: Optional[str] = None
    try:
        scope = _cohere_cooldown_scopes.get(exc)
    except TypeError:
        scope = None
    if scope not in _COHERE_COOLDOWN_SCOPE_DECISIONS:
        scope = getattr(exc, _COHERE_COOLDOWN_SCOPE_ATTR, None)
    if scope in _COHERE_COOLDOWN_SCOPE_DECISIONS:
        return scope
    return None


def _apply_cohere_credential_cooldown_scope(
    plan: CooldownPublicationPlan,
    *,
    candidate: dict[str, Any],
    scope: Optional[str],
    cooldown_seconds: float,
    credential_sentinel: Optional[str],
) -> CooldownPublicationPlan:
    """Publish key-wide Cohere failures on the attempt's captured sentinel.

    Candidate scope keeps the model key from the existing resolver. Credential
    scope replaces that key with the fingerprint captured when this attempt
    selected its key. A later canonical key is not read here, so an in-flight
    failure cannot cool a key that replaced it. No-scope decisions and a
    missing fingerprint publish nothing. Duration stays whatever the existing
    resolver already computed.
    """

    if scope is None or candidate.get("provider") != _CODEX_COHERE_PROVIDER:
        return plan
    preserved = {
        "grok_account_quota_exhausted": plan.grok_account_quota_exhausted,
        "kimi_failure_metadata": plan.kimi_failure_metadata,
    }
    if scope == "candidate":
        return plan
    if scope == "none":
        return CooldownPublicationPlan(applied_scope="none", **preserved)
    cooldown_key = cohere_credential_lane_cooldown_key(
        candidate,
        credential_sentinel,
    )
    duration = max(0.0, float(cooldown_seconds))
    if cooldown_key is None or duration <= 0:
        return CooldownPublicationPlan(applied_scope="none", **preserved)
    return CooldownPublicationPlan(
        memory_keys=(cooldown_key,),
        durable_keys=(cooldown_key,),
        duration_seconds=duration,
        applied_scope="credential",
        **preserved,
    )


def _apply_zen_account_cooldown_scope(
    plan: CooldownPublicationPlan,
    *,
    request: Any,
    candidate: dict[str, Any],
    exc: Exception,
) -> CooldownPublicationPlan:
    """Retarget a gate-authorized Zen cooldown onto the account sentinel.

    Model and format failures keep the candidate key from the shared resolver.
    Account scope is taken only from the typed ``ZenFailure``. Message text is
    not consulted. Each publication channel is retargeted only when that
    channel already has keys, so a memory-only plan does not gain a durable
    account cooldown. The same sentinel is excluded for the rest of this
    request so the other Zen model is not called.
    """

    from .failure_vocabulary import ZenFailure
    from .selection import _exclude_codex_auto_agent_request_local_candidate

    if candidate.get("provider") != "opencode_zen":
        return plan
    failure = getattr(exc, "_aawm_zen_failure", None)
    if (
        not isinstance(failure, ZenFailure)
        or failure.origin != "upstream"
        or failure.scope != "account"
    ):
        return plan
    cooldown_key = zen_account_cooldown_key(
        candidate,
        read_zen_account_sentinel(exc),
    )
    if cooldown_key is None:
        return plan
    _exclude_codex_auto_agent_request_local_candidate(
        request,
        cooldown_key=cooldown_key,
    )
    if not plan.memory_keys and not plan.durable_keys:
        return plan
    return CooldownPublicationPlan(
        memory_keys=(cooldown_key,) if plan.memory_keys else (),
        durable_keys=(cooldown_key,) if plan.durable_keys else (),
        duration_seconds=max(0.0, float(plan.duration_seconds)),
        applied_scope="account",
        grok_account_quota_exhausted=plan.grok_account_quota_exhausted,
        kimi_failure_metadata=plan.kimi_failure_metadata,
        allow_ttl_shrink=False,
        expires_at_epoch=plan.expires_at_epoch,
    )


def _classify_codex_cohere_candidate_failure(
    exc: Exception,
    *,
    candidate: Optional[dict[str, Any]],
    is_codex_alias: bool,
    attempted_provider_call: bool = False,
) -> Optional[str]:
    """Translate direct Cohere failures into the enforced Codex vocabulary."""

    if (
        not is_codex_alias
        or not isinstance(candidate, dict)
        or candidate.get("provider") != _CODEX_COHERE_PROVIDER
        or candidate.get("route_family") != _CODEX_COHERE_ROUTE_FAMILY
    ):
        return None

    selected_upstream_model = str(candidate.get("model") or "").strip()
    cohere_model_prefix = f"{_CODEX_COHERE_PROVIDER}/"
    if selected_upstream_model.casefold().startswith(cohere_model_prefix):
        selected_upstream_model = selected_upstream_model[len(cohere_model_prefix) :]
    classification = classify_cohere_failure(
        url=_CODEX_COHERE_CHAT_V2_URL,
        custom_llm_provider=str(candidate.get("provider") or ""),
        status_code=_error_signals._extract_adapter_exception_status_code(exc),
        exc=exc,
        attempted_provider_call=attempted_provider_call,
        provider_returned=(
            getattr(exc, "_aawm_provider_returned", False) is True
        ),
        route_family=str(candidate.get("route_family") or ""),
        selected_upstream_model=selected_upstream_model or None,
    )
    if (
        classification is not None
        and classification.failure_class == COHERE_CANCELLATION_FAILURE_CLASS
    ):
        return COHERE_CANCELLATION_FAILURE_CLASS
    if classification is None:
        return None
    _remember_cohere_cooldown_scope(exc, classification.cooldown_scope)
    if not classification.advance_fresh_candidate:
        return None
    if classification.name == "cohere_timeout_connectivity":
        return "upstream_timeout"
    if classification.name in {"cohere_timeout_status", "cohere_transient_upstream"}:
        return "upstream_transient_internal"
    mapped_error_class = {
        "auth": "provider_terminal_error",
        "quota_exhausted": "usage_limit_reached",
        "rate_limit": "rate_limited",
        "model_unavailable": "candidate_unavailable",
        "provider_4xx_other": "provider_terminal_error",
        "provider_5xx": "provider_terminal_error",
        "transient": "provider_terminal_error",
    }.get(classification.failure_class)
    if (
        classification.name == "cohere_monthly_trial_exhausted"
        and mapped_error_class == "usage_limit_reached"
    ):
        stamp_cohere_monthly_quota_marker(exc)
    if (
        classification.name == "cohere_billing_exhausted"
        and mapped_error_class == "usage_limit_reached"
    ):
        stamp_cohere_billing_ceiling_marker(exc)
    return mapped_error_class


def _classify_codex_opencode_go_candidate_failure(
    exc: Exception,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool = False,
) -> Optional[str]:
    """Map typed OpenCode Go failures onto the shared Codex retry vocabulary."""

    if (
        not isinstance(candidate, dict)
        or candidate.get("provider") != _CODEX_OPENCODE_GO_PROVIDER
        or candidate.get("route_family")
        not in (None, _CODEX_OPENCODE_GO_ROUTE_FAMILY)
    ):
        return None

    stamped_provider_returned = getattr(exc, "_aawm_provider_returned", None)
    classification = classify_opencode_go_failure(
        exc=exc,
        custom_llm_provider=str(candidate.get("provider") or ""),
        status_code=_error_signals._extract_adapter_exception_status_code(exc),
        attempted_provider_call=attempted_provider_call,
        provider_returned=(
            stamped_provider_returned
            if isinstance(stamped_provider_returned, bool)
            else None
        ),
    )
    if classification is None:
        return None
    apply_opencode_go_failure_classification(exc, classification)
    return classification.failure_class


_ZAI_CODING_PLAN_KIND_TO_ERROR_CLASS = {
    ZAICodingPlanFailureKind.AUTH: "provider_terminal_error",
    ZAICodingPlanFailureKind.QUOTA: "usage_limit_reached",
    ZAICodingPlanFailureKind.RATE: "rate_limited",
    ZAICodingPlanFailureKind.CAPACITY: "capacity_exhausted",
    ZAICodingPlanFailureKind.MODEL_UNAVAILABLE: "candidate_unavailable",
    ZAICodingPlanFailureKind.VALIDATION: "provider_terminal_error",
    ZAICodingPlanFailureKind.ROUTING: "provider_terminal_error",
    ZAICodingPlanFailureKind.FORBIDDEN: "provider_forbidden",
}


def _record_coding_plan_throttle(
    exc: Exception, attempt: dict[str, Any], candidate: dict[str, Any]
) -> None:
    """Keep bounded provider evidence before a continuation veto ends the attempt."""
    if _error_signals._extract_adapter_exception_status_code(exc) != 429:
        return
    raw_code = getattr(exc, "_aawm_zai_business_code", None)
    if raw_code is None:
        _, raw_code = _error_signals._extract_codex_auto_agent_error_type_and_code(exc)
    code = _error_signals._safe_zai_coding_plan_business_code(raw_code)
    failure = classify_zai_coding_plan_failure(status_code=429, error_code=code)
    if code is not None and 1000 <= code <= 9999:
        attempt["zai_business_code"] = code
    attempt["zai_throttle_kind"] = failure.kind.value
    wait = getattr(exc, "_aawm_zai_reset_after_seconds", None)
    if wait is None:
        wait = _error_signals._parse_codex_auto_agent_header_wait_seconds(
            exc, candidate=candidate
        )
    if isinstance(wait, (int, float)) and 0 <= wait <= 604800:
        attempt["zai_reset_after_seconds"] = wait


def _classify_codex_zai_coding_plan_candidate_failure(
    exc: Exception,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool = True,
) -> Optional[str]:
    """Map Coding Plan business codes onto the shared Codex retry vocabulary.

    1113 on the coding base is a wrong-base / wrong-key routing defect, not
    ordinary-balance recharge. Model-unavailable business codes require both
    an attempted call, explicit provider-return attribution, and an HTTP 400
    or 404 response. A 401 or 403 with no recognized business code is a
    bounded ``provider_forbidden`` outcome only after an attempted,
    provider-returned call. Unknown codes return ``None`` so generic
    classifiers can still inspect HTTP status.
    """

    if (
        not isinstance(candidate, dict)
        or candidate.get("provider") != _CODEX_ZAI_CODING_PLAN_PROVIDER
    ):
        return None
    route_family = candidate.get("route_family")
    if route_family not in (None, _CODEX_ZAI_CODING_PLAN_ROUTE_FAMILY):
        return None

    _error_type, error_code = _error_signals._extract_codex_auto_agent_error_type_and_code(
        exc
    )
    failure = classify_zai_coding_plan_failure(
        status_code=_error_signals._extract_adapter_exception_status_code(exc),
        error_code=error_code,
        upstream_id=candidate.get("model"),
    )
    if failure.kind == ZAICodingPlanFailureKind.MODEL_UNAVAILABLE and (
        not attempted_provider_call
        or getattr(exc, "_aawm_provider_returned", False) is not True
        or failure.status_code not in {400, 404}
    ):
        return "provider_terminal_error"
    if failure.kind == ZAICodingPlanFailureKind.FORBIDDEN and (
        not attempted_provider_call
        or (
            getattr(exc, "_aawm_provider_returned", False) is not True
            and getattr(exc, "provider_returned", False) is not True
        )
    ):
        # A local missing-key authentication error is terminal even though
        # the status is a codeless 401. A plain unmarked 401 stays None.
        if _exception_chain_contains_type(exc, ZAICodingPlanAuthenticationError):
            return "provider_terminal_error"
        return None
    if failure.kind == ZAICodingPlanFailureKind.FORBIDDEN:
        setattr(exc, "_aawm_zai_coding_plan_safe_failure", "provider_forbidden")
    if (
        failure.kind == ZAICodingPlanFailureKind.QUOTA
        and _error_signals._zai_coding_plan_account_quota_is_provider_attributed(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )
    ):
        # The loop classifies Coding Plan failures before the generic
        # exhaustion classifier. Provider-attributed account quota must
        # publish the shared key instead of a candidate usage-limit key.
        # A local or unmarked 429 keeps the candidate class below.
        return CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS
    if failure.kind != ZAICodingPlanFailureKind.UNKNOWN:
        return _ZAI_CODING_PLAN_KIND_TO_ERROR_CLASS.get(failure.kind)
    if _exception_chain_contains_type(exc, ZAICodingPlanAuthenticationError):
        return "provider_terminal_error"
    return None


def _classify_codex_fresh_auth_failure(
    exc: Exception,
    *,
    candidate: Optional[dict[str, Any]],
    selection: dict[str, Any],
    is_codex_alias: bool,
    has_continuation_state: bool,
    has_previous_response_id: bool,
    attempted_provider_call: bool,
) -> Optional[str]:
    """Advance past generic provider auth failures on fresh Codex requests."""
    if (
        not is_codex_alias
        or not isinstance(candidate, dict)
        or has_continuation_state
        or has_previous_response_id
        or selection.get("has_account_bound_state")
        or not attempted_provider_call
        or _error_signals._extract_adapter_exception_status_code(exc) != 401
        or _codex_oauth_mod.is_direct_codex_token_invalidated_error(exc)
    ):
        return None
    return "provider_terminal_error"


def _is_managed_xai_oauth_candidate(candidate: Any) -> bool:
    if not isinstance(candidate, Mapping):
        return False
    return (
        candidate.get("provider") == "xai"
        and candidate.get("route_family")
        in {
            "codex_xai_oauth_responses_adapter",
            "anthropic_xai_oauth_responses_adapter",
            "codex_auto_agent_xai_oauth_responses",
        }
    )


async def _try_managed_xai_oauth_generation_retry(
    *,
    request: Any,
    candidate: Mapping[str, Any],
    exc: BaseException,
    attempted_provider_call: bool,
) -> Optional[Any]:
    """Accept one changed same-account managed xAI snapshot after a 401."""

    if (
        not attempted_provider_call
        or not _is_managed_xai_oauth_candidate(candidate)
        or _error_signals._extract_adapter_exception_status_code(exc) != 401
        or (
            getattr(exc, "_aawm_provider_returned", False) is not True
            and getattr(exc, "provider_returned", False) is not True
        )
        or getattr(exc, "pre_commit_retry_exhausted", False) is True
    ):
        return None
    failure_phase = getattr(exc, "failure_phase", None)
    if isinstance(failure_phase, str) and (
        "post_first_byte" in failure_phase
        or "stream_interrupted" in failure_phase
        or "post_commit" in failure_phase
    ):
        return None

    from litellm.llms.xai.oauth import (
        bind_xai_oauth_snapshot_to_request,
        get_xai_oauth_snapshot_from_request,
        reread_xai_oauth_snapshot_after_401,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.xai_oauth import (
        preserve_xai_oauth_snapshot_refresh_context,
    )

    snapshot = get_xai_oauth_snapshot_from_request(request)
    if snapshot is None:
        return None
    try:
        refreshed_snapshot = await reread_xai_oauth_snapshot_after_401(snapshot)
    except Exception:
        # Missing, malformed, expired, or replaced-account material is not
        # eligible for recovery; preserve the original provider 401.
        return None
    if refreshed_snapshot is None:
        return None
    bind_xai_oauth_snapshot_to_request(request, refreshed_snapshot)
    preserve_xai_oauth_snapshot_refresh_context(request, refreshed_snapshot)
    return refreshed_snapshot


def _classify_kimi_invalid_request_failure(
    exc: Exception,
    *,
    candidate: Optional[dict[str, Any]],
    kimi_failure_metadata: Optional[dict[str, Any]],
) -> Optional[str]:
    if (
        not isinstance(candidate, dict)
        or candidate.get("provider") != "kimi_code"
        or (
            kimi_failure_metadata is not None
            and (
                kimi_failure_metadata.get("kind") != "malformed"
                or kimi_failure_metadata.get("scope") != "none"
            )
        )
    ):
        return None
    detail = getattr(exc, "detail", None)
    detail_error = detail.get("error") if isinstance(detail, dict) else None
    status_code = _error_signals._extract_adapter_exception_status_code(exc)
    if (
        status_code in {400, 422}
        and isinstance(detail_error, dict)
        and detail_error.get("code") == "kimi_code_invalid_request"
    ):
        return "kimi_code_no_cooldown"
    return None


def _exception_chain_contains_type(
    exc: BaseException, expected: type[BaseException]
) -> bool:
    current: Optional[BaseException] = exc
    seen: set[int] = set()
    for _ in range(8):
        if current is None or id(current) in seen:
            return False
        if isinstance(current, expected):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _proxy_exception_for_unclassified_probe_failure(exc: Exception) -> Exception:
    """Turn an unclassified alias-probe failure into a FastAPI-safe HTTP error.

    Raw OpenRouter/BadRequest/ZAI exceptions leak as uvicorn
    ``Exception in ASGI application`` plus a full traceback. HTTPException
    and ProxyException are already FastAPI-safe. A recognized provider HTTP
    status (4xx/5xx) is preserved; anything without a valid status is an
    internal error (HTTP 500), never a client error.
    """

    if isinstance(exc, (HTTPException, ProxyException)):
        return exc
    if _exception_chain_contains_type(exc, XaiOAuthIdentityMismatchError):
        message = (
            "xAI OAuth auto-agent candidate requires a valid managed xAI "
            f"OAuth credential: {exc}"
        )
        proxy_exc = ProxyException(
            message=message,
            type="rate_limit_error",
            param="model",
            code=429,
        )
        setattr(proxy_exc, "failure_phase", "credential_readiness")
        setattr(proxy_exc, "attempted_provider_call", False)
        setattr(proxy_exc, "_aawm_xai_identity_readiness", True)
        proxy_exc.detail = {
            "error": {
                "message": message,
                "code": "aawm_codex_auto_agent_candidate_unavailable",
            },
            "failure_phase": "credential_readiness",
            "attempted_provider_call": False,
        }
        return proxy_exc
    status_code = _error_signals._extract_adapter_exception_status_code(exc)
    if status_code is None or not (400 <= int(status_code) <= 599):
        proxy_exc = ProxyException(
            message=str(getattr(exc, "message", str(exc))),
            type="internal_server_error",
            param="model",
            code=500,
        )
        setattr(proxy_exc, "_aawm_alias_failure_origin", exc)
        return proxy_exc
    proxy_exc = ProxyException(
        message=str(getattr(exc, "message", str(exc))),
        type=str(getattr(exc, "type", "invalid_request_error") or "invalid_request_error"),
        param="model",
        code=status_code,
    )
    setattr(proxy_exc, "_aawm_alias_failure_origin", exc)
    return proxy_exc


def _kimi_parallel_gate_for_candidate(candidate: object) -> Optional[KimiParallelGate]:
    """Build the shared concurrency gate when this Kimi candidate declares a limit.

    Other providers, a missing limit, and a missing account hash return None
    so the transport runs without a Kimi lease. The gate uses the shared
    admission table; it does not keep a private semaphore.
    """

    if not isinstance(candidate, Mapping) or candidate.get("provider") != "kimi_code":
        return None
    raw_limit = candidate.get("parallel_limit")
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1:
        return None
    account_hash = candidate.get("account_hash") or candidate.get("kimi_account_hash")
    if not isinstance(account_hash, str) or not account_hash.strip():
        return None
    return KimiParallelGate(limit=raw_limit, account_hash=account_hash.strip())


async def handle_alias_route(  # noqa: PLR0915
    services: AliasRouteServices,
    *,
    alias_family: str,
    alias_model: str,
    request: "Request",
    prepared_request_body: "Payload",
    max_candidate_attempts: int,
    get_active_cooldown_state_fn: GetActiveCooldownStateFn,
    attempts_metadata_key: str,
    skipped_candidates_metadata_key: str,
    no_candidate_detail: str,
    log_label: str,
) -> "Response":
    """Shared Anthropic/Codex auto-agent alias candidate loop (RR-054 #10)."""
    # Late import to break the module-scope cycle with the god-module.
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as _lpe
    from litellm.proxy.pass_through_endpoints import (
        pass_through_endpoints as _passthrough_helpers,
    )

    _codex_auto_agent_request_has_continuation_state = _lpe._codex_auto_agent_request_has_continuation_state
    _get_codex_auto_agent_native_grok_continuation_transient_max_attempts = (
        _lpe._get_codex_auto_agent_native_grok_continuation_transient_max_attempts
    )
    _codex_auto_agent_candidate_public_shape = _lpe._codex_auto_agent_candidate_public_shape
    _record_auto_agent_alias_attempt_started = _lpe._record_auto_agent_alias_attempt_started
    _is_auto_agent_alias_in_flight_cooldown_http_exception = _lpe._is_auto_agent_alias_in_flight_cooldown_http_exception
    _emit_auto_agent_alias_pre_attempt_terminal_event = _lpe._emit_auto_agent_alias_pre_attempt_terminal_event
    _emit_auto_agent_alias_no_candidate_event = _lpe._emit_auto_agent_alias_no_candidate_event
    _get_safe_kimi_code_probe_failure_metadata = _lpe._get_safe_kimi_code_probe_failure_metadata
    _classify_kimi_code_auto_agent_probe_failure = _lpe._classify_kimi_code_auto_agent_probe_failure
    _classify_codex_auto_agent_retryable_exhaustion_impl = (
        _lpe._classify_codex_auto_agent_retryable_exhaustion
    )
    _is_codex_auto_agent_grok_account_quota_exhaustion = _lpe._is_codex_auto_agent_grok_account_quota_exhaustion
    _get_codex_auto_agent_cooldown_seconds = _lpe._get_codex_auto_agent_cooldown_seconds
    _record_codex_failure_evidence = _lpe._record_codex_failure_evidence
    _update_codex_auto_agent_retryable_attempt_record = _lpe._update_codex_auto_agent_retryable_attempt_record
    _exclude_codex_auto_agent_request_local_candidate_without_cooldown = (
        _lpe._exclude_codex_auto_agent_request_local_candidate_without_cooldown
    )
    _codex_oauth_candidate_slot = _lpe._codex_oauth_candidate_slot
    _plan_codex_oauth_account_failover = (
        _lpe._plan_codex_oauth_account_failover
    )
    _apply_request_local_cooldown_from_plan = _lpe._apply_request_local_cooldown_from_plan
    _record_auto_agent_alias_attempt_failure = _lpe._record_auto_agent_alias_attempt_failure
    from . import attempt_records as _attempt_records

    _attach_schema_rejection_to_attempt_record = (
        _attempt_records._attach_schema_rejection_to_attempt_record
    )
    _attach_opencode_go_rejection_to_attempt_record = (
        _attempt_records._attach_opencode_go_rejection_to_attempt_record
    )
    _record_auto_agent_alias_attempt_success = getattr(
        _lpe,
        "_record_auto_agent_alias_attempt_success",
        _attempt_records._record_auto_agent_alias_attempt_success,
    )
    _bind_auto_agent_alias_request_identity = (
        _attempt_records._bind_auto_agent_alias_request_identity
    )
    _stock_fork_fingerprint_body = (
        _attempt_records.stock_fork_fingerprint_body
    )
    _mark_auto_agent_alias_request_failover_pending = (
        _attempt_records._mark_auto_agent_alias_request_failover_pending
    )
    _mark_auto_agent_alias_request_terminal_failure = (
        _attempt_records._mark_auto_agent_alias_request_terminal_failure
    )
    _is_codex_auto_agent_native_grok_continuation_transient_retry_eligible = (
        _lpe._is_codex_auto_agent_native_grok_continuation_transient_retry_eligible
    )
    _is_codex_auto_agent_native_grok_4_5_candidate = _lpe._is_codex_auto_agent_native_grok_4_5_candidate
    _plan_codex_auto_agent_native_grok_continuation_transient_retry = (
        _lpe._plan_codex_auto_agent_native_grok_continuation_transient_retry
    )
    _get_codex_auto_agent_source_error_summary = _lpe._get_codex_auto_agent_source_error_summary
    _extract_adapter_exception_status_code = _lpe._extract_adapter_exception_status_code
    _merge_passthrough_request_shape_metadata = (
        _passthrough_helpers._merge_passthrough_request_shape_metadata
    )
    _build_passthrough_request_shape_summary = (
        _passthrough_helpers._build_passthrough_request_shape_summary
    )
    verbose_proxy_logger = _lpe.verbose_proxy_logger
    status = _lpe.status
    HTTPException = _lpe.HTTPException
    raise_authenticated_continuation_unavailable_fn = (
        _lpe._raise_codex_auto_agent_authenticated_continuation_unavailable
    )

    select_candidate_fn = services.select_candidate_fn
    perform_candidate_request_fn = services.perform_candidate_request_fn
    resolve_cooldown_publication_fn = services.resolve_cooldown_publication_fn
    publish_cooldown_memory_fn = services.publish_cooldown_memory_fn
    persist_cooldown_fn = services.persist_cooldown_fn
    set_session_affinity_fn = services.set_session_affinity_fn
    add_alias_metadata_fn = services.add_alias_metadata_fn
    raise_redispatch_required_fn = services.raise_redispatch_fn
    is_codex_alias = validate_alias_family(alias_family) == "codex"
    alpha_probe_control = None
    _build_alpha_probe_receipt = None
    _is_codex_oauth_account_candidate = None
    if is_codex_alias:
        from . import selection as _selection
        from .alpha_probe_control import (
            build_alpha_probe_receipt as _build_alpha_probe_receipt,
            get_alpha_probe_control as _get_alpha_probe_control,
        )

        alpha_probe_control = _get_alpha_probe_control(request)
        _is_codex_oauth_account_candidate = (
            _selection._is_codex_oauth_account_candidate
        )

    def _get_openai_alpha_capacity_retry_coordinator(
        candidate: dict[str, Any],
    ) -> Optional[OpenAIAlphaCapacityRetryCoordinator]:
        if not _error_signals._is_openai_alpha_capacity_retry_enabled(
            request=request,
            candidate=candidate,
            is_codex_alias=is_codex_alias,
        ):
            return None
        return get_or_create_openai_alpha_capacity_retry_coordinator(
            request,
            target_identity=_build_openai_capacity_target_identity(
                provider="openai",
                model=str(candidate.get("model") or ""),
                upstream_url=_lpe._codex_oauth_responses_target_url(),
            ),
            namespace=get_aawm_alias_routing_state_namespace(),
            account_context={
                "account_hash": candidate.get("codex_oauth_account_hash"),
                "lane_key": candidate.get("codex_oauth_lane_key"),
            },
        )

    def _classify_codex_auto_agent_retryable_exhaustion(
        exc: Any,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> Optional[str]:
        if (
            not attempted_provider_call
            and _is_grok_native_version_preflight_failure(
                exc,
                candidate=candidate or {},
            )
        ):
            return "candidate_unavailable"
        if (
            not attempted_provider_call
            and _is_managed_xai_oauth_candidate(candidate)
            and _exception_chain_contains_type(
                exc,
                XaiOAuthIdentityMismatchError,
            )
        ):
            return "candidate_unavailable"
        classifier_kwargs: dict[str, Any] = {
            "candidate": candidate,
            "attempted_provider_call": attempted_provider_call,
        }
        try:
            classifier_signature = inspect.signature(
                _classify_codex_auto_agent_retryable_exhaustion_impl
            )
        except (TypeError, ValueError):
            classifier_signature = None
        if classifier_signature is None or (
            "openai_alpha_capacity_retry_enabled"
            in classifier_signature.parameters
            or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in classifier_signature.parameters.values()
            )
        ):
            classifier_kwargs["openai_alpha_capacity_retry_enabled"] = (
                _error_signals._is_openai_alpha_capacity_retry_enabled(
                    request=request,
                    candidate=candidate,
                    is_codex_alias=is_codex_alias,
                )
            )
        return _classify_codex_auto_agent_retryable_exhaustion_impl(
            exc,
            **classifier_kwargs,
        )

    def _observe_capacity_recovery(
        failure_exc: Exception,
        *,
        candidate: Optional[dict[str, Any]],
        error_class: Optional[str],
        alternate_route_available: bool,
        same_route_retry_available: bool = True,
        redispatch_available: Optional[bool] = None,
    ):
        provider_returned = getattr(failure_exc, "_aawm_provider_returned", None)
        if not isinstance(provider_returned, bool):
            provider_returned = getattr(failure_exc, "provider_returned", None)
        if not isinstance(provider_returned, bool) and isinstance(candidate, dict):
            candidate_provider_returned = candidate.get("provider_returned")
            if isinstance(candidate_provider_returned, bool):
                provider_returned = candidate_provider_returned
        if (
            not isinstance(provider_returned, bool)
            and attempts
            and isinstance(attempts[-1], dict)
        ):
            attempt_provider_returned = attempts[-1].get("provider_returned")
            if isinstance(attempt_provider_returned, bool):
                provider_returned = attempt_provider_returned
        status_code = _extract_adapter_exception_status_code(failure_exc)
        error_payload = getattr(failure_exc, "error_payload", None)
        if not isinstance(error_payload, Mapping):
            error_payload = None
        event_type = getattr(failure_exc, "error_type", None)
        decision = capacity_recovery_owner.observe(
            CapacityRecoveryObservation(
                provider_returned=provider_returned,
                status_code=status_code,
                error_class=error_class,
                retryable=bool(getattr(failure_exc, "retryable", False))
                or (error_class == "token_invalidated" and provider_returned is True and status_code == 401),
                commitment=get_request_openai_wire_commitment(request),
                continuation=_provider_owned_continuation(),
                cancelled=False,
                ledger_valid=not getattr(
                    failure_exc, "aawm_call_ledger_exhausted", False
                ),
                alternate_route_available=alternate_route_available,
                redispatch_available=(
                    bool(callable(raise_redispatch_required_fn))
                    if redispatch_available is None
                    else bool(redispatch_available)
                ),
                same_route_retry_available=same_route_retry_available,
                error_payload=error_payload,
                event_type=event_type,
                ledger_snapshot=(
                    get_request_provider_call_ledger(request).snapshot()
                    if get_request_provider_call_ledger(request) is not None
                    else None
                ),
                observation_key=failure_exc,
            )
        )
        attempt = attempts[-1] if attempts else None
        if isinstance(attempt, dict):
            attempt["capacity_recovery_decision"] = decision.to_metadata()
        annotate_capacity_recovery(request, decision)
        if (
            provider_returned is True
            and decision.action
            in {
                CapacityRecoveryAction.RETRY_SAME_ROUTE,
                CapacityRecoveryAction.ROUTE_TRANSITION,
                CapacityRecoveryAction.REDISPATCH,
            }
        ):
            authorize_capacity_recovery_replay(
                request,
                allow_unknown_semantics=(
                    isinstance(error_payload, Mapping)
                    and event_type == "response.failed"
                ),
            )
        return decision

    replay_safety = (
        _session_affinity_mod().classify_session_owner_replay_safety_body(
            prepared_request_body
        )
        if is_codex_alias
        and alias_model in {"codex-auto-review", "auto-review"}
        else None
    )
    codex_failure_evidence_alias = alias_model if is_codex_alias else None
    failed_provider_candidate_keys: set[str] = set()
    deterministically_ineligible_candidate_keys: set[str] = set()
    pending_capacity_route_transition: Optional[CapacityRecoveryDecision] = None
    pending_capacity_route_transition_from_key: Optional[str] = None

    register_aawm_route_rollup_access_log_replacement(request)
    _bind_auto_agent_alias_request_identity(request)
    attempts: list[dict[str, Any]] = []
    request_outcome = _attempt_records._auto_agent_alias_request_outcome_state(request)
    request_outcome["attempts"] = attempts
    capacity_recovery_owner = get_or_create_capacity_recovery_owner(request)
    last_retryable_exc: Optional[Exception] = None
    last_capacity_failure_exc: Optional[Exception] = None
    last_capacity_failure_class: Optional[str] = None
    last_capacity_failure_target_identity: Optional[str] = None
    has_continuation_state = _codex_auto_agent_request_has_continuation_state(prepared_request_body)
    has_previous_response_id = bool(
        prepared_request_body.get("previous_response_id")
    )
    native_grok_continuation_transient_max_attempts = (
        _get_codex_auto_agent_native_grok_continuation_transient_max_attempts()
    )
    # Request-scoped total for eligible native Grok continuation transient
    # attempts. Must not reset when the outer candidate-selection loop re-enters.
    native_grok_continuation_transient_provider_attempts = 0
    provider_candidate_attempts = 0
    same_account_transient_attempts_by_slot: dict[Optional[str], int] = {}
    managed_xai_generation_retry_attempted_lanes: set[str] = set()
    request_retry_started_at = time.monotonic()
    request_retry_budget = OpenAIAlphaCapacityRetryBudget()
    token_invalidated_reload_attempts: set[str] = set()
    session_owner_reservation_retry_attempts = 0
    account_failover_replay_safe = (
        replay_safety.safe
        if replay_safety is not None
        else _session_affinity_mod().is_replay_safe_session_owner_redispatch_body(
            prepared_request_body
        )
    )

    def _provider_owned_continuation() -> bool:
        return has_continuation_state and not (
            _session_affinity_mod().validate_cursor_replay_matches_body(
                request,
                body=prepared_request_body,
            )
        )

    def _validated_unowned_replay(selection: Mapping[str, Any]) -> bool:
        """Allow portable replay only while durable ownership is unpromoted."""
        if (
            _provider_owned_continuation()
            or has_previous_response_id
            or bool(selection.get("has_account_bound_state"))
        ):
            return False
        validate_replay = getattr(
            _session_affinity_mod(),
            "validate_cursor_replay_matches_body",
            None,
        )
        if not callable(validate_replay):
            return False
        try:
            if not validate_replay(request, body=prepared_request_body):
                return False
        except Exception:
            return False

        compatible_owner_decisions = {
            "compatible_owner",
            "redispatch_required",
        }

        def _owner_decision(value: Any) -> str:
            return str(
                getattr(value, "value", value) or ""
            ).strip().casefold()

        selection_decision = _owner_decision(
            selection.get("session_owner_decision")
        )
        if selection_decision in compatible_owner_decisions:
            return False
        provenance = selection.get("session_owner_provenance")
        if isinstance(provenance, Mapping):
            provenance_decision = _owner_decision(
                provenance.get("session_owner_decision")
            )
            if provenance_decision in compatible_owner_decisions:
                return False

        lease_getter = getattr(
            _session_affinity_mod(),
            "get_request_session_owner_lease",
            None,
        )
        if callable(lease_getter):
            try:
                lease = lease_getter(request)
            except Exception:
                return False
            if lease is not None:
                if getattr(lease, "promoted", False) is True:
                    return False
                lease_decision = _owner_decision(getattr(lease, "decision", ""))
                if lease_decision in compatible_owner_decisions:
                    return False
        return True

    def _genuinely_fresh_dispatch(selection: Mapping[str, Any]) -> bool:
        return (
            not _provider_owned_continuation()
            and not has_previous_response_id
            and not bool(selection.get("has_account_bound_state"))
            and not bool(selection.get("in_flight_session"))
        )

    def _fresh_preflight_reselect_eligible(
        *,
        detected: bool,
        attempted_provider_call: bool,
        selection_provider_egress_reached: bool,
        wire_replay_prohibited: bool,
        selection: Mapping[str, Any],
    ) -> bool:
        selection_reason = str(
            selection.get("selection_reason") or ""
        ).strip().lower()
        return bool(
            is_codex_alias
            and detected
            and attempted_provider_call is False
            and not selection_provider_egress_reached
            and not wire_replay_prohibited
            and _genuinely_fresh_dispatch(selection)
            and bool(selection_reason)
            and selection_reason
            not in {
                "session_affinity",
                "session_owner_pin",
                "authenticated_continuation_token_pin",
            }
            and selection.get("request_mode") == "fresh"
            and _accepts_excluded_candidate_keys(select_candidate_fn)
            and account_failover_replay_safe
        )

    async def _read_native_openai_responses_owner_snapshot(
        *,
        candidate: Mapping[str, Any],
        selection: Mapping[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Capture the durable source before alias failover mutates the lease."""

        if not _is_native_openai_responses_candidate(
            request=request,
            candidate=candidate,
        ):
            return None
        sa = _session_affinity_mod()
        session_identity = selection.get("session_owner_identity")
        if not isinstance(session_identity, str) or not session_identity.strip():
            try:
                session_identity = sa.resolve_canonical_session_identity(
                    request,
                    prepared_request_body,
                )
            except Exception:
                return None
        if not isinstance(session_identity, str) or not session_identity.strip():
            return None
        get_owner_record = getattr(sa, "get_session_owner_record", None)
        record_state = getattr(sa, "_record_state", None)
        owner_attributes = getattr(sa, "_owner_attributes", None)
        if (
            not callable(get_owner_record)
            or not callable(record_state)
            or not callable(owner_attributes)
        ):
            return None
        try:
            owner_record, _cache_key, owner_error = await get_owner_record(
                session_identity=session_identity,
                request=request,
                wait_for_foreign_reservation=False,
            )
        except Exception:
            return None
        if (
            owner_error is not None
            or not isinstance(owner_record, Mapping)
            or record_state(owner_record) != "owned"
        ):
            return None
        source_owner_id = owner_record.get("owner")
        source_attributes = owner_attributes(owner_record)
        if (
            not isinstance(source_owner_id, str)
            or not source_owner_id.strip()
            or not isinstance(source_attributes, Mapping)
            or not source_attributes
        ):
            return None
        return {
            "session_identity": session_identity.strip(),
            "source_owner_id": source_owner_id,
            "source_attributes": dict(source_attributes),
        }

    def _carry_native_openai_responses_owner_snapshot(
        snapshot: Optional[Mapping[str, Any]],
    ) -> None:
        if not isinstance(snapshot, Mapping):
            return
        state = getattr(request, "state", None)
        context = getattr(
            state,
            "aawm_codex_oauth_request_local_failover_context",
            None,
        )
        if (
            not isinstance(context, dict)
            or context.get("portable_replay") is not True
            or isinstance(context.get("source_owner_snapshot"), Mapping)
        ):
            return
        context["source_owner_snapshot"] = copy.deepcopy(dict(snapshot))

    def _build_native_openai_responses_failover_transition(
        *,
        candidate: Mapping[str, Any],
        selection: Mapping[str, Any],
    ) -> Optional[dict[str, Any]]:
        if (
            not _is_native_openai_responses_candidate(
                request=request,
                candidate=candidate,
            )
            or int(selection.get("failover_ordinal") or 0) != 1
        ):
            return None
        state = getattr(request, "state", None)
        context = getattr(
            state,
            "aawm_codex_oauth_request_local_failover_context",
            None,
        )
        source_snapshot = (
            context.get("source_owner_snapshot")
            if isinstance(context, Mapping)
            and context.get("portable_replay") is True
            else None
        )
        if not isinstance(source_snapshot, Mapping):
            return None
        source_owner_id = source_snapshot.get("source_owner_id")
        source_attributes = source_snapshot.get("source_attributes")
        session_identity = source_snapshot.get("session_identity")
        if (
            not isinstance(source_owner_id, str)
            or not source_owner_id.strip()
            or not isinstance(source_attributes, Mapping)
            or not isinstance(session_identity, str)
            or not session_identity.strip()
        ):
            return None
        destination_attributes = _build_native_openai_responses_owner_attributes(
            candidate=candidate,
            requested_model=selection.get("alias_model") or alias_model,
        )
        if not destination_attributes:
            return None
        return {
            "session_identity": session_identity,
            "source_owner_id": source_owner_id,
            "source_attributes": dict(source_attributes),
            "destination_attributes": destination_attributes,
            "authorization": "codex_oauth_portable_account_failover",
            "failover_ordinal": 1,
        }

    def _xai_no_io_selection_skip_reason(
        *,
        candidate: Mapping[str, Any],
        exc: BaseException,
        attempted_provider_call: bool,
        selection: Mapping[str, Any],
    ) -> Optional[str]:
        """Classify exact xAI failures that never reached egress."""
        if (
            str(candidate.get("provider") or "").strip().lower() != "xai"
            or attempted_provider_call
        ):
            return None
        if _is_grok_native_version_preflight_failure(
            exc,
            candidate=candidate,
        ):
            return "grok_native_version_preflight"
        if _error_signals._is_codex_auto_agent_candidate_deterministically_ineligible(
            exc
        ):
            return "candidate_ineligible"
        if _exception_chain_contains_type(exc, XaiOAuthIdentityMismatchError):
            return "credential_readiness"
        if getattr(exc, "failure_phase", None) == "credential_readiness":
            return "credential_readiness"
        return None

    def _refund_selection_budget_if_no_provider_egress(
        *,
        attempt_record: dict[str, Any],
        budget_was_counted: bool,
        selection_provider_egress_reached: bool,
    ) -> None:
        """Refund one counted selection only when it never reached egress."""
        nonlocal provider_candidate_attempts
        if attempt_record.get("provider_attempt_budget_refunded") is True:
            return
        if (
            budget_was_counted
            and attempt_record.get("attempted_provider_call") is not True
            and not selection_provider_egress_reached
        ):
            provider_candidate_attempts = max(
                0,
                provider_candidate_attempts - 1,
            )
            attempt_record["provider_attempt_budget_refunded"] = True
        else:
            attempt_record["provider_attempt_budget_refunded"] = False

    def _preserve_sent_cohere_cancellation(failure_exc: BaseException) -> None:
        """Keep an already-sent Cohere call counted when it is cancelled."""

        status_code = _error_signals._extract_adapter_exception_status_code(
            failure_exc
        )
        provider_returned = getattr(
            failure_exc, "_aawm_provider_returned", False
        ) is True or (
            status_code == 499
            and (
                getattr(failure_exc, "response", None) is not None
                or isinstance(failure_exc, CohereError)
            )
        )
        if provider_returned:
            attempt_record["attempted_provider_call"] = True
            attempt_record["provider_returned"] = True
            attempt_record["provider_attempt_budget_refunded"] = False
        elif (
            attempt_record.get("attempted_provider_call") is True
            or selection_provider_egress_reached
        ):
            attempt_record["provider_attempt_budget_refunded"] = False
        attempt_record["status"] = "cancelled"
        attempt_record["error_class"] = COHERE_CANCELLATION_FAILURE_CLASS
        attempt_record["failure_class"] = COHERE_CANCELLATION_FAILURE_CLASS
        attempt_record["cooldown_scope"] = "none"
        attempt_record["cooldown_seconds"] = 0.0
        if status_code == 499:
            attempt_record["error_status_code"] = 499

    def _raise_cohere_cancellation(failure_exc: BaseException) -> None:
        _preserve_sent_cohere_cancellation(failure_exc)
        try:
            if attempt_record not in attempts:
                attempts.append(attempt_record)
            _record_auto_agent_alias_attempt_failure(
                alias_family=alias_family,
                alias_model=alias_model,
                request=request,
                prepared_request_body=prepared_request_body,
                selection=selection,
                attempts=attempts,
                attempt_record=attempt_record,
                error_class=COHERE_CANCELLATION_FAILURE_CLASS,
                add_alias_metadata_fn=add_alias_metadata_fn,
            )
        except Exception:
            # Telemetry must not replace the cancellation outcome.
            pass
        if isinstance(failure_exc, asyncio.CancelledError):
            raise failure_exc
        status_code = _error_signals._extract_adapter_exception_status_code(
            failure_exc
        )
        if status_code != 499:
            raise failure_exc
        cancelled = HTTPException(
            status_code=499,
            detail={
                "error": {
                    "message": "Cohere request cancelled",
                    "type": "cancellation",
                    "code": "cohere_cancellation",
                }
            },
        )
        setattr(cancelled, "_aawm_cohere_cancellation", True)
        setattr(cancelled, "llm_provider", "cohere")
        setattr(
            cancelled,
            "attempted_provider_call",
            attempt_record.get("attempted_provider_call"),
        )
        if attempt_record.get("provider_returned") is True:
            setattr(cancelled, "_aawm_provider_returned", True)
        raise cancelled

    def _persist_no_io_skipped_selection() -> None:
        """Keep refunded no-I/O selections on the terminal attempt list."""
        if attempt_record.get("attempted_provider_call") is True:
            return
        if attempt_record not in attempts:
            attempts.append(attempt_record)
        _record_auto_agent_alias_attempt_failure(
            alias_family=alias_family,
            alias_model=alias_model,
            request=request,
            prepared_request_body=prepared_request_body,
            selection=selection,
            attempts=attempts,
            attempt_record=attempt_record,
            error_class=str(attempt_record.get("skip_reason") or "skipped"),
            add_alias_metadata_fn=add_alias_metadata_fn,
        )

    def _claim_alpha_probe_injection_slot() -> Optional[int]:
        """Claim one bounded request-local synthetic probe slot."""
        if alpha_probe_control is None:
            return None
        state = getattr(request, "state", None)
        if state is None:
            return None
        current = getattr(state, _ALPHA_PROBE_INJECTION_COUNT_STATE_KEY, 0)
        if isinstance(current, bool) or not isinstance(current, int) or current < 0:
            current = 0
        if current >= alpha_probe_control.plan.max_injections:
            return None
        injection_ordinal = current + 1
        setattr(state, _ALPHA_PROBE_INJECTION_COUNT_STATE_KEY, injection_ordinal)
        return injection_ordinal

    def _record_alpha_probe_not_injected(
        *,
        attempt_record: dict[str, Any],
        candidate: dict[str, Any],
        selection: dict[str, Any],
        reason: str,
        fresh_reservation: bool,
        managed_codex_oauth_candidate: bool,
    ) -> None:
        """Record an intentional no-injection decision in existing telemetry."""
        diagnostics = attempt_record.get("selection_diagnostics")
        if not isinstance(diagnostics, dict):
            diagnostics = {}
        diagnostics["alpha_probe"] = {
            "requested": True,
            "plan": alpha_probe_control.plan.name
            if alpha_probe_control is not None
            else None,
            "injected": False,
            "reason": reason,
            "fresh_reservation": fresh_reservation,
            "managed_codex_oauth_candidate": managed_codex_oauth_candidate,
            "last_resort": candidate.get("last_resort"),
        }
        attempt_record["selection_diagnostics"] = diagnostics
        verbose_proxy_logger.debug(
            "%s auto-agent alias %s alpha probe plan=%s candidate=%s/%s "
            "not injected (reason=%s, selection_reason=%s, request_mode=%s)",
            log_label,
            alias_model,
            alpha_probe_control.plan.name
            if alpha_probe_control is not None
            else "none",
            candidate.get("provider"),
            candidate.get("model"),
            reason,
            selection.get("selection_reason"),
            selection.get("request_mode"),
        )

    def _prepare_alpha_probe_candidate_unavailable(
        *,
        injection_ordinal: int,
        attempt_record: dict[str, Any],
        candidate: dict[str, Any],
        selection: dict[str, Any],
    ) -> None:
        """Prepare one synthetic no-I/O candidate observation."""
        attempt_record.update(
            {
                "status": "skipped_alpha_probe",
                "failure_phase": "alpha_probe_pre_egress",
                "error_class": "candidate_unavailable",
                "terminal_disposition": "skipped",
                "skip_reason": "candidate_unavailable",
                "attempted_provider_call": False,
                "provider_returned": False,
            }
        )
        attempts.append(attempt_record)
        assert _build_alpha_probe_receipt is not None
        _build_alpha_probe_receipt(
            request,
            control=alpha_probe_control,
            candidate=candidate,
            selection=selection,
            phase="pre_egress",
            injection_ordinal=injection_ordinal,
            attempt_record_index=len(attempts) - 1,
        )

    def _finish_alpha_probe_candidate_unavailable(
        *,
        attempt_record: dict[str, Any],
        candidate: dict[str, Any],
        selection: dict[str, Any],
        budget_was_counted: bool,
        account_failover_planned: bool = False,
        reselect_allowed: bool = True,
    ) -> None:
        """Apply request-local traversal and record a synthetic observation."""
        if reselect_allowed and not account_failover_planned:
            _exclude_codex_auto_agent_request_local_candidate_without_cooldown(
                request,
                candidate=candidate,
                lane_key=selection.get("lane_key"),
            )
        _refund_selection_budget_if_no_provider_egress(
            attempt_record=attempt_record,
            budget_was_counted=budget_was_counted,
            selection_provider_egress_reached=False,
        )
        if account_failover_planned:
            _mark_auto_agent_alias_request_failover_pending(
                request,
                attempt_record,
            )
        _record_auto_agent_alias_attempt_failure(
            alias_family=alias_family,
            alias_model=alias_model,
            request=request,
            prepared_request_body=prepared_request_body,
            selection=selection,
            attempts=attempts,
            attempt_record=attempt_record,
            error_class="candidate_unavailable",
            add_alias_metadata_fn=add_alias_metadata_fn,
        )

    def _account_xai_no_io_selection(
        *,
        attempt_record: dict[str, Any],
        reason: str,
        budget_was_counted: bool,
        selection_provider_egress_reached: bool,
    ) -> None:
        """Refund one counted xAI selection and mark its bounded skip outcome."""
        if attempt_record.get("attempted_provider_call") is True:
            return
        already_skipped = (
            attempt_record.get("terminal_disposition") == "skipped"
            and attempt_record.get("skip_reason") == reason
        )
        _refund_selection_budget_if_no_provider_egress(
            attempt_record=attempt_record,
            budget_was_counted=budget_was_counted,
            selection_provider_egress_reached=selection_provider_egress_reached,
        )
        if already_skipped:
            return
        if reason == "credential_readiness":
            attempt_record["failure_phase"] = "credential_readiness"
        attempt_record["terminal_disposition"] = "skipped"
        attempt_record["skip_reason"] = reason

    cursor_replay_rejection_request_shape_summary: Optional[dict[str, Any]] = None
    cursor_replay_fresh_dispatch_reject: Optional[dict[str, Any]] = None

    def _cursor_session_continuation_replay_safe_fresh_dispatch_body(
        continuation_exc: Exception,
    ) -> Optional["Payload"]:
        nonlocal cursor_replay_fresh_dispatch_reject
        nonlocal cursor_replay_rejection_request_shape_summary
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
            codex_candidate_calls,
        )

        cursor_replay_fresh_dispatch_reject = None
        cursor_replay_rejection_request_shape_summary = None
        rejection_diagnostic: dict[str, Any] = {}
        fresh_fallback_body = (
            codex_candidate_calls._build_cursor_replay_safe_fresh_dispatch_body(
                prepared_request_body,
                continuation_exc=continuation_exc,
                rejection_diagnostic_out=rejection_diagnostic,
            )
        )
        raw_rejection = rejection_diagnostic.get(
            codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD
        )
        if isinstance(raw_rejection, Mapping):
            cursor_replay_fresh_dispatch_reject = dict(raw_rejection)
            if attempts and isinstance(attempts[-1], dict):
                attempts[-1][
                    codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD
                ] = copy.deepcopy(cursor_replay_fresh_dispatch_reject)
                _attach_schema_rejection_to_attempt_record(
                    attempt_record=attempts[-1],
                    candidate=candidate,
                    diagnostic=normalize_schema_rejection(
                        {
                            codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD: raw_rejection
                        },
                        provider=candidate.get("provider"),
                        route_family=candidate.get("route_family"),
                    ),
                )

        def _capture_request_shape_summary() -> None:
            nonlocal cursor_replay_rejection_request_shape_summary
            try:
                request_shape_metadata: dict[str, Any] = {}
                _merge_passthrough_request_shape_metadata(
                    request_shape_metadata,
                    request=request,
                    parsed_body=prepared_request_body,
                    provider_bound_body=prepared_request_body,
                )
                cursor_replay_rejection_request_shape_summary = (
                    _build_passthrough_request_shape_summary(request_shape_metadata)
                )
            except Exception:
                cursor_replay_rejection_request_shape_summary = None

        if fresh_fallback_body is None:
            _capture_request_shape_summary()
            return None
        if not _session_affinity_mod().is_replay_safe_session_owner_redispatch_body(
            fresh_fallback_body
        ):
            _capture_request_shape_summary()
            replay_safety_classifier = getattr(
                _session_affinity_mod(),
                "classify_session_owner_replay_safety_body",
                None,
            )
            replay_safety = None
            if callable(replay_safety_classifier):
                try:
                    replay_safety = replay_safety_classifier(fresh_fallback_body)
                except Exception:
                    replay_safety = None
            if cursor_replay_fresh_dispatch_reject is None:
                cursor_replay_fresh_dispatch_reject = (
                    codex_candidate_calls._cursor_replay_fresh_dispatch_reject_for_replay_safety(
                        replay_safety
                    )
                    or {
                        "stage": "rebuilt_body_replay_unsafe",
                        "reason": "replay_safety_rejected",
                    }
                )
                if attempts and isinstance(attempts[-1], dict):
                    attempts[-1][
                        codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD
                    ] = copy.deepcopy(cursor_replay_fresh_dispatch_reject)
                    _attach_schema_rejection_to_attempt_record(
                        attempt_record=attempts[-1],
                        candidate=candidate,
                        diagnostic=normalize_schema_rejection(
                            {
                                codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD: cursor_replay_fresh_dispatch_reject
                            },
                            provider=candidate.get("provider"),
                            route_family=candidate.get("route_family"),
                        ),
                    )
            return None
        final_fallback_body = _lpe._merge_litellm_metadata(
            fresh_fallback_body,
            extra_fields={"aawm_redispatch_ordinal": 1},
        )
        adopt_receipt = getattr(
            codex_candidate_calls,
            "_adopt_cursor_replay_request_receipt",
            None,
        )
        if callable(adopt_receipt):
            adopt_receipt(fresh_fallback_body, final_fallback_body)
        _session_affinity_mod().set_validated_cursor_replay(
            request,
            body=final_fallback_body,
            stage="cursor_replay_built",
            reason="strict_reconstruction_validated",
        )
        return final_fallback_body

    def _prefer_codex_oauth_account_failover(
        *,
        candidate: dict[str, Any],
        selection: dict[str, Any],
        error_class: Optional[str],
        attempt_record: Mapping[str, Any],
        provider_status_code: Optional[int],
    ) -> bool:
        if _is_managed_xai_oauth_candidate(candidate):
            return bool(
                not has_continuation_state
                and not has_previous_response_id
                and not selection.get("has_account_bound_state")
                and not selection.get("in_flight_session")
                and attempt_record.get("attempted_provider_call") is True
                and attempt_record.get("provider_returned") is True
                and (
                    provider_status_code in {401, 429}
                    or error_class == "usage_limit_reached"
                )
            )
        provider_capacity_returned = (
            error_class
            in {"capacity_exhausted", "server_overloaded", "rate_limited"}
            and attempt_record.get("attempted_provider_call") is True
            and attempt_record.get("provider_returned") is True
        )
        if provider_capacity_returned:
            # Provider capacity is a transient lane failure by default.  Only
            # suppress the bounded same-account retry when the read-only
            # account-attribution predicate proves that this account is
            # exhausted.  The mutating failover planner applies the same
            # predicate later; keeping this preference aligned prevents a
            # bare provider 429 from becoming terminal before that planner
            # can either rotate or allow the retry permit to be consumed.
            account_exhaustion_confirmed = _codex_oauth_provider_capacity_failover_is_confirmed(
                candidate=candidate,
                selection=selection,
                attempt_record=attempt_record,
                error_class=error_class,
                provider_status_code=provider_status_code,
            )
            if not account_exhaustion_confirmed:
                return False
        if (
            error_class in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
            and not provider_capacity_returned
        ):
            return False
        if error_class not in {
            "capacity_exhausted",
            "server_overloaded",
            "rate_limited",
            "token_invalidated",
            "usage_limit_reached",
            "candidate_unavailable",
            "provider_terminal_error",
        }:
            return False
        if not candidate.get("codex_oauth_account_hash"):
            return False
        if (
            selection.get("has_account_bound_state")
            or has_previous_response_id
        ) and not account_failover_replay_safe:
            return False
        return (
            not _provider_owned_continuation()
            or candidate.get("codex_oauth_credential_affinity")
            == "interchangeable"
        )

    def _is_authenticated_codex_continuation_pin(
        selection: Mapping[str, Any],
    ) -> bool:
        return bool(
            is_codex_alias
            and selection.get("selection_reason")
            == "authenticated_continuation_token_pin"
        )

    def _raise_authenticated_codex_continuation_unavailable(
        *,
        candidate: dict[str, Any],
        selection: Mapping[str, Any],
        attempt_record: dict[str, Any],
        attempts: list[dict[str, Any]],
        failure_body: Mapping[str, Any],
        error_tokens: set[str],
        cooldown_seconds: float,
        cooldown_scope: Optional[str],
        failure_phase: str,
    ) -> None:
        failure_metadata = failure_body.get("litellm_metadata") or {}
        _mark_auto_agent_alias_request_terminal_failure(
            request,
            attempt_record,
        )
        raise_authenticated_continuation_unavailable_fn(
            candidate=candidate,
            lane_key=selection.get("lane_key"),
            cooldown_seconds=cooldown_seconds,
            alias_model=alias_model,
            error_class=attempt_record.get("error_class"),
            cooldown_scope=cooldown_scope,
            error_status_code=attempt_record.get("error_status_code"),
            error_type=attempt_record.get("error_type"),
            error_code=attempt_record.get("error_code"),
            retry_after_seconds=attempt_record.get("retry_after_seconds"),
            failure_phase=failure_phase,
            attempted_provider_call=attempt_record.get(
                "attempted_provider_call"
            ),
            error_tokens=error_tokens,
            audit_events=(
                failure_metadata.get("aawm_alias_routing_audit_events")
                if isinstance(failure_metadata, dict)
                else None
            ),
            attempts=(
                failure_metadata.get(attempts_metadata_key)
                if isinstance(failure_metadata, dict)
                else attempts
            ),
            skipped_candidates=(
                failure_metadata.get(skipped_candidates_metadata_key)
                if isinstance(failure_metadata, dict)
                else None
            ),
            terminal_reset=selection.get("terminal_reset"),
        )

    def _raise_terminal_alias_failure(  # noqa: PLR0915
        exc: Exception,
        *,
        extra_fields: Optional[Mapping[str, Any]] = None,
        preserve_upstream_failure: bool = False,
        capacity_retry_expired: bool = False,
    ) -> Any:
        last_attempt = attempts[-1] if attempts else {}
        cursor_sanitized_proto_structure = (
            _extract_cursor_sanitized_proto_structure(
                exc,
                candidate=candidate,
            )
        )
        if (
            cursor_sanitized_proto_structure is not None
            and isinstance(last_attempt, dict)
        ):
            last_attempt[_CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD] = copy.deepcopy(
                cursor_sanitized_proto_structure
            )
        attempted_provider_call = _store_attempt_failure_state(last_attempt, exc)
        _attach_schema_rejection_to_attempt_record(
            attempt_record=last_attempt,
            exc=exc,
            candidate=candidate,
        )
        _attach_opencode_go_rejection_to_attempt_record(
            attempt_record=last_attempt,
            exc=exc,
            candidate=candidate,
            request=request,
        )

        # A fresh auto-agent dispatch may exhaust every provider candidate on
        # an upstream transient 429/5xx before any semantic output or effect
        # is committed.  That is a recoverable provider-lane condition: the
        # caller must redispatch the child so selection can run again.  Keep
        # replay/auth/semantic failures on the terminal path below, and leave
        # the OpenAI capacity-deadline path to its dedicated coordinator.
        transient_provider_exhaustion = False
        transient_provider_recovery_decision = None
        provider_returned_by_transient_http = (
            isinstance(last_attempt, dict)
            and last_attempt.get("attempted_provider_call") is True
            and last_attempt.get("provider_returned") is not True
            and str(last_attempt.get("error_class") or "")
            in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
            and _extract_adapter_exception_status_code(exc)
            in {429, 500, 502, 503, 504, 529}
        )
        if (
            not capacity_retry_expired
            and callable(raise_redispatch_required_fn)
            and isinstance(last_attempt, dict)
            and last_attempt.get("attempted_provider_call") is True
            and (
                last_attempt.get("provider_returned") is True
                or provider_returned_by_transient_http
            )
            and str(last_attempt.get("error_class") or "")
            in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
            and not _provider_owned_continuation()
            and not getattr(exc, "aawm_openai_wire_replay_blocked", False)
            and not getattr(exc, "aawm_call_ledger_exhausted", False)
        ):
            if provider_returned_by_transient_http:
                try:
                    setattr(exc, "_aawm_provider_returned", True)
                except Exception:
                    pass
                last_attempt["provider_returned"] = True
            elif getattr(exc, "_aawm_provider_returned", None) is not True:
                # The attempt record is the normalized adapter boundary.  A
                # typed non-OpenAI response may have been stamped there even
                # when the wrapper exception itself omitted the private flag.
                if last_attempt.get("provider_returned") is True:
                    try:
                        setattr(exc, "_aawm_provider_returned", True)
                    except Exception:
                        pass
            recovery_decision = _observe_capacity_recovery(
                exc,
                candidate=candidate,
                error_class=last_attempt.get("error_class"),
                alternate_route_available=False,
                same_route_retry_available=False,
            )
            transient_provider_recovery_decision = recovery_decision
            transient_provider_exhaustion = (
                recovery_decision.action is CapacityRecoveryAction.REDISPATCH
            )
        if transient_provider_exhaustion:
            if transient_provider_recovery_decision is not None:
                capacity_recovery_owner.acknowledge_handoff(
                    transient_provider_recovery_decision
                )
                capacity_recovery_owner.consume_decision(
                    transient_provider_recovery_decision,
                    consumer="alias-redispatch",
                    handoff_acknowledged=True,
                )
            try:
                raise_redispatch_required_fn(
                    candidate=candidate,
                    lane_key=selection.get("lane_key"),
                    cooldown_seconds=float(
                        last_attempt.get("cooldown_seconds") or 0.0
                    ),
                    error_tokens=set(last_attempt.get("error_tokens") or ()),
                    alias_model=alias_model,
                    error_class=last_attempt.get("error_class"),
                    cooldown_scope=last_attempt.get("cooldown_scope"),
                    error_status_code=last_attempt.get("error_status_code"),
                    error_type=last_attempt.get("error_type"),
                    error_code=last_attempt.get("error_code"),
                    retry_after_seconds=last_attempt.get("retry_after_seconds"),
                    failure_phase=last_attempt.get("failure_phase")
                    or "provider_attempt",
                    attempted_provider_call=True,
                    attempts=attempts,
                    skipped_candidates=getattr(
                        request.state,
                        "aawm_alias_terminal_skipped_candidates",
                        None,
                    ),
                )
            except HTTPException as redispatch_exc:
                _emit_validated_redispatch_terminal_event(
                    exc=redispatch_exc,
                    request=request,
                    alias_family=alias_family,
                    alias_model=alias_model,
                    request_body=prepared_request_body,
                    selection=selection,
                    attempts=attempts,
                    emit_pre_attempt_terminal_event=(
                        _emit_auto_agent_alias_pre_attempt_terminal_event
                    ),
                )
                raise
        terminal_exc: Optional[HTTPException] = None
        if getattr(exc, "aawm_cleanup_timeout", False):
            # Local cleanup is terminal for this logical request, not capacity.
            raise HTTPException(
                status_code=503,
                detail=getattr(exc, "detail", str(exc)),
                headers={"Retry-After": "1"},
            ) from exc
        if isinstance(exc, ProviderCallReplayBlocked) or getattr(
            exc,
            "aawm_openai_wire_replay_blocked",
            False,
        ):
            source_detail = copy.deepcopy(getattr(exc, "detail", None))
            if source_detail is None:
                source_detail = {
                    "error": {
                        "message": str(exc),
                        "type": "openai_wire_replay_blocked",
                        "code": "aawm_openai_wire_replay_blocked",
                        "retryable": False,
                    }
                }
            terminal_exc = HTTPException(
                status_code=(
                    _extract_adapter_exception_status_code(exc)
                    or status.HTTP_409_CONFLICT
                ),
                detail=source_detail,
                headers=_passthrough_helpers._get_passthrough_terminal_wire_headers(
                    exc
                ),
            )
            for field in (
                "attempted_provider_call",
                "aawm_openai_wire_replay_blocked",
                "wire_commitment",
                "ledger_snapshot",
                "failure_phase",
                "code",
                "message",
                "param",
                "type",
            ):
                if hasattr(exc, field):
                    setattr(terminal_exc, field, getattr(exc, field))
            setattr(terminal_exc, "attempted_provider_call", False)
            setattr(terminal_exc, "aawm_openai_wire_replay_blocked", True)
        elif preserve_upstream_failure:
            source_exc = exc
            wire_headers = _passthrough_helpers._get_passthrough_terminal_wire_headers(
                source_exc
            )
            if isinstance(source_exc, HTTPException):
                terminal_exc = source_exc
                terminal_exc.headers = wire_headers
            else:
                source_detail = getattr(source_exc, "detail", None)
                if source_detail is None:
                    source_detail = getattr(source_exc, "body", None)
                if source_detail is None:
                    source_detail = getattr(source_exc, "message", None) or str(
                        source_exc
                    )
                terminal_exc = HTTPException(
                    status_code=(
                        _passthrough_helpers._extract_exception_status_code(source_exc)
                        or status.HTTP_502_BAD_GATEWAY
                    ),
                    detail=copy.deepcopy(source_detail),
                    headers=wire_headers,
                )
                for field in (
                    "attempted_provider_call",
                    "aawm_call_ledger_exhausted",
                    "_aawm_provider_returned",
                    "_aawm_openai_capacity_expired",
                    "body",
                    "code",
                    "ledger_snapshot",
                    "message",
                    "openai_code",
                    "param",
                    "provider_specific_fields",
                    "type",
                    "upstream_headers",
                ):
                    if hasattr(source_exc, field):
                        setattr(terminal_exc, field, getattr(source_exc, field))
            if isinstance(terminal_exc.detail, bytes):
                payload = _passthrough_helpers._coerce_upstream_error_payload(
                    terminal_exc.detail
                )
                terminal_exc.detail = (
                    payload
                    if payload is not None
                    else terminal_exc.detail.decode("utf-8", errors="replace")
                )
            if getattr(source_exc, "aawm_call_ledger_exhausted", False):
                setattr(terminal_exc, "aawm_call_ledger_exhausted", True)
            else:
                setattr(terminal_exc, "_aawm_openai_capacity_expired", True)
        elif _is_cursor_session_continuation_failure(exc, candidate=candidate):
            detail = getattr(exc, "detail", None)
            if not isinstance(detail, dict):
                detail = {
                    "error": {
                        "message": str(getattr(exc, "message", None) or exc),
                        "type": "invalid_request_error",
                        "code": "aawm_codex_auto_agent_candidate_ineligible",
                    }
                }
            terminal_exc = HTTPException(
                status_code=409,
                detail=detail,
            )
            for field in (
                "candidate_status",
                "ineligibility_reason",
                "failure_phase",
                "attempted_provider_call",
            ):
                if hasattr(exc, field):
                    setattr(terminal_exc, field, getattr(exc, field))
        elif _error_signals._is_codex_auto_agent_candidate_deterministically_ineligible(
            exc
        ):
            terminal_exc = HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=getattr(exc, "detail", None),
            )
            for field in (
                "candidate_status",
                "ineligibility_reason",
                "failure_phase",
                "attempted_provider_call",
            ):
                if hasattr(exc, field):
                    setattr(terminal_exc, field, getattr(exc, field))
        elif _error_signals._is_codex_auto_agent_cursor_agent_provider_terminal_response(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        ):
            source_headers = getattr(exc, "headers", None)
            source_detail = copy.deepcopy(getattr(exc, "detail", None))
            terminal_exc = HTTPException(
                status_code=int(_extract_adapter_exception_status_code(exc)),
                detail=source_detail,
                headers=(
                    dict(source_headers)
                    if isinstance(source_headers, Mapping)
                    else None
                ),
            )
            terminal_exc.detail = source_detail
            for field in (
                "attempted_provider_call",
                "_aawm_provider_returned",
                "body",
                "code",
                "message",
                "openai_code",
                "param",
                "provider_specific_fields",
                "type",
            ):
                if hasattr(exc, field):
                    setattr(terminal_exc, field, getattr(exc, field))
        kimi_failure_metadata = _get_safe_kimi_code_probe_failure_metadata(
            exc,
            candidate=candidate if isinstance(candidate, dict) else None,
        )
        if terminal_exc is None:
            kimi_terminal = kimi_code_terminal_http_detail(
                exc,
                candidate if isinstance(candidate, dict) else None,
            )
            if kimi_terminal is not None:
                terminal_exc = HTTPException(
                    status_code=kimi_terminal[0],
                    detail=kimi_terminal[1],
                )
        if terminal_exc is None and _classify_kimi_invalid_request_failure(
            exc,
            candidate=candidate if isinstance(candidate, dict) else None,
            kimi_failure_metadata=kimi_failure_metadata,
        ):
            detail = getattr(exc, "detail", None)
            if isinstance(detail, dict):
                status_code = int(
                    (kimi_failure_metadata or {}).get("status_code")
                    or getattr(exc, "status_code", 400)
                    or 400
                )
                if status_code not in {400, 422}:
                    status_code = 400
                terminal_exc = HTTPException(
                    status_code=status_code,
                    detail=detail,
                )
        if (
            terminal_exc is None
            and getattr(exc, "_aawm_xai_identity_readiness", False) is True
        ):
            terminal_exc = HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=copy.deepcopy(getattr(exc, "detail", None)),
            )
            for field in (
                "attempted_provider_call",
                "_aawm_xai_identity_readiness",
                "failure_phase",
                "message",
                "param",
                "type",
            ):
                if hasattr(exc, field):
                    setattr(terminal_exc, field, getattr(exc, field))
        if terminal_exc is None:
            error_class = str(
                last_attempt.get("error_class")
                or _classify_codex_auto_agent_retryable_exhaustion(
                    exc,
                    candidate=candidate,
                    attempted_provider_call=attempted_provider_call,
                )
                or "provider_terminal_error"
            )
            if error_class in {
                "capacity_exhausted",
                "rate_limited",
                "usage_limit_reached",
            }:
                terminal_status_code = status.HTTP_429_TOO_MANY_REQUESTS
            elif error_class == "safety_policy_denied":
                terminal_status_code = status.HTTP_403_FORBIDDEN
            elif error_class == "upstream_timeout":
                terminal_status_code = status.HTTP_504_GATEWAY_TIMEOUT
            elif error_class == "candidate_unavailable":
                terminal_status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            else:
                terminal_status_code = status.HTTP_502_BAD_GATEWAY
            source_error = _get_codex_auto_agent_source_error_summary(
                exc,
                status_code=_extract_adapter_exception_status_code(exc),
            )
            terminal_headers = _codex_auto_agent_terminal_retry_after_headers(
                alias_family=alias_family,
                selected_candidate=candidate,
                last_attempt=last_attempt,
                exc=exc,
            )
            terminal_exc = HTTPException(
                status_code=terminal_status_code,
                detail={
                    "error": {
                        "message": source_error,
                        "type": error_class,
                        "code": "all_candidates_unavailable",
                    }
                },
                headers=terminal_headers,
            )
        if cursor_sanitized_proto_structure is not None:
            terminal_detail = getattr(terminal_exc, "detail", None)
            if isinstance(terminal_detail, dict):
                terminal_detail[
                    _CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD
                ] = copy.deepcopy(cursor_sanitized_proto_structure)
            setattr(
                terminal_exc,
                _CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD,
                copy.deepcopy(cursor_sanitized_proto_structure),
            )
        last_attempt = attempts[-1] if attempts else None
        if isinstance(last_attempt, dict):
            _mark_auto_agent_alias_request_terminal_failure(
                request,
                last_attempt,
            )
        if capacity_retry_expired:
            _emit_auto_agent_alias_pre_attempt_terminal_event(
                alias_family=alias_family,
                alias_model=alias_model,
                request=request,
                request_body=prepared_request_body,
                event_type="openai_capacity_retry_deadline_exhausted",
                candidate_status="terminal_openai_capacity_retry_expired",
                failure_phase="openai_capacity_retry_deadline",
                error_status_code=terminal_exc.status_code,
                failure_class=attempt_record.get("error_class"),
                candidate=candidate,
                selection=selection,
                attempts=attempts,
                extra_fields={
                    "attempted_provider_call": bool(
                        attempt_record.get("attempted_provider_call")
                    ),
                    "terminal_outcome": "retryable_upstream_capacity_exhausted",
                    "fallback_result": "capacity_retry_deadline_exhausted",
                    "agent_session_killed": False,
                    "retryable": True,
                    **dict(extra_fields or {}),
                },
            )
        else:
            _emit_auto_agent_alias_no_candidate_event(
                alias_family=alias_family,
                alias_model=alias_model,
                request=request,
                request_body=prepared_request_body,
                exc=terminal_exc,
                attempts=attempts,
                traversal_budget_exhausted=(
                    provider_candidate_attempts >= max_candidate_attempts
                ),
                extra_fields=extra_fields,
            )
        raise terminal_exc from None

    def _remember_capacity_failure(
        *,
        failure_exc: Exception,
        error_class: Optional[str],
        attempted_provider_call: bool,
    ) -> None:
        nonlocal last_capacity_failure_class
        nonlocal last_capacity_failure_exc
        nonlocal last_capacity_failure_target_identity
        if (
            capacity_retry_coordinator is None
            or not attempted_provider_call
            or (
                error_class
                not in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
            )
        ):
            return
        last_capacity_failure_exc = failure_exc
        last_capacity_failure_class = str(error_class)
        last_capacity_failure_target_identity = capacity_retry_coordinator.target_identity

    def _capacity_expiry_source(
        *,
        failure_exc: Exception,
        error_class: Optional[str],
    ) -> Optional[tuple[Exception, str]]:
        if capacity_retry_coordinator is None:
            return None
        target_identity = capacity_retry_coordinator.target_identity
        same_target_prior_failure = (
            last_capacity_failure_exc is not None
            and last_capacity_failure_target_identity == target_identity
        )
        if getattr(failure_exc, "_aawm_openai_capacity_expired", False):
            return (
                failure_exc,
                str(error_class or last_capacity_failure_class or "upstream_timeout"),
            )
        if capacity_retry_coordinator.terminal_reason == "deadline_exhausted":
            if same_target_prior_failure and last_capacity_failure_exc is not None:
                return (
                    last_capacity_failure_exc,
                    last_capacity_failure_class or "capacity_exhausted",
                )
            return failure_exc, str(error_class or "upstream_timeout")
        if (
            capacity_retry_coordinator.remaining_seconds <= 0
            and (
                error_class == "upstream_timeout"
                or _extract_adapter_exception_status_code(failure_exc) == 504
                or isinstance(failure_exc, httpx.TimeoutException)
            )
        ):
            if same_target_prior_failure and last_capacity_failure_exc is not None:
                return (
                    last_capacity_failure_exc,
                    last_capacity_failure_class or "capacity_exhausted",
                )
            return failure_exc, "upstream_timeout"
        return None

    def _new_capacity_deadline_timeout() -> Exception:
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail={
                "error": {
                    "message": (
                        "OpenAI capacity retry deadline expired before "
                        "another upstream failure was captured."
                    ),
                    "type": "upstream_timeout",
                    "code": "openai_capacity_retry_deadline_exhausted",
                }
            },
        )

    def _terminate_alias_capacity_retry_expiry(
        *,
        failure_exc: Exception,
        error_class: Optional[str],
        kimi_failure_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        assert capacity_retry_coordinator is not None
        expiry_attempted_provider_call = bool(
            attempt_record.get("attempted_provider_call")
        )
        terminal_error_class = str(error_class or "upstream_timeout")
        terminal_exc = failure_exc
        if not getattr(terminal_exc, "_aawm_openai_capacity_expired", False):
            terminal_exc = (
                _passthrough_helpers._mark_passthrough_capacity_exception_terminal(
                    terminal_exc
                )
            )
        terminal_status_code = _passthrough_helpers._extract_exception_status_code(
            terminal_exc
        )
        if terminal_status_code is None and terminal_error_class == "upstream_timeout":
            terminal_status_code = status.HTTP_504_GATEWAY_TIMEOUT
        if capacity_retry_coordinator.terminal_reason != "deadline_exhausted":
            capacity_retry_coordinator.record_terminal(
                "deadline_exhausted",
                error_class=terminal_error_class,
                status_code=terminal_status_code,
            )
        attempt_record.pop("cooldown_seconds", None)
        attempt_record["cooldown_scope"] = "none"
        _update_codex_auto_agent_retryable_attempt_record(
            attempt_record=attempt_record,
            exc=terminal_exc,
            error_class=terminal_error_class,
            cooldown_seconds=0.0,
            cooldown_scope="none",
            alias_model=alias_model,
            candidate=candidate,
            kimi_failure_metadata=kimi_failure_metadata,
        )
        attempt_record["failure_phase"] = "openai_capacity_retry_deadline"
        attempt_record["status"] = "terminal_openai_capacity_retry_expired"
        _record_auto_agent_alias_attempt_failure(
            alias_family=alias_family,
            alias_model=alias_model,
            request=request,
            prepared_request_body=prepared_request_body,
            selection=selection,
            attempts=attempts,
            attempt_record=attempt_record,
            error_class=terminal_error_class,
            add_alias_metadata_fn=add_alias_metadata_fn,
        )
        _raise_terminal_alias_failure(
            terminal_exc,
            preserve_upstream_failure=True,
            capacity_retry_expired=True,
            extra_fields={
                "attempted_provider_call": expiry_attempted_provider_call,
            },
        )

    while provider_candidate_attempts < max_candidate_attempts:
        can_retry_competing_reservation = (
            session_owner_reservation_retry_attempts
            < _session_affinity_mod().DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS
            and _session_affinity_mod().is_replay_safe_session_owner_redispatch_body(
                prepared_request_body
            )
        )
        _session_affinity_mod().set_competing_reservation_log_deferred(
            request,
            can_retry_competing_reservation,
        )
        try:
            selection_kwargs: dict[str, Any] = {
                "request": request,
                "request_body": prepared_request_body,
            }
            if replay_safety is not None:
                selection_kwargs["_replay_safety"] = replay_safety
            if _accepts_excluded_candidate_keys(select_candidate_fn):
                selection_kwargs["excluded_candidate_keys"] = frozenset(
                    deterministically_ineligible_candidate_keys
                )
            selection = await select_candidate_fn(**selection_kwargs)
        except HTTPException as exc:
            selection_detail = exc.detail if isinstance(exc.detail, dict) else {}
            selection_error = selection_detail.get("error")
            selection_error_code = (
                selection_error.get("code")
                if isinstance(selection_error, dict)
                else None
            )
            if (
                exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
                and selection_error_code
                == "aawm_codex_auto_agent_all_candidates_cooling_down"
                and is_codex_alias
            ):
                # A provider-attributed failure can cool every candidate before
                # the next selection pass. Keep that recoverable state inside
                # the request-wide coordinator instead of terminalizing at the
                # selector boundary. Local admission/quota/auth failures do not
                # carry attempted_provider_call=True and remain terminal.
                cooling_candidates = selection_detail.get("candidates")
                if isinstance(cooling_candidates, list):
                    terminal_skip_reasons = {
                        "auth_degraded",
                        "auth_unavailable",
                        "quota_exhausted",
                        "token_invalidated",
                        "candidate_ineligible",
                    }
                    provider_candidate = next(
                        (
                            candidate
                            for candidate in cooling_candidates
                            if isinstance(candidate, dict)
                            and str(candidate.get("provider") or "").strip().lower()
                            == "openai"
                            and float(candidate.get("cooldown_seconds") or 0.0) > 0
                            and candidate.get("attempted_provider_call") is True
                            and candidate.get("provider_returned") is True
                            and str(
                                candidate.get("skip_reason")
                                or candidate.get("reason")
                                or ""
                            )
                            .strip()
                            .lower()
                            not in terminal_skip_reasons
                        ),
                        None,
                    )
                else:
                    provider_candidate = None
                if provider_candidate is not None:
                    capacity_retry_coordinator = (
                        _get_openai_alpha_capacity_retry_coordinator(
                            provider_candidate
                        )
                    )
                    if capacity_retry_coordinator is not None:
                        wait_seconds = capacity_retry_coordinator.next_wait_seconds()
                        cooldown_values = [
                            float(candidate.get("cooldown_seconds") or 0.0)
                            for candidate in cooling_candidates
                            if isinstance(candidate, dict)
                            and float(candidate.get("cooldown_seconds") or 0.0) > 0
                        ]
                        if cooldown_values:
                            wait_seconds = min(wait_seconds, min(cooldown_values))
                        if capacity_retry_coordinator.within_deadline():
                            wakeup_reason = await await_with_client_disconnect(
                                lambda: capacity_retry_coordinator.sleep_with_wakeup(
                                    wait_seconds,
                                    error_class="upstream_capacity",
                                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                ),
                                request=request,
                            )
                            capacity_retry_coordinator.record_retry(
                                wakeup_reason,
                                error_class="upstream_capacity",
                                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            )
                            continue
                # Non-OpenAI provider lanes do not use the OpenAI deadline
                # coordinator.  If their provider-marked transient failures
                # have cooled every candidate, preserve the child session and
                # ask the caller to redispatch instead of emitting a killed
                # no-candidate terminal error at the selector boundary.
                if callable(raise_redispatch_required_fn):
                    redispatch_candidate = next(
                        (
                            candidate
                            for candidate in cooling_candidates or []
                            if isinstance(candidate, dict)
                            and str(candidate.get("provider") or "")
                            .strip()
                            .lower()
                            != "openai"
                            and candidate.get("attempted_provider_call") is True
                            and candidate.get("provider_returned") is True
                            and str(candidate.get("error_class") or "")
                            in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
                            and float(candidate.get("cooldown_seconds") or 0.0) > 0
                        ),
                        None,
                    )
                    # The selector's cooldown snapshot is intentionally
                    # compact and may not retain the typed provider failure
                    # that caused the cooldown.  The request-local attempt
                    # ledger is authoritative for this decision: use it only
                    # when it proves a provider call returned a known
                    # pre-commit transient capacity error.  Local admission,
                    # quota, and auth skips never satisfy these predicates.
                    if redispatch_candidate is None:
                        provider_attempt = next(
                            (
                                attempt
                                for attempt in reversed(attempts)
                                if isinstance(attempt, dict)
                                and str(attempt.get("provider") or "")
                                .strip()
                                .lower()
                                != "openai"
                                and attempt.get("attempted_provider_call") is True
                                and attempt.get("provider_returned") is True
                                and str(attempt.get("error_class") or "")
                                in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
                            ),
                            None,
                        )
                        if provider_attempt is not None:
                            cooled_snapshot = next(
                                (
                                    candidate
                                    for candidate in cooling_candidates or []
                                    if isinstance(candidate, dict)
                                    and str(candidate.get("provider") or "")
                                    .strip()
                                    .lower()
                                    == str(provider_attempt.get("provider") or "")
                                    .strip()
                                    .lower()
                                    and all(
                                        not str(provider_attempt.get(field) or "").strip()
                                        or not str(candidate.get(field) or "").strip()
                                        or str(provider_attempt.get(field)).strip()
                                        == str(candidate.get(field)).strip()
                                        for field in ("model", "route_family")
                                    )
                                    and float(candidate.get("cooldown_seconds") or 0.0)
                                    > 0
                                ),
                                None,
                            )
                            if cooled_snapshot is not None:
                                redispatch_candidate = {
                                    **provider_attempt,
                                    **cooled_snapshot,
                                }
                else:
                    redispatch_candidate = None
                if redispatch_candidate is not None:
                    selection_recovery_decision = _observe_capacity_recovery(
                        exc,
                        candidate=redispatch_candidate,
                        error_class=(
                            redispatch_candidate.get("error_class")
                            or "rate_limited"
                        ),
                        alternate_route_available=False,
                        same_route_retry_available=False,
                        redispatch_available=True,
                    )
                    if selection_recovery_decision.action is not CapacityRecoveryAction.REDISPATCH:
                        # The selector supplied a provider-looking snapshot,
                        # but the request owner vetoed the handoff (for
                        # example, an unknown wire outcome, continuation, or
                        # exhausted request ledger).  Fall through to the
                        # normal terminal path instead of bypassing the owner.
                        redispatch_candidate = None
                    else:
                        capacity_recovery_owner.acknowledge_handoff(
                            selection_recovery_decision
                        )
                        if not capacity_recovery_owner.consume_decision(
                            selection_recovery_decision,
                            consumer="selector-boundary-redispatch",
                            handoff_acknowledged=True,
                        ):
                            redispatch_candidate = None
                        else:
                            try:
                                raise_redispatch_required_fn(
                                    candidate=redispatch_candidate,
                                    lane_key=redispatch_candidate.get("lane_key"),
                                    cooldown_seconds=float(
                                        redispatch_candidate.get("cooldown_seconds") or 0.0
                                    ),
                                    error_tokens=set(
                                        redispatch_candidate.get("error_tokens") or ()
                                    ),
                                    alias_model=alias_model,
                                    error_class=redispatch_candidate.get("error_class"),
                                    cooldown_scope=redispatch_candidate.get(
                                        "cooldown_scope"
                                    ),
                                    error_status_code=redispatch_candidate.get(
                                        "error_status_code"
                                    ),
                                    error_type=redispatch_candidate.get("error_type"),
                                    error_code=redispatch_candidate.get("error_code"),
                                    retry_after_seconds=redispatch_candidate.get(
                                        "retry_after_seconds"
                                    ),
                                    failure_phase=redispatch_candidate.get(
                                        "failure_phase"
                                    )
                                    or "alias_selection_cooling_down",
                                    attempted_provider_call=True,
                                    attempts=attempts,
                                    skipped_candidates=cooling_candidates,
                                )
                            except HTTPException as redispatch_exc:
                                _emit_validated_redispatch_terminal_event(
                                    exc=redispatch_exc,
                                    request=request,
                                    alias_family=alias_family,
                                    alias_model=alias_model,
                                    request_body=prepared_request_body,
                                    attempts=attempts,
                                    emit_pre_attempt_terminal_event=(
                                        _emit_auto_agent_alias_pre_attempt_terminal_event
                                    ),
                                )
                                record_candidate_selection_failure(redispatch_exc)
                                raise
            if (
                exc.status_code == status.HTTP_409_CONFLICT
                and selection_error_code
                == "aawm_session_owner_redispatch_required"
                and selection_detail.get("failure_phase")
                == "session_owner_competing_reservation"
                and selection_detail.get("attempted_provider_call") is False
                and can_retry_competing_reservation
                and session_owner_reservation_retry_attempts
                < _session_affinity_mod().DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS
            ):
                session_owner_reservation_retry_attempts += 1
                await asyncio.sleep(1.0)
                continue
            if attempts:
                _mark_auto_agent_alias_request_terminal_failure(
                    request,
                    attempts[-1],
                )
            _session_affinity_mod().set_competing_reservation_log_deferred(
                request,
                False,
            )
            record_candidate_selection_failure(exc)
            selection_error_codes = _redispatch_error_codes(exc, selection_detail)
            if (
                exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
                and (
                    getattr(exc, "redispatch_required", None) is True
                    or selection_detail.get("redispatch_required") is True
                )
                and not (
                    selection_error_codes & _SUPPORTED_REDISPATCH_ERROR_CODES
                )
            ):
                raise
            if _emit_validated_redispatch_terminal_event(
                exc=exc,
                request=request,
                alias_family=alias_family,
                alias_model=alias_model,
                request_body=prepared_request_body,
                attempts=attempts,
                emit_pre_attempt_terminal_event=(
                    _emit_auto_agent_alias_pre_attempt_terminal_event
                ),
            ):
                raise
            if exc.status_code == 429:
                if selection_error_code in {
                    "aawm_codex_auto_agent_in_flight_provider_cooling_down",
                    "aawm_anthropic_auto_agent_in_flight_provider_cooling_down",
                }:
                    _emit_auto_agent_alias_pre_attempt_terminal_event(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        request_body=prepared_request_body,
                        event_type="in_flight_pinned_session_cooldown",
                        candidate_status="pinned_session_cooldown",
                        failure_phase="session_affinity_cooldown",
                        error_status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail=exc.detail,
                        attempts=attempts,
                        failure_class="in_flight_pinned_session_cooldown",
                        redispatch_required=True,
                    )
                elif not _is_auto_agent_alias_in_flight_cooldown_http_exception(
                    exc
                ):
                    terminal_exc = exc
                    last_attempt = attempts[-1] if attempts else None
                    if (
                        selection_error_code
                        == "aawm_codex_auto_agent_all_candidates_cooling_down"
                        and isinstance(last_retryable_exc, HTTPException)
                        and isinstance(last_attempt, Mapping)
                        and last_attempt.get("attempted_provider_call") is False
                        and _is_kimi_code_contract_preflight_failure(
                            last_retryable_exc,
                            candidate=last_attempt,
                        )
                    ):
                        terminal_exc = last_retryable_exc
                    _emit_auto_agent_alias_no_candidate_event(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        request_body=prepared_request_body,
                        exc=terminal_exc,
                        attempts=attempts,
                    )
                    if terminal_exc is not exc:
                        raise terminal_exc from None
            raise
        except Exception as exc:
            if attempts:
                _mark_auto_agent_alias_request_terminal_failure(
                    request,
                    attempts[-1],
                )
            _emit_validated_redispatch_terminal_event(
                exc=exc,
                request=request,
                alias_family=alias_family,
                alias_model=alias_model,
                request_body=prepared_request_body,
                attempts=attempts,
                emit_pre_attempt_terminal_event=(
                    _emit_auto_agent_alias_pre_attempt_terminal_event
                ),
            )
            record_candidate_selection_failure(exc)
            raise
        candidate = selection["candidate"]
        _session_affinity_mod().set_competing_reservation_log_deferred(
            request,
            False,
        )
        bind_openai_candidate_context(request, candidate)
        cooldown_key = str(selection["cooldown_key"])
        capacity_retry_coordinator = (
            _get_openai_alpha_capacity_retry_coordinator(candidate)
        )
        failover_ordinal = int(selection.get("failover_ordinal") or 0)
        attempt_record = _codex_auto_agent_candidate_public_shape(
            candidate,
            lane_key=selection.get("lane_key"),
            reason=selection.get("selection_reason"),
        )
        attempt_record.update(snapshot_selection(selection))
        attempt_record["attempted_provider_call"] = False
        if (
            capacity_retry_coordinator is not None
            and (
                capacity_retry_coordinator.terminal_reason == "deadline_exhausted"
                or capacity_retry_coordinator.remaining_seconds <= 0
            )
        ):
            deadline_failure = (
                last_capacity_failure_exc or _new_capacity_deadline_timeout()
            )
            expiry_source = _capacity_expiry_source(
                failure_exc=deadline_failure,
                error_class="upstream_timeout",
            )
            if expiry_source is None:
                expiry_source = (deadline_failure, "upstream_timeout")
            attempts.append(attempt_record)
            _terminate_alias_capacity_retry_expiry(
                failure_exc=expiry_source[0],
                error_class=expiry_source[1],
            )
        if cooldown_key in failed_provider_candidate_keys:
            if attempts:
                _mark_auto_agent_alias_request_terminal_failure(
                    request,
                    attempts[-1],
                )
            _raise_terminal_alias_failure(last_retryable_exc or HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "error": {
                        "message": "No further eligible Codex auto-agent candidates.",
                        "type": "provider_terminal_error",
                        "code": "all_candidates_unavailable",
                    }
                },
            ))
        selection_budget_counted = failover_ordinal == 0
        if selection_budget_counted:
            provider_candidate_attempts += 1
        selection_provider_egress_reached = False
        # D1-564: provider/account lane admission after selection and before
        # attempt-start / probe lock / provider I/O. Separate from cooldown and
        # session ownership. Fail-fast only: never queue/sleep/background-retry.
        admission = _admission_mod()
        if candidate.get("provider") == _CODEX_ZAI_CODING_PLAN_PROVIDER:
            selection["zai_fresh_dispatch"] = _fresh_preflight_reselect_eligible(
                detected=True,
                attempted_provider_call=False,
                selection_provider_egress_reached=False,
                wire_replay_prohibited=is_openai_wire_replay_prohibited(
                    get_request_openai_wire_commitment(request),
                    ledger=get_request_provider_call_ledger(request),
                ),
                selection=selection,
            )
        admission_decision = await admission.admit_selected_candidate(
            candidate=candidate,
            selection=selection,
            attempt_record=attempt_record,
        )
        if not admission_decision.allowed:
            admission_error_class = admission.admission_deny_error_class(
                admission_decision
            )
            durable_source_snapshot = (
                await _read_native_openai_responses_owner_snapshot(
                    candidate=candidate,
                    selection=selection,
                )
            )
            account_failover_planned = _plan_codex_oauth_account_failover(
                request,
                candidate=candidate,
                selection=selection,
                attempt_record=attempt_record,
                error_class=admission_error_class,
                has_continuation_state=_provider_owned_continuation(),
                has_previous_response_id=has_previous_response_id,
                has_account_bound_state=bool(
                    selection.get("has_account_bound_state")
                ),
                account_failover_replay_safe=account_failover_replay_safe,
                provider_status_code=attempt_record.get("error_status_code"),
            )
            remaining_candidate = _peek_remaining_admission_candidate(
                request,
                alias_model=alias_model,
                alias_family=alias_family,
                denied_candidate=candidate,
                denied_selection=selection,
            )
            same_denied_identity = _admission_denial_shares_account_hash(
                admission_decision,
                remaining_candidate=remaining_candidate,
            )
            native_vs_managed_xai = remaining_candidate is not None and (
                _native_and_managed_xai_lanes(candidate, remaining_candidate)
            )
            independent_lane_fallback = remaining_candidate is not None and (
                not same_denied_identity
                and (
                    native_vs_managed_xai
                    or account_failover_planned
                )
            )
            # The snapshot may lack lane keys for unselected providers.
            # Let the selector apply schedules, exclusions and cooldowns.
            reselect_coding_plan = (
                candidate.get("provider") == _CODEX_ZAI_CODING_PLAN_PROVIDER
                and selection.get("zai_fresh_dispatch") is True
                and admission_decision.reason == "capacity_unavailable"
                and cooldown_key not in deterministically_ineligible_candidate_keys
            )
            if reselect_coding_plan:
                deterministically_ineligible_candidate_keys.add(cooldown_key)
            if independent_lane_fallback or reselect_coding_plan:
                _carry_native_openai_responses_owner_snapshot(
                    durable_source_snapshot
                )
                _exclude_codex_auto_agent_request_local_candidate_without_cooldown(
                    request,
                    candidate=candidate,
                    lane_key=selection.get("lane_key"),
                )
                _refund_selection_budget_if_no_provider_egress(
                    attempt_record=attempt_record,
                    budget_was_counted=selection_budget_counted,
                    selection_provider_egress_reached=(
                        selection_provider_egress_reached
                    ),
                )
                _mark_auto_agent_alias_request_failover_pending(
                    request,
                    attempt_record,
                )
                _record_auto_agent_alias_attempt_failure(
                    alias_family=alias_family,
                    alias_model=alias_model,
                    request=request,
                    prepared_request_body=prepared_request_body,
                    selection=selection,
                    attempts=attempts,
                    attempt_record=attempt_record,
                    error_class=admission_error_class,
                    add_alias_metadata_fn=add_alias_metadata_fn,
                )
                verbose_proxy_logger.debug(
                    "%s auto-agent alias %s admission denied on lane %s (%s); "
                    "moving once to an independent eligible lane",
                    log_label,
                    alias_model,
                    admission_decision.lane_fingerprint,
                    admission_decision.reason,
                )
                continue
            _emit_auto_agent_alias_pre_attempt_terminal_event(
                alias_family=alias_family,
                alias_model=alias_model,
                request=request,
                request_body=prepared_request_body,
                event_type="provider_lane_admission_rejected",
                candidate_status="admission_denied",
                failure_phase="provider_lane_admission",
                error_status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                error_code=admission_decision.detail_code,
                candidate=attempt_record,
                selection=selection,
                attempts=attempts,
                failure_class=admission_error_class,
                error_type="rate_limit_error",
                extra_fields={
                    "admission_reason": admission_decision.reason,
                    "admission_detail_code": admission_decision.detail_code,
                    "admission_lane_fingerprint": admission_decision.lane_fingerprint,
                    "admission_limit_scope": admission_decision.limit_scope,
                    "admission_exhaustion_kind": admission_decision.exhaustion_kind,
                },
            )
            admission.raise_provider_lane_admission_rejected(
                admission_decision,
                candidate=candidate,
                alias_model=alias_model,
                alias_family=alias_family,
                lane_key=selection.get("lane_key"),
            )
        admission_lease = admission_decision.lease
        try:
            while True:
                # CFG-004: ProbeLease / publication-intent single-flight design.
                #
                # 1. Check active cooldown BEFORE acquiring the probe lock.
                #    The cooldown reader acquires the family lock internally;
                #    calling it outside the probe lock prevents lock inversion
                #    with execute_cooldown_publication_transaction (which
                #    acquires family lock -> sorted probe locks).
                # 2. Healthy same-key traffic does not hold the probe lock or
                #    create publication intent during provider I/O.
                # 3. Half-open / recovery probes acquire the probe lock, claim
                #    publication intent, and remain single-flight.
                # 4. Followers await an existing probe intent without holding
                #    admission and without a second provider call.
                # 5. On probe failure: resolve plan, attach to intent, RELEASE
                #    probe lock, then enter cooldown mutation with NO pre-held
                #    lock so followers cannot race the publish.
                probe_failure_exc: Optional[Exception] = None
                kimi_parallel_refusal: Optional[KimiParallelLimitError] = None
                probe_failure_plan: Optional[CooldownPublicationPlan] = None
                xai_no_io_selection_skip_reason: Optional[str] = None
                xai_no_io_selection_reselect_eligible = False
                grok_native_version_preflight_detected = False
                grok_native_version_preflight_reselect_eligible = False
                kimi_contract_preflight_detected = False
                kimi_contract_preflight_reselect_eligible = False
                nous_preflight_detected = False
                nous_preflight_reselect_eligible = False
                skip_after_probe_wait = False
                alpha_probe_terminal_exc: Optional[HTTPException] = None
                response: Optional[Response] = None
                intent = None

                # Pre-check active cooldown OUTSIDE the probe lock.  The
                # cooldown reader acquires the family lock; holding the probe
                # lock here would invert the canonical lock order (family ->
                # probe) used by execute_cooldown_publication_transaction.
                # Leftover/recovery classification lives inside that reader
                # under family.lock so concurrent DualCache yields cannot
                # inspect an empty leftover map.
                family_state = alias_routing_state.family(alias_family)
                half_open_or_recovery_probe = False
                try:
                    cooldown_state = await get_active_cooldown_state_fn(
                        selection["cooldown_key"]
                    )
                    active_seconds = float(cooldown_state[0])
                    half_open_or_recovery_probe = bool(
                        getattr(cooldown_state, "recovery", False)
                    )
                except Exception as pre_exc:  # noqa: PERF203
                    probe_failure_exc = pre_exc
                    active_seconds = 0.0
                if probe_failure_exc is None and active_seconds > 0:
                    skip_after_probe_wait = True
                    attempt_record["status"] = "skipped_single_flight_cooldown"
                    attempt_record["cooldown_seconds"] = active_seconds
                    _record_no_io_skipped_selection(
                        attempt_record,
                        reason=_NO_IO_SKIP_PRECHECK_COOLDOWN,
                    )

                # A bounded recovery marker bridges an expired selection read
                # into admission; the leader clears it when claiming the probe.
                healthy_same_key_traffic = (
                    probe_failure_exc is None
                    and not skip_after_probe_wait
                    and active_seconds <= 0
                    and not half_open_or_recovery_probe
                )

                existing_probe_intent = (
                    alias_routing_state.publication_intents.get(
                        alias_family, selection["cooldown_key"]
                    )
                )
                if (
                    existing_probe_intent is not None
                    and not existing_probe_intent.done.is_set()
                ):
                    if admission_lease is not None:
                        try:
                            await admission.release_provider_lane_admission(
                                admission_lease
                            )
                        except Exception:  # noqa: BLE001
                            pass
                        admission_lease = None
                    await existing_probe_intent.done.wait()
                    skip_after_probe_wait = True
                    _record_no_io_skipped_selection(
                        attempt_record,
                        reason=_NO_IO_SKIP_FOLLOWER,
                    )
                    _refund_selection_budget_if_no_provider_egress(
                        attempt_record=attempt_record,
                        budget_was_counted=selection_budget_counted,
                        selection_provider_egress_reached=(
                            selection_provider_egress_reached
                        ),
                    )
                    _persist_no_io_skipped_selection()
                    break

                if healthy_same_key_traffic:
                    _toctou_remaining = family_state.peek_cooldown_remaining(
                        selection["cooldown_key"]
                    )
                    if _toctou_remaining > 0:
                        skip_after_probe_wait = True
                        attempt_record["status"] = "skipped_single_flight_cooldown"
                        attempt_record["cooldown_seconds"] = _toctou_remaining
                        _record_no_io_skipped_selection(
                            attempt_record,
                            reason=_NO_IO_SKIP_TOCTOU_COOLDOWN,
                        )
                        _refund_selection_budget_if_no_provider_egress(
                            attempt_record=attempt_record,
                            budget_was_counted=selection_budget_counted,
                            selection_provider_egress_reached=(
                                selection_provider_egress_reached
                            ),
                        )
                        _persist_no_io_skipped_selection()
                        break
                    clear_reservation = (
                        alias_routing_state.publication_intents.get_clear_reservation(
                            alias_family, selection["cooldown_key"]
                        )
                    )
                    if clear_reservation is not None:
                        if admission_lease is not None:
                            try:
                                await admission.release_provider_lane_admission(
                                    admission_lease
                                )
                            except Exception:  # noqa: BLE001
                                pass
                            admission_lease = None
                        await clear_reservation.done.wait()
                        skip_after_probe_wait = True
                        _record_no_io_skipped_selection(
                            attempt_record,
                            reason=_NO_IO_SKIP_CLEAR_RESERVATION,
                        )
                        _refund_selection_budget_if_no_provider_egress(
                            attempt_record=attempt_record,
                            budget_was_counted=selection_budget_counted,
                            selection_provider_egress_reached=(
                                selection_provider_egress_reached
                            ),
                        )
                        _persist_no_io_skipped_selection()
                        break
                    probe_lock = None
                    intent = None
                else:
                    probe_lock = await alias_routing_state.candidate_probe_lock(
                        alias_family=alias_family,
                        cooldown_key=selection["cooldown_key"],
                    )
                    await probe_lock.acquire()

                    # Follower path: an active intent means a leader is probing or
                    # publishing for this key.  Await completion, then re-select.
                    # CFG-004 Defect 1 fix: atomic claim_publication_or_wait checks
                    # clear reservations AND active intents AND claims a leader intent
                    # in ONE registry-lock critical section.  This closes the race
                    # where a clear reservation could be created between the intent
                    # claim and a separate get_clear_reservation check.
                    _claim = alias_routing_state.publication_intents.claim_publication_or_wait(
                        alias_family=alias_family,
                        cooldown_keys=frozenset({selection["cooldown_key"]}),
                        identity_hash=_active_lane_identity_hash(candidate=candidate),
                    )
                    if _claim.outcome is ClaimOutcome.BLOCKED_BY_CLEAR:
                        # Clear reservation covers this key: wait, then reselect
                        # without provider I/O.
                        probe_lock.release()
                        if admission_lease is not None:
                            try:
                                await admission.release_provider_lane_admission(
                                    admission_lease
                                )
                            except Exception:  # noqa: BLE001
                                pass
                            admission_lease = None
                        assert _claim.clear_reservation is not None
                        await _claim.clear_reservation.done.wait()
                        skip_after_probe_wait = True
                        _record_no_io_skipped_selection(
                            attempt_record,
                            reason=_NO_IO_SKIP_CLEAR_RESERVATION,
                        )
                        _refund_selection_budget_if_no_provider_egress(
                            attempt_record=attempt_record,
                            budget_was_counted=selection_budget_counted,
                            selection_provider_egress_reached=(
                                selection_provider_egress_reached
                            ),
                        )
                        _persist_no_io_skipped_selection()
                        break
                    if _claim.outcome is ClaimOutcome.FOLLOWER:
                        probe_lock.release()
                        if admission_lease is not None:
                            try:
                                await admission.release_provider_lane_admission(
                                    admission_lease
                                )
                            except Exception:  # noqa: BLE001
                                pass
                            admission_lease = None
                        assert _claim.intent is not None
                        await _claim.intent.done.wait()
                        skip_after_probe_wait = True
                        _record_no_io_skipped_selection(
                            attempt_record,
                            reason=_NO_IO_SKIP_FOLLOWER,
                        )
                        _refund_selection_budget_if_no_provider_egress(
                            attempt_record=attempt_record,
                            budget_was_counted=selection_budget_counted,
                            selection_provider_egress_reached=(
                                selection_provider_egress_reached
                            ),
                        )
                        _persist_no_io_skipped_selection()
                        break
                    assert _claim.intent is not None
                    intent = _claim.intent
                    if _claim.outcome is ClaimOutcome.LEADER:
                        family_state.clear_cooldown_recovery(
                            selection["cooldown_key"]
                        )

                    # TOCTOU guard: the pre-check ran BEFORE probe lock acquisition.
                    # A concurrent leader may have completed publication (cooldown
                    # committed, intent removed) between our pre-check and probe lock
                    # acquisition.  The publication transaction holds this same probe
                    # lock while mutating cooldown memory, so a lock-free peek here
                    # (no family lock, no mutation) sees a consistent snapshot.
                    # This closes the final singleflight TOCTOU window without
                    # introducing a family-locking read under the probe lock.
                    if not skip_after_probe_wait and probe_failure_exc is None:
                        _toctou_remaining = family_state.peek_cooldown_remaining(
                            selection["cooldown_key"]
                        )
                        if _toctou_remaining > 0:
                            skip_after_probe_wait = True
                            attempt_record["status"] = "skipped_single_flight_cooldown"
                            attempt_record["cooldown_seconds"] = _toctou_remaining
                            _record_no_io_skipped_selection(
                                attempt_record,
                                reason=_NO_IO_SKIP_TOCTOU_COOLDOWN,
                            )

                    # If the pre-check found an active cooldown or raised, we still
                    # need to create + complete the intent so followers are notified.
                    if skip_after_probe_wait or probe_failure_exc is not None:
                        probe_lock.release()
                        if intent is not None:
                            intent.complete(error=probe_failure_exc)
                            alias_routing_state.publication_intents.remove(intent)
                        if probe_failure_exc is not None:
                            if _emit_validated_redispatch_terminal_event(
                                exc=probe_failure_exc,
                                request=request,
                                alias_family=alias_family,
                                alias_model=alias_model,
                                request_body=prepared_request_body,
                                selection=selection,
                                attempts=attempts,
                                emit_pre_attempt_terminal_event=(
                                    _emit_auto_agent_alias_pre_attempt_terminal_event
                                ),
                            ):
                                raise probe_failure_exc
                            raise probe_failure_exc
                        _refund_selection_budget_if_no_provider_egress(
                            attempt_record=attempt_record,
                            budget_was_counted=selection_budget_counted,
                            selection_provider_egress_reached=(
                                selection_provider_egress_reached
                            ),
                        )
                        _persist_no_io_skipped_selection()
                        break

                # BaseException-safe: intent is ALWAYS completed and removed,
                # probe lock is ALWAYS released, regardless of exception type
                # (Exception, CancelledError, KeyboardInterrupt, etc.).
                try:
                    session_owner_lease = None
                    attempted_provider_call = False
                    try:
                        sa = _session_affinity_mod()
                        session_owner_identity = selection.get(
                            "session_owner_identity"
                        )
                        canonical_session_identity = selection.get(
                            "canonical_session_identity"
                        )
                        resolved_session_identity = None
                        if (
                            session_owner_identity is None
                            or canonical_session_identity is None
                        ):
                            resolved_session_identity = (
                                sa.resolve_canonical_session_identity(
                                    request,
                                    prepared_request_body,
                                )
                            )
                        if canonical_session_identity is None:
                            canonical_session_identity = (
                                sa.get_request_codex_auto_review_parent_session_identity(
                                    request
                                )
                                or resolved_session_identity
                            )
                        if session_owner_identity is None:
                            session_owner_identity = (
                                resolved_session_identity
                                or canonical_session_identity
                            )
                        owner_attributes = sa.build_session_owner_attributes(
                            candidate=candidate,
                            ingress=alias_family,
                            requested_model=selection.get("alias_model") or alias_model,
                            alias_family=alias_family,
                            endpoint_contract=candidate.get("route_family"),
                            state_format=candidate.get("route_family"),
                        )
                        stock_fork_fingerprint = selection.get(
                            "_stock_fork_body_fingerprint"
                        )
                        if stock_fork_fingerprint is not None and (
                            stock_fork_fingerprint
                            != sa.session_owner_body_fingerprint(
                                _stock_fork_fingerprint_body(
                                    prepared_request_body,
                                    prefix_end=selection.get(
                                        "_stock_fork_prefix_end"
                                    ),
                                )
                            )
                            or session_owner_identity
                            != sa.resolve_canonical_session_identity(
                                request, prepared_request_body
                            )
                        ):
                            sa.raise_session_owner_redispatch_required(
                                request=request,
                                session_identity=session_owner_identity,
                                alias_model=alias_model,
                                candidate=candidate,
                                failure_phase="session_owner_stock_fork_context_changed",
                                attempted_provider_call=False,
                            )
                        # Tokenized pre-egress reservation (before upstream send).
                        guard = await sa.ensure_session_owner_guard_for_request(
                            request=request,
                            request_body=prepared_request_body,
                            session_identity=session_owner_identity,
                            requested_attributes=owner_attributes,
                            candidate=candidate,
                            alias_model=selection.get("alias_model") or alias_model,
                            failure_phase="session_owner_pre_egress_reserve",
                        )
                        session_owner_lease = sa.get_request_session_owner_lease(request)
                        # Expose reservation metadata on attempt selection.
                        selection["canonical_session_identity"] = canonical_session_identity
                        selection["session_owner_identity"] = session_owner_identity
                        selection["session_owner_decision"] = guard.decision.value
                        selection["session_owner_reservation_token"] = (
                            guard.reservation_token
                        )
                        selection["session_owner_held_reservation"] = guard.held_reservation
                        if guard.provenance:
                            selection["session_owner_provenance"] = guard.provenance

                        if alpha_probe_control is not None:
                            managed_codex_oauth_candidate = (
                                _is_codex_oauth_account_candidate is not None
                                and _is_codex_oauth_account_candidate(candidate)
                            )
                            # Synthetic alpha probes are valid only for a
                            # newly reserved, otherwise genuinely fresh
                            # dispatch. Owned, continuation, effective
                            # identity, auto-review, and validated-replay
                            # paths must retain their selected candidate.
                            alpha_probe_skip_reason: Optional[str] = None
                            if (
                                guard.decision
                                is not sa.SessionOwnerGuardDecision.UNOWNED_RESERVED
                            ):
                                alpha_probe_skip_reason = (
                                    "session_owner_guard_not_unowned_reserved"
                                )
                            elif not guard.held_reservation:
                                alpha_probe_skip_reason = (
                                    "session_owner_reservation_not_held"
                                )
                            elif not _genuinely_fresh_dispatch(selection):
                                alpha_probe_skip_reason = "dispatch_not_fresh"
                            elif sa.request_has_effective_session_identity(request):
                                alpha_probe_skip_reason = "effective_session_identity"
                            elif (
                                selection.get("alias_model") or alias_model
                            ) in {"codex-auto-review", "auto-review"}:
                                alpha_probe_skip_reason = "auto_review_alias"
                            elif (
                                sa.get_request_codex_auto_review_parent_session_identity(
                                    request
                                )
                            ):
                                alpha_probe_skip_reason = "auto_review_parent_session"
                            elif sa.validate_cursor_replay_matches_body(
                                request,
                                body=prepared_request_body,
                            ):
                                alpha_probe_skip_reason = "validated_cursor_replay"
                            alpha_probe_fresh_reservation = (
                                alpha_probe_skip_reason is None
                            )
                            if alpha_probe_fresh_reservation:
                                if alpha_probe_control.plan.name == "basic":
                                    inject_alpha_probe = (
                                        candidate.get("last_resort") is False
                                    )
                                    if not inject_alpha_probe:
                                        alpha_probe_skip_reason = (
                                            "basic_plan_requires_explicit_non_last_resort"
                                        )
                                else:
                                    inject_alpha_probe = (
                                        alpha_probe_control.plan.name == "work"
                                        and managed_codex_oauth_candidate
                                    )
                                    if not inject_alpha_probe:
                                        alpha_probe_skip_reason = (
                                            "work_plan_requires_managed_openai_oauth"
                                        )
                            else:
                                inject_alpha_probe = False
                            if not inject_alpha_probe:
                                assert alpha_probe_skip_reason is not None
                                _record_alpha_probe_not_injected(
                                    attempt_record=attempt_record,
                                    candidate=candidate,
                                    selection=selection,
                                    reason=alpha_probe_skip_reason,
                                    fresh_reservation=(
                                        alpha_probe_fresh_reservation
                                    ),
                                    managed_codex_oauth_candidate=(
                                        managed_codex_oauth_candidate
                                    ),
                                )
                            if inject_alpha_probe:
                                injection_ordinal = _claim_alpha_probe_injection_slot()
                                if injection_ordinal is not None:
                                    _prepare_alpha_probe_candidate_unavailable(
                                        injection_ordinal=injection_ordinal,
                                        attempt_record=attempt_record,
                                        candidate=candidate,
                                        selection=selection,
                                    )
                                    account_failover_planned = False
                                    if (
                                        alpha_probe_control.plan.name == "work"
                                        and managed_codex_oauth_candidate
                                    ):
                                        durable_source_snapshot = (
                                            await _read_native_openai_responses_owner_snapshot(
                                                candidate=candidate,
                                                selection=selection,
                                            )
                                        )
                                        account_failover_planned = (
                                            _plan_codex_oauth_account_failover(
                                                request,
                                                candidate=candidate,
                                                selection=selection,
                                                attempt_record=attempt_record,
                                                error_class="candidate_unavailable",
                                                has_continuation_state=(
                                                    _provider_owned_continuation()
                                                ),
                                                has_previous_response_id=(
                                                    has_previous_response_id
                                                ),
                                                has_account_bound_state=bool(
                                                    selection.get(
                                                        "has_account_bound_state"
                                                    )
                                                ),
                                                account_failover_replay_safe=(
                                                    account_failover_replay_safe
                                                ),
                                            )
                                        )
                                        if account_failover_planned:
                                            _carry_native_openai_responses_owner_snapshot(
                                                durable_source_snapshot
                                            )
                                    alpha_probe_reselect_allowed = (
                                        alpha_probe_control.plan.name != "work"
                                        or account_failover_planned
                                    )
                                    if not alpha_probe_reselect_allowed:
                                        attempt_record["status"] = (
                                            "terminal_alpha_probe_candidate_unavailable"
                                        )
                                        attempt_record["terminal_disposition"] = (
                                            "terminal"
                                        )
                                    _finish_alpha_probe_candidate_unavailable(
                                        attempt_record=attempt_record,
                                        candidate=candidate,
                                        selection=selection,
                                        budget_was_counted=(
                                            selection_budget_counted
                                        ),
                                        account_failover_planned=(
                                            account_failover_planned
                                        ),
                                        reselect_allowed=(
                                            alpha_probe_reselect_allowed
                                        ),
                                    )
                                    if not alpha_probe_reselect_allowed:
                                        rejection_reason = str(
                                            attempt_record.get(
                                                "account_failover_rejection_reason"
                                            )
                                            or "account_failover_not_planned"
                                        )
                                        alpha_probe_terminal_exc = HTTPException(
                                            status_code=(
                                                status.HTTP_503_SERVICE_UNAVAILABLE
                                            ),
                                            detail={
                                                "error": {
                                                    "message": (
                                                        "No eligible Codex OAuth "
                                                        "account is available for "
                                                        "this dispatch."
                                                    ),
                                                    "type": "candidate_unavailable",
                                                    "code": (
                                                        "aawm_codex_auto_agent_"
                                                        "candidate_unavailable"
                                                    ),
                                                },
                                                "failure_phase": (
                                                    "alpha_probe_pre_egress"
                                                ),
                                                "attempted_provider_call": False,
                                                "account_failover_rejection_reason": (
                                                    rejection_reason
                                                ),
                                            },
                                        )
                                        setattr(
                                            alpha_probe_terminal_exc,
                                            "attempted_provider_call",
                                            False,
                                        )
                                        setattr(
                                            alpha_probe_terminal_exc,
                                            "failure_phase",
                                            "alpha_probe_pre_egress",
                                        )
                                    if session_owner_lease is not None:
                                        try:
                                            await _session_affinity_mod().finalize_session_owner_lease_on_failure(
                                                session_owner_lease,
                                                request=request,
                                            )
                                        except Exception:  # noqa: BLE001
                                            pass
                                    raise _AlphaProbeCandidateSkip
                                _record_alpha_probe_not_injected(
                                    attempt_record=attempt_record,
                                    candidate=candidate,
                                    selection=selection,
                                    reason="injection_slot_exhausted",
                                    fresh_reservation=True,
                                    managed_codex_oauth_candidate=(
                                        managed_codex_oauth_candidate
                                    ),
                                )

                        if _is_native_openai_responses_candidate(
                            request=request,
                            candidate=candidate,
                        ):
                            canonical_owner_transition = (
                                _build_native_openai_responses_failover_transition(
                                    candidate=candidate,
                                    selection=selection,
                                )
                            )
                            # Stage legacy affinity before the provider call so
                            # buffered and streaming Responses paths can commit
                            # it from the same accepted wire disposition.
                            _stage_native_openai_responses_affinity_commitment(
                                request=request,
                                session_key=selection.get("session_key"),
                                candidate=candidate,
                                setter=set_session_affinity_fn,
                                canonical_owner_transition=(
                                    canonical_owner_transition
                                ),
                            )

                        _dev_fault_plan._raise_if_openai_fault_plan_slot_fails(
                            request,
                            candidate=candidate,
                        )
                        candidate_body = _record_auto_agent_alias_attempt_started(
                            alias_family=alias_family,
                            alias_model=alias_model,
                            request=request,
                            prepared_request_body=prepared_request_body,
                            selection=selection,
                            attempts=attempts,
                            attempt_record=attempt_record,
                            add_alias_metadata_fn=add_alias_metadata_fn,
                        )

                        async def _perform_candidate_request() -> Response:  # noqa: PLR0915
                            nonlocal attempted_provider_call
                            nonlocal selection_provider_egress_reached
                            nonlocal pending_capacity_route_transition
                            nonlocal pending_capacity_route_transition_from_key
                            candidate_is_openai = (
                                str(candidate.get("provider") or "").strip().lower()
                                == "openai"
                            )
                            managed_xai_candidate = _is_managed_xai_oauth_candidate(
                                candidate
                            )
                            managed_xai_send_counter = (
                                get_or_create_managed_xai_actual_send_counter(
                                    request
                                )
                                if managed_xai_candidate
                                else None
                            )
                            managed_xai_send_start_count = (
                                managed_xai_send_counter.actual_send_count
                                if managed_xai_send_counter is not None
                                else 0
                            )
                            request_ledger = (
                                get_request_provider_call_ledger(request)
                                if candidate_is_openai
                                else None
                            )
                            ledger_start_count = (
                                len(request_ledger.reservations)
                                if request_ledger is not None
                                else 0
                            )
                            if managed_xai_candidate:
                                attempt_record[
                                    "xai_oauth_account_traversal_ordinal"
                                ] = max(1, failover_ordinal + 1)
                            attempts.append(attempt_record)
                            attempt_record["attempted_provider_call"] = False
                            attempted_provider_call = False
                            openrouter_sink_token = None
                            alibaba_repair_sink_token = None
                            if (
                                str(candidate.get("provider") or "").strip().lower()
                                == CODEX_AUTO_AGENT_OPENROUTER_PROVIDER
                            ):
                                openrouter_sink_token = (
                                    _attempt_records.bind_openrouter_inner_send_sink(
                                        attempt_record
                                    )
                                )
                            if (
                                str(candidate.get("provider") or "").strip().lower()
                                == "alibaba_token_plan"
                            ):
                                alibaba_repair_sink_token = (
                                    _attempt_records.bind_alibaba_ciphertext_repair_sink(
                                        attempt_record
                                    )
                                )
                            perform_exc: Optional[BaseException] = None
                            kimi_parallel_gate = _kimi_parallel_gate_for_candidate(
                                candidate
                            )
                            try:
                                if (
                                    pending_capacity_route_transition is not None
                                    and cooldown_key
                                    != pending_capacity_route_transition_from_key
                                ):
                                    capacity_recovery_owner.consume_decision(
                                        pending_capacity_route_transition,
                                        consumer="alias-candidate-transition",
                                    )
                                    pending_capacity_route_transition = None
                                    pending_capacity_route_transition_from_key = None

                                response = await run_kimi_parallel_attempt(
                                    candidate,
                                    perform_candidate_request_fn,
                                    gate=kimi_parallel_gate,
                                    candidate_body=candidate_body,
                                )
                            except BaseException as caught_exc:
                                perform_exc = caught_exc
                                if (
                                    isinstance(caught_exc, Exception)
                                    and "hidden_logical_retry_count"
                                    not in attempt_record
                                ):
                                    attempt_record[
                                        "hidden_logical_retry_count"
                                    ] = getattr(
                                        request.state,
                                        "aawm_passthrough_hidden_logical_retry_count",
                                        getattr(
                                            request.state,
                                            "aawm_passthrough_hidden_retry_count",
                                            0,
                                        ),
                                    )
                                raise
                            finally:
                                if openrouter_sink_token is not None:
                                    _attempt_records.reset_openrouter_inner_send_sink(
                                        openrouter_sink_token,
                                        attempt_record,
                                    )
                                if alibaba_repair_sink_token is not None:
                                    _attempt_records.reset_alibaba_ciphertext_repair_sink(
                                        alibaba_repair_sink_token,
                                        attempt_record,
                                    )
                                if request_ledger is None and candidate_is_openai:
                                    request_ledger = (
                                        get_request_provider_call_ledger(request)
                                    )
                                ordinals: list[int] = []
                                if request_ledger is not None:
                                    new_reservations = request_ledger.reservations[
                                        ledger_start_count:
                                    ]
                                    ordinals = [
                                        reservation.ordinal
                                        for reservation in new_reservations
                                    ]
                                    attempt_record[
                                        "logical_provider_send_count"
                                    ] = len(ordinals)
                                    if ordinals:
                                        attempt_record["send_ledger_ordinals"] = ordinals
                                        attempt_record["send_ledger_ordinal"] = (
                                            ordinals[-1]
                                        )
                                    if (
                                        perform_exc is not None
                                        and getattr(
                                            perform_exc,
                                            "aawm_call_ledger_exhausted",
                                            False,
                                        )
                                        and not ordinals
                                    ):
                                        attempt_record[
                                            "send_ledger_reservation_rejected"
                                        ] = True
                                    attempt_record["send_ledger_snapshot"] = (
                                        request_ledger.snapshot()
                                    )
                                    attempt_record[
                                        "transport_connection_failures"
                                    ] = request_ledger.transport_connection_failures
                                managed_xai_send_count = 0
                                if managed_xai_candidate:
                                    managed_xai_send_counter = (
                                        get_managed_xai_actual_send_counter(
                                            request
                                        )
                                    )
                                    if managed_xai_send_counter is not None:
                                        managed_xai_send_count = max(
                                            0,
                                            managed_xai_send_counter.actual_send_count
                                            - managed_xai_send_start_count,
                                        )
                                        attempt_record[
                                            "xai_oauth_actual_send_counter"
                                        ] = managed_xai_send_counter.snapshot()
                                    attempt_record[
                                        "xai_oauth_actual_send_count"
                                    ] = managed_xai_send_count
                                    if managed_xai_send_count > 0:
                                        actual_send_snapshot = (
                                            managed_xai_send_counter.snapshot()
                                            if managed_xai_send_counter is not None
                                            else None
                                        )
                                        actual_send_ordinal = (
                                            actual_send_snapshot.get(
                                                "last_send_ordinal"
                                            )
                                            if actual_send_snapshot is not None
                                            else None
                                        )
                                        if isinstance(actual_send_ordinal, int):
                                            attempt_record[
                                                "xai_oauth_actual_send_ordinal"
                                            ] = actual_send_ordinal
                                            attempt_record[
                                                "xai_oauth_provider_attempt_ordinal"
                                            ] = actual_send_ordinal
                                    attempted_provider_call = (
                                        managed_xai_send_count > 0
                                    )
                                elif candidate_is_openai and request_ledger is not None:
                                    attempted_provider_call = bool(ordinals)
                                elif isinstance(
                                    perform_exc,
                                    GrokNativeVersionPreflightError,
                                ):
                                    attempted_provider_call = False
                                elif _is_kimi_code_contract_preflight_failure(
                                    perform_exc,
                                    candidate=candidate,
                                ):
                                    attempted_provider_call = False
                                elif perform_exc is None:
                                    attempted_provider_call = True
                                else:
                                    explicit_attempted_provider_call = getattr(
                                        perform_exc,
                                        "attempted_provider_call",
                                        None,
                                    )
                                    if isinstance(
                                        explicit_attempted_provider_call,
                                        bool,
                                    ):
                                        attempted_provider_call = (
                                            explicit_attempted_provider_call
                                        )
                                    elif not candidate_is_openai:
                                        attempted_provider_call = True
                                    else:
                                        attempted_provider_call = bool(
                                            getattr(
                                                perform_exc,
                                                "_aawm_provider_returned",
                                                False,
                                            )
                                        )
                                attempt_record["attempted_provider_call"] = (
                                    attempted_provider_call
                                )
                                selection_provider_egress_reached = (
                                    selection_provider_egress_reached
                                    or attempted_provider_call
                                )
                                if "hidden_logical_retry_count" not in attempt_record:
                                    attempt_record["hidden_logical_retry_count"] = (
                                        getattr(
                                            request.state,
                                            "aawm_passthrough_hidden_logical_retry_count",
                                            getattr(
                                                request.state,
                                                "aawm_passthrough_hidden_retry_count",
                                                0,
                                            ),
                                        )
                                    )
                            return response

                        async def _run_candidate_operation() -> Response:
                            run_with_lease_renewal = getattr(
                                sa,
                                "run_with_session_owner_lease_renewal",
                                None,
                            )
                            if callable(run_with_lease_renewal):
                                return await run_with_lease_renewal(
                                    session_owner_lease,
                                    _perform_candidate_request,
                                )
                            # Keep older extracted-host test seams usable while
                            # the runtime host rolls out the renewal helper.
                            return await _perform_candidate_request()

                        try:
                            if capacity_retry_coordinator is not None:
                                response = await await_with_client_disconnect(
                                    _run_candidate_operation,
                                    request=request,
                                )
                            else:
                                response = await _run_candidate_operation()
                        except ClientDisconnectedCancellation as cancel_exc:
                            if capacity_retry_coordinator is not None:
                                capacity_retry_coordinator.record_terminal(
                                    "client_disconnected",
                                    error_class="client_disconnected",
                                    status_code=None,
                                )
                            if (
                                str(candidate.get("provider") or "").strip().lower()
                                == "cohere"
                            ):
                                _preserve_sent_cohere_cancellation(cancel_exc)
                            raise
                        except asyncio.CancelledError as cancel_exc:
                            if capacity_retry_coordinator is not None:
                                capacity_retry_coordinator.record_terminal(
                                    "cancelled",
                                    error_class="cancelled",
                                    status_code=None,
                                )
                            if (
                                str(candidate.get("provider") or "").strip().lower()
                                == "cohere"
                            ):
                                _preserve_sent_cohere_cancellation(cancel_exc)
                            raise
                        is_auto_review = (
                            alias_model in {"codex-auto-review", "auto-review"}
                            or sa.get_request_codex_auto_review_parent_session_identity(
                                request
                            )
                            is not None
                        )
                        deferred_session_owner_stream = False
                        deferred_success_committed = False

                        async def _commit_candidate_success() -> None:
                            nonlocal deferred_success_committed
                            if deferred_success_committed:
                                return
                            deferred_success_committed = True
                            try:
                                if (
                                    codex_failure_evidence_alias is not None
                                    and alias_routing_state.codex_failure_evidence_gate.contains(
                                        canonical_alias=codex_failure_evidence_alias,
                                        cooldown_key=selection["cooldown_key"],
                                    )
                                ):
                                    alias_routing_state.codex_failure_evidence_gate.clear_entries(
                                        canonical_aliases=(
                                            codex_failure_evidence_alias,
                                        ),
                                        cooldown_keys=(selection["cooldown_key"],),
                                    )
                                if not _is_native_openai_responses_candidate(
                                    request=request,
                                    candidate=candidate,
                                ):
                                    affinity_result = await set_session_affinity_fn(
                                        selection.get("session_key"),
                                        candidate,
                                    )
                                    if isinstance(affinity_result, Mapping):
                                        for source, written in (
                                            ("memory", affinity_result.get("memory")),
                                            ("durable", affinity_result.get("durable")),
                                        ):
                                            sa.record_session_owner_continuity_receipt(
                                                request,
                                                phase="legacy_affinity",
                                                source=source,
                                                session_identity=selection.get(
                                                    "canonical_session_identity"
                                                ),
                                                cache_key=selection.get("session_key"),
                                                outcome=(
                                                    "written"
                                                    if written is True
                                                    else "not_written"
                                                ),
                                            )
                                assert response is not None
                                continuity_receipt = (
                                    sa.get_session_owner_continuity_receipt(request)
                                )
                                if continuity_receipt is not None:
                                    selection["session_owner_continuity_receipt"] = (
                                        continuity_receipt
                                    )
                                attempt_record["attempted_provider_call"] = (
                                    attempted_provider_call
                                )
                                _record_auto_agent_alias_attempt_success(
                                    alias_family=alias_family,
                                    alias_model=alias_model,
                                    request=request,
                                    prepared_request_body=prepared_request_body,
                                    selection=selection,
                                    attempts=attempts,
                                    attempt_record=attempt_record,
                                    add_alias_metadata_fn=add_alias_metadata_fn,
                                )
                                if capacity_retry_coordinator is not None:
                                    await capacity_retry_coordinator.signal_success()
                                    capacity_retry_coordinator.record_terminal(
                                        "success",
                                        error_class="success",
                                        status_code=getattr(
                                            response,
                                            "status_code",
                                            200,
                                        ),
                                    )
                            except BaseException as success_exc:
                                if intent is not None and not intent.done.is_set():
                                    intent.complete(error=success_exc)
                                    alias_routing_state.publication_intents.remove(
                                        intent
                                    )
                                raise
                            if intent is not None:
                                intent.complete()
                                alias_routing_state.publication_intents.remove(intent)
                            await finalize_deferred_success(response)

                        async def _complete_deferred_failure(cause):
                            if intent is None:
                                return
                            if not intent.done.is_set():
                                intent.complete(
                                    error=(
                                        cause
                                        if isinstance(cause, BaseException)
                                        else RuntimeError(
                                            "deferred candidate stream did not "
                                            "complete successfully"
                                        )
                                    )
                                )
                            alias_routing_state.publication_intents.remove(intent)

                        async def _finalize_deferred_success():
                            if is_auto_review:
                                return (
                                    await sa.finalize_codex_auto_review_lease_on_success(
                                        session_owner_lease
                                    )
                                )
                            return await sa.finalize_session_owner_lease_on_success(
                                session_owner_lease,
                                request=request,
                                attributes=owner_attributes,
                                candidate=candidate,
                            )

                        # The Responses adapter exposes its wire trace before the
                        # body is sent. Record only reasoning ciphertext observed
                        # after the corresponding ASGI send succeeds.
                        wire_trace = getattr(response, "wire_trace", None)
                        register_body_delivery = getattr(
                            wire_trace, "register_body_delivery_callback", None
                        )
                        if (
                            callable(register_body_delivery)
                            and selection.get("session_key")
                            and selection.get("session_owner_identity")
                            and sa.is_codex_grok_native_responses_candidate(candidate)
                        ):
                            register_body_delivery(
                                _make_issued_reasoning_proof_observer(
                                    session_affinity=sa,
                                    session_key=selection["session_key"],
                                    session_identity=selection["session_owner_identity"],
                                    candidate=candidate,
                                )
                            )

                        if getattr(
                            response,
                            "_aawm_session_owner_promotion_deferred",
                            False,
                        ):
                            deferred_session_owner_stream = (
                                sa.bind_deferred_session_owner_lease_to_streaming_response(
                                    response,
                                    request=request,
                                    lease=session_owner_lease,
                                    attributes=owner_attributes,
                                    candidate=candidate,
                                    failure_phase=(
                                        "session_owner_stream_promote"
                                    ),
                                    success_finalizer=_finalize_deferred_success,
                                    success_outcomes=(
                                        {
                                            sa.SessionOwnerMutationOutcome.RELEASED,
                                            sa.SessionOwnerMutationOutcome.NOT_HELD,
                                        }
                                        if is_auto_review
                                        else {
                                            sa.SessionOwnerMutationOutcome.PROMOTED,
                                            sa.SessionOwnerMutationOutcome.ALREADY_OWNED,
                                        }
                                    ),
                                    on_success=_commit_candidate_success,
                                    on_failure=_complete_deferred_failure,
                                )
                            )
                        if deferred_session_owner_stream:
                            finalize_result = None
                        elif is_auto_review:
                            finalize_result = (
                                await sa.finalize_codex_auto_review_lease_on_success(
                                    session_owner_lease
                                )
                            )
                            if (
                                finalize_result is not None
                                and finalize_result.outcome
                                not in {
                                    sa.SessionOwnerMutationOutcome.RELEASED,
                                    sa.SessionOwnerMutationOutcome.NOT_HELD,
                                }
                            ):
                                sa.raise_session_owner_redispatch_required(
                                    session_identity=session_owner_identity,
                                    mutation=finalize_result,
                                    alias_model=selection.get("alias_model")
                                    or alias_model,
                                    candidate=candidate,
                                    failure_phase="session_owner_auto_review_release",
                                    attempted_provider_call=attempted_provider_call,
                                    request=request,
                                )
                        elif not deferred_session_owner_stream:
                            # Authoritative success: promote reserved -> owned.
                            finalize_result = (
                                await sa.finalize_session_owner_lease_on_success(
                                    session_owner_lease,
                                    request=request,
                                    attributes=owner_attributes,
                                    candidate=candidate,
                                )
                            )
                            if finalize_result is not None and finalize_result.outcome in {
                                sa.SessionOwnerMutationOutcome.CONFLICT,
                                sa.SessionOwnerMutationOutcome.ERROR,
                                sa.SessionOwnerMutationOutcome.NOT_HELD,
                            }:
                                # Success bytes may already be in flight to the
                                # client; fail closed for subsequent requests by
                                # not treating ownership as established. Surface a
                                # structured error for non-streaming callers.
                                sa.raise_session_owner_redispatch_required(
                                    session_identity=session_owner_identity,
                                    mutation=finalize_result,
                                    alias_model=selection.get("alias_model")
                                    or alias_model,
                                    candidate=candidate,
                                    failure_phase="session_owner_promote_after_success",
                                    attempted_provider_call=attempted_provider_call,
                                    request=request,
                                )
                    except asyncio.CancelledError:
                        if session_owner_lease is not None:
                            try:
                                await _session_affinity_mod().finalize_session_owner_lease_on_failure(
                                    session_owner_lease,
                                    request=request,
                                )
                            except Exception:  # noqa: BLE001
                                pass
                        raise
                    except _AlphaProbeCandidateSkip:
                        skip_after_probe_wait = True
                        probe_failure_exc = None
                    except KimiParallelLimitError as refusal:
                        # A full local lease never contacted the provider.
                        # Leave probe_failure_exc unset so cooldown resolution
                        # cannot publish the default capacity duration.
                        kimi_parallel_refusal = refusal
                    except Exception as probe_exc:  # noqa: PERF203
                        probe_failure_exc = probe_exc
                        if session_owner_lease is not None:
                            try:
                                await _session_affinity_mod().finalize_session_owner_lease_on_failure(
                                    session_owner_lease,
                                    request=request,
                                )
                            except Exception:  # noqa: BLE001
                                pass
                    finally:
                        # Release probe lock FIRST (unconditional, before any
                        # resolver call that might raise). Healthy traffic never
                        # holds this lock during provider I/O.
                        if probe_lock is not None and probe_lock.locked():
                            probe_lock.release()

                    if kimi_parallel_refusal is not None:
                        raise kimi_parallel_refusal

                    wire_commitment = (
                        get_request_openai_wire_commitment(request)
                        if probe_failure_exc is not None
                        else None
                    )
                    wire_replay_prohibited = is_openai_wire_replay_prohibited(
                        wire_commitment,
                        ledger=get_request_provider_call_ledger(request),
                    )

                    renewal_error_type = getattr(
                        sa,
                        "SessionOwnerLeaseRenewalError",
                        (),
                    )
                    if (
                        probe_failure_exc is not None
                        and isinstance(probe_failure_exc, renewal_error_type)
                    ):
                        attempt_record["attempted_provider_call"] = (
                            attempted_provider_call
                        )
                        sa.raise_session_owner_redispatch_required(
                            session_identity=session_owner_identity,
                            alias_model=selection.get("alias_model") or alias_model,
                            candidate=candidate,
                            failure_phase="session_owner_reservation_renewal",
                            message=(
                                "Session ownership reservation was lost while "
                                "the provider operation was in flight; "
                                "redispatch a fresh response."
                            ),
                            attempted_provider_call=attempted_provider_call,
                            request=request,
                        )

                    if (
                        probe_failure_exc is not None
                        and _error_signals.is_openai_responses_unpersisted_item_not_found_error(
                            probe_failure_exc,
                            candidate=candidate,
                            endpoint=_request_endpoint_path(request),
                            provider_returned=(
                                attempted_provider_call
                                and (
                                    isinstance(probe_failure_exc, ProxyException)
                                    or bool(
                                        getattr(
                                            probe_failure_exc,
                                            "_aawm_provider_returned",
                                            False,
                                        )
                                    )
                                )
                            ),
                        )
                    ):
                        if not _provider_owned_continuation():
                            raise probe_failure_exc
                        attempt_record["status"] = (
                            "terminal_in_flight_unpersisted_item_not_found"
                        )
                        attempt_record["failure_phase"] = (
                            "openai_responses_unpersisted_item_not_found_continuation"
                        )
                        attempt_record["attempted_provider_call"] = True
                        _record_auto_agent_alias_attempt_failure(
                            alias_family=alias_family,
                            alias_model=alias_model,
                            request=request,
                            prepared_request_body=prepared_request_body,
                            selection=selection,
                            attempts=attempts,
                            attempt_record=attempt_record,
                            error_class="openai_responses_unpersisted_item_not_found",
                            add_alias_metadata_fn=add_alias_metadata_fn,
                            redispatch_required=True,
                        )
                        session_identity = selection.get("session_owner_identity")
                        if not isinstance(session_identity, str) or not session_identity:
                            session_identity = selection.get("canonical_session_identity")
                        if not isinstance(session_identity, str) or not session_identity:
                            session_identity = (
                                _session_affinity_mod().resolve_canonical_session_identity(
                                    request,
                                    prepared_request_body,
                                )
                            )
                        _session_affinity_mod().raise_session_owner_redispatch_required(
                            session_identity=session_identity,
                            alias_model=alias_model,
                            candidate=candidate,
                            failure_phase=(
                                "openai_responses_unpersisted_item_not_found_continuation"
                            ),
                            message=(
                                "OpenAI Responses continuation referenced an "
                                "unpersisted item (store=false). Do not continue "
                                "this session; redispatch a fresh response."
                            ),
                            attempted_provider_call=True,
                            request=request,
                        )

                    if getattr(probe_failure_exc, "aawm_cleanup_timeout", False):
                        _raise_terminal_alias_failure(probe_failure_exc)

                    if probe_failure_exc is not None and (
                        isinstance(probe_failure_exc, ProviderCallReplayBlocked)
                        or getattr(
                            probe_failure_exc,
                            "aawm_openai_wire_replay_blocked",
                            False,
                        )
                    ):
                        attempt_record["status"] = (
                            "terminal_openai_wire_replay_blocked"
                        )
                        attempt_record["failure_phase"] = (
                            "openai_wire_replay_blocked"
                        )
                        attempt_record["attempted_provider_call"] = False
                        attempt_record["wire_commitment"] = getattr(
                            probe_failure_exc,
                            "wire_commitment",
                            None,
                        )
                        _record_auto_agent_alias_attempt_failure(
                            alias_family=alias_family,
                            alias_model=alias_model,
                            request=request,
                            prepared_request_body=prepared_request_body,
                            selection=selection,
                            attempts=attempts,
                            attempt_record=attempt_record,
                            error_class="openai_wire_replay_blocked",
                            add_alias_metadata_fn=add_alias_metadata_fn,
                        )
                        _raise_terminal_alias_failure(
                            probe_failure_exc,
                            extra_fields={
                                "wire_commitment": getattr(
                                    probe_failure_exc,
                                    "wire_commitment",
                                    None,
                                ),
                                "request_call_ledger": getattr(
                                    probe_failure_exc,
                                    "ledger_snapshot",
                                    None,
                                ),
                            },
                        )

                    if (
                        probe_failure_exc is not None
                        and not wire_replay_prohibited
                        and str(
                            candidate.get("xai_oauth_lane_key") or ""
                        )
                        not in managed_xai_generation_retry_attempted_lanes
                    ):
                        refreshed_snapshot = (
                            await _try_managed_xai_oauth_generation_retry(
                                request=request,
                                candidate=candidate,
                                exc=probe_failure_exc,
                                attempted_provider_call=attempted_provider_call,
                            )
                        )
                        if refreshed_snapshot is not None:
                            managed_xai_generation_retry_attempted_lanes.add(
                                str(candidate.get("xai_oauth_lane_key") or "")
                            )
                            attempt_record["status"] = (
                                "xai_oauth_generation_changed_retry"
                            )
                            attempt_record["failure_phase"] = (
                                "xai_oauth_generation_refresh"
                            )
                            attempt_record["attempted_provider_call"] = (
                                attempted_provider_call
                            )
                            _update_codex_auto_agent_retryable_attempt_record(
                                attempt_record=attempt_record,
                                exc=probe_failure_exc,
                                error_class="token_invalidated",
                                cooldown_seconds=0.0,
                                cooldown_scope="none",
                                alias_model=alias_model,
                                candidate=candidate,
                            )
                            attempt_record["status"] = (
                                "xai_oauth_generation_changed_retry"
                            )
                            attempt_record["failure_phase"] = (
                                "xai_oauth_generation_refresh"
                            )
                            attempt_record["attempted_provider_call"] = (
                                attempted_provider_call
                            )
                            attempt_record["xai_oauth_generation_changed"] = True
                            attempt_record["xai_oauth_generation"] = (
                                getattr(refreshed_snapshot, "generation", None)
                            )
                            _record_auto_agent_alias_attempt_failure(
                                alias_family=alias_family,
                                alias_model=alias_model,
                                request=request,
                                prepared_request_body=prepared_request_body,
                                selection=selection,
                                attempts=attempts,
                                attempt_record=attempt_record,
                                error_class="token_invalidated",
                                add_alias_metadata_fn=add_alias_metadata_fn,
                            )
                            if intent is not None:
                                intent.complete(error=probe_failure_exc)
                                alias_routing_state.publication_intents.remove(intent)
                            attempt_record = _codex_auto_agent_candidate_public_shape(
                                candidate,
                                lane_key=selection.get("lane_key"),
                                reason="xai_oauth_generation_changed_retry",
                            )
                            attempt_record["attempted_provider_call"] = False
                            continue

                    # Resolve the plan AFTER lock release.  If the resolver
                    # raises, the outer BaseException handler cleans up the
                    # intent.  No lock is held here (canonical order: no family
                    # lock entry while retaining a pre-acquired probe lock).
                    fresh_codex_auth_error_class: Optional[str] = None
                    if probe_failure_exc is not None:
                        premarked_expiry = _capacity_expiry_source(
                            failure_exc=probe_failure_exc,
                            error_class=None,
                        )
                        if premarked_expiry is not None:
                            _terminate_alias_capacity_retry_expiry(
                                failure_exc=premarked_expiry[0],
                                error_class=premarked_expiry[1],
                            )
                        if (
                            not attempted_provider_call
                            and _is_managed_xai_oauth_candidate(candidate)
                            and _exception_chain_contains_type(
                                probe_failure_exc,
                                XaiOAuthIdentityMismatchError,
                            )
                        ):
                            probe_failure_exc = (
                                _proxy_exception_for_unclassified_probe_failure(
                                    probe_failure_exc
                                )
                            )
                        fresh_codex_auth_error_class = _classify_codex_fresh_auth_failure(
                            probe_failure_exc,
                            candidate=candidate,
                            selection=selection,
                            is_codex_alias=codex_failure_evidence_alias is not None,
                            has_continuation_state=_provider_owned_continuation(),
                            has_previous_response_id=has_previous_response_id,
                            attempted_provider_call=attempted_provider_call,
                        )
                        nous_preflight_detected = (
                            _is_nous_credential_preflight_failure(
                                probe_failure_exc,
                                candidate=candidate,
                            )
                        )
                        grok_native_version_preflight_detected = (
                            _is_grok_native_version_preflight_failure(
                                probe_failure_exc,
                                candidate=candidate,
                            )
                        )
                        kimi_contract_preflight_detected = (
                            not attempted_provider_call
                            and _is_kimi_code_contract_preflight_failure(
                                probe_failure_exc,
                                candidate=candidate,
                            )
                        )
                        nous_preflight_reselect_eligible = (
                            _fresh_preflight_reselect_eligible(
                                detected=nous_preflight_detected,
                                attempted_provider_call=attempted_provider_call,
                                selection_provider_egress_reached=(
                                    selection_provider_egress_reached
                                ),
                                wire_replay_prohibited=wire_replay_prohibited,
                                selection=selection,
                            )
                        )
                        grok_native_version_preflight_reselect_eligible = (
                            _fresh_preflight_reselect_eligible(
                                detected=grok_native_version_preflight_detected,
                                attempted_provider_call=attempted_provider_call,
                                selection_provider_egress_reached=(
                                    selection_provider_egress_reached
                                ),
                                wire_replay_prohibited=wire_replay_prohibited,
                                selection=selection,
                            )
                        )
                        kimi_contract_preflight_reselect_eligible = (
                            _fresh_preflight_reselect_eligible(
                                detected=kimi_contract_preflight_detected,
                                attempted_provider_call=attempted_provider_call,
                                selection_provider_egress_reached=(
                                    selection_provider_egress_reached
                                ),
                                wire_replay_prohibited=wire_replay_prohibited,
                                selection=selection,
                            )
                        )
                        probe_failure_plan = _resolve_failure_plan(
                            resolve_cooldown_publication_fn=resolve_cooldown_publication_fn,
                            record_codex_failure_evidence_fn=_record_codex_failure_evidence,
                            request=request,
                            candidate=candidate,
                            selection=selection,
                            attempt_record=attempt_record,
                            exc=probe_failure_exc,
                            codex_failure_evidence_alias=codex_failure_evidence_alias,
                            kimi_failure_metadata_fn=_get_safe_kimi_code_probe_failure_metadata,
                            classify_kimi_fn=_classify_kimi_code_auto_agent_probe_failure,
                            classify_retryable_fn=_classify_codex_auto_agent_retryable_exhaustion,
                            grok_quota_fn=_is_codex_auto_agent_grok_account_quota_exhaustion,
                            cooldown_seconds_fn=_get_codex_auto_agent_cooldown_seconds,
                            fresh_codex_auth_error_class=fresh_codex_auth_error_class,
                        )
                        if (
                            nous_preflight_detected
                            or grok_native_version_preflight_detected
                            or kimi_contract_preflight_detected
                        ):
                            attempt_record["provider_cooldown"] = False
                            attempt_record["provider_attempt_charge"] = False
                        xai_no_io_selection_skip_reason = (
                            _xai_no_io_selection_skip_reason(
                                candidate=candidate,
                                exc=probe_failure_exc,
                                attempted_provider_call=attempted_provider_call,
                                selection=selection,
                            )
                        )
                        if xai_no_io_selection_skip_reason is not None:
                            if grok_native_version_preflight_detected:
                                xai_no_io_selection_reselect_eligible = (
                                    grok_native_version_preflight_reselect_eligible
                                )
                            else:
                                xai_no_io_selection_reselect_eligible = (
                                    _genuinely_fresh_dispatch(selection)
                                    or _validated_unowned_replay(selection)
                                )
                            probe_failure_plan = CooldownPublicationPlan(
                                applied_scope="none",
                                grok_account_quota_exhausted=(
                                    probe_failure_plan.grok_account_quota_exhausted
                                ),
                                kimi_failure_metadata=(
                                    probe_failure_plan.kimi_failure_metadata
                                ),
                            )
                        if intent is not None:
                            intent.plan = probe_failure_plan

                    if skip_after_probe_wait:
                        if intent is not None:
                            intent.complete()
                            alias_routing_state.publication_intents.remove(intent)
                        if alpha_probe_terminal_exc is not None:
                            _raise_terminal_alias_failure(
                                alpha_probe_terminal_exc,
                                extra_fields={
                                    "account_failover_rejection_reason": (
                                        alpha_probe_terminal_exc.detail.get(
                                            "account_failover_rejection_reason"
                                        )
                                        if isinstance(
                                            alpha_probe_terminal_exc.detail,
                                            dict,
                                        )
                                        else None
                                    ),
                                },
                            )
                        break
                    if probe_failure_exc is None:
                        if not deferred_session_owner_stream:
                            await _commit_candidate_success()
                        if (
                            candidate.get("provider") == _CODEX_ZAI_CODING_PLAN_PROVIDER
                            and admission_lease is not None
                            and admission.defer_coding_plan_stream_release(
                                response, admission_lease
                            )
                        ):
                            admission_lease = None
                        if deferred_session_owner_stream and intent is not None:
                            # Only single-flight coordination ends here. The
                            # wire finalizer still owns the admission lease.
                            intent.complete()
                            alias_routing_state.publication_intents.remove(intent)
                        return response

                    if (
                        candidate.get("provider") == _CODEX_ZAI_CODING_PLAN_PROVIDER
                        and attempted_provider_call
                        and getattr(probe_failure_exc, "_aawm_provider_returned", False) is True
                    ):
                        _record_coding_plan_throttle(probe_failure_exc, attempt_record, candidate)
                    early_pre_commit_error_class = (
                        _classify_kimi_code_auto_agent_probe_failure(
                            _get_safe_kimi_code_probe_failure_metadata(
                                probe_failure_exc,
                                candidate=candidate,
                            )
                        )
                    )
                    if early_pre_commit_error_class is None:
                        early_pre_commit_error_class = (
                            _classify_codex_cohere_candidate_failure(
                                probe_failure_exc,
                                candidate=candidate,
                                is_codex_alias=codex_failure_evidence_alias is not None,
                                attempted_provider_call=attempted_provider_call,
                            )
                        )
                    if early_pre_commit_error_class is None:
                        early_pre_commit_error_class = (
                            _classify_codex_zai_coding_plan_candidate_failure(
                                probe_failure_exc,
                                candidate=candidate,
                                attempted_provider_call=attempted_provider_call,
                            )
                        )
                    if early_pre_commit_error_class is None:
                        early_pre_commit_error_class = (
                            _classify_codex_opencode_go_candidate_failure(
                                probe_failure_exc,
                                candidate=candidate,
                                attempted_provider_call=attempted_provider_call,
                            )
                        )
                    if early_pre_commit_error_class is None:
                        early_pre_commit_error_class = (
                            _classify_codex_auto_agent_retryable_exhaustion(
                                probe_failure_exc,
                                candidate=candidate,
                                attempted_provider_call=attempted_provider_call,
                            )
                        )
                    if early_pre_commit_error_class is None:
                        early_pre_commit_error_class = fresh_codex_auth_error_class
                    if (
                        early_pre_commit_error_class == "token_invalidated"
                        and attempted_provider_call
                        and (
                            getattr(probe_failure_exc, "_aawm_provider_returned", False) is True
                            or getattr(probe_failure_exc, "provider_returned", False) is True
                        )
                    ):
                        await _codex_oauth_mod.record_codex_oauth_token_rejection(
                            request, str(candidate.get("codex_oauth_account_label") or "")
                        )
                    # A provider-confirmed pre-commit capacity rejection may
                    # cross the provisional dispatch latch, but that decision
                    # must happen before retry planning.  A late-only check
                    # still selects ``wire_commitment_blocked`` and
                    # terminalizes the request before this relaxation can take
                    # effect.
                    if wire_replay_prohibited:
                        recovery_decision = _observe_capacity_recovery(
                            probe_failure_exc,
                            candidate=candidate,
                            error_class=early_pre_commit_error_class,
                            alternate_route_available=(
                                not _provider_owned_continuation()
                                and not has_previous_response_id
                            ),
                        )
                        if recovery_decision.action in {
                            CapacityRecoveryAction.RETRY_SAME_ROUTE,
                            CapacityRecoveryAction.ROUTE_TRANSITION,
                            CapacityRecoveryAction.REDISPATCH,
                        }:
                            wire_replay_prohibited = False
                        provider_returned = getattr(
                            probe_failure_exc,
                            "_aawm_provider_returned",
                            None,
                        )
                        if not isinstance(provider_returned, bool):
                            provider_returned = getattr(
                                probe_failure_exc,
                                "provider_returned",
                                None,
                            )
                        error_payload = getattr(
                            probe_failure_exc,
                            "error_payload",
                            None,
                        )
                        event_type = (
                            error_payload.get("type")
                            if isinstance(error_payload, Mapping)
                            else None
                        )
                        request_ledger = get_request_provider_call_ledger(request)
                        capacity_retry_authorized = None
                        if request_ledger is not None:
                            capacity_retry_authorized = bool(
                                request_ledger.snapshot().get(
                                    "capacity_retry_authorized"
                                )
                                is True
                            )
                        if (
                            capacity_retry_coordinator is not None
                            and is_openai_capacity_recovery_safe(
                                wire_commitment,
                                provider_returned=provider_returned,
                                capacity_retry_authorized=capacity_retry_authorized,
                                status_code=_extract_adapter_exception_status_code(
                                    probe_failure_exc
                                ),
                                error_class=early_pre_commit_error_class,
                                error_payload=(
                                    error_payload
                                    if isinstance(error_payload, Mapping)
                                    else None
                                ),
                                event_type=event_type,
                            )
                        ):
                            wire_replay_prohibited = False
                    early_account_slot = _codex_oauth_candidate_slot(candidate)
                    early_pre_commit_retry_plan = (
                        {"action": "wire_commitment_blocked", "wait_seconds": 0.0}
                        if wire_replay_prohibited
                        else _error_signals.plan_responses_pre_commit_retry(
                            error_class=early_pre_commit_error_class,
                            same_account_transient_attempts=(
                                same_account_transient_attempts_by_slot.get(
                                    early_account_slot,
                                    0,
                                )
                                + 1
                            ),
                            elapsed_seconds=(
                                capacity_retry_coordinator.elapsed_seconds
                                if capacity_retry_coordinator is not None
                                else time.monotonic() - request_retry_started_at
                            ),
                            budget=(
                                capacity_retry_coordinator.budget
                                if capacity_retry_coordinator is not None
                                else request_retry_budget
                            ),
                            openai_alpha_capacity_retry_enabled=(
                                _error_signals._is_openai_alpha_capacity_retry_enabled(
                                    request=request,
                                    candidate=candidate,
                                    is_codex_alias=is_codex_alias,
                                )
                                and capacity_retry_coordinator is not None
                            ),
                        )
                    )
                    _remember_capacity_failure(
                        failure_exc=probe_failure_exc,
                        error_class=early_pre_commit_error_class,
                        attempted_provider_call=attempted_provider_call,
                    )
                    if early_pre_commit_retry_plan["action"] == "deadline_exhausted":
                        expiry_source = _capacity_expiry_source(
                            failure_exc=probe_failure_exc,
                            error_class=early_pre_commit_error_class,
                        )
                        if expiry_source is None:
                            expiry_source = (
                                probe_failure_exc,
                                str(
                                    early_pre_commit_error_class
                                    or "upstream_timeout"
                                ),
                            )
                        _terminate_alias_capacity_retry_expiry(
                            failure_exc=expiry_source[0],
                            error_class=expiry_source[1],
                        )
                    prefer_account_failover = (
                        _prefer_codex_oauth_account_failover(
                            candidate=candidate,
                            selection=selection,
                            error_class=early_pre_commit_error_class,
                            attempt_record=attempt_record,
                            provider_status_code=(
                                _extract_adapter_exception_status_code(
                                    probe_failure_exc
                                )
                            ),
                        )
                    )
                    skip_cooldown_for_account_failover = (
                        prefer_account_failover
                        and not wire_replay_prohibited
                        and early_pre_commit_error_class
                        == "provider_terminal_error"
                        and _extract_adapter_exception_status_code(
                            probe_failure_exc
                        )
                        == status.HTTP_401_UNAUTHORIZED
                    )
                    if skip_cooldown_for_account_failover:
                        probe_failure_plan = CooldownPublicationPlan(
                            applied_scope="none",
                            grok_account_quota_exhausted=(
                                probe_failure_plan.grok_account_quota_exhausted
                                if probe_failure_plan is not None
                                else False
                            ),
                            kimi_failure_metadata=(
                                probe_failure_plan.kimi_failure_metadata
                                if probe_failure_plan is not None
                                else None
                            ),
                        )
                        if intent is not None:
                            intent.plan = probe_failure_plan
                    skip_cooldown_for_same_account_retry = (
                        not wire_replay_prohibited
                        and not prefer_account_failover
                        and early_pre_commit_retry_plan["action"]
                        in {"retry_same_account", "pre_stream_unavailable"}
                    )
                    publication_transaction_result: Optional[object] = None
                    publication_requested_ttl_seconds: Optional[float] = None
                    if (
                        probe_failure_plan is not None
                        and probe_failure_plan.applied_scope == "managed_account"
                    ):
                        publication_requested_ttl_seconds = (
                            _get_codex_auto_agent_cooldown_seconds(
                                probe_failure_exc,
                                candidate=candidate,
                            )
                        )

                    # --- Cooldown mutation: NO pre-held probe lock ------------
                    if (
                        probe_failure_plan is not None
                        and (
                            probe_failure_plan.memory_keys
                            or probe_failure_plan.durable_keys
                        )
                        and not skip_cooldown_for_same_account_retry
                        and not skip_cooldown_for_account_failover
                    ):
                        try:
                            publication_transaction_result = (
                                await _lpe.execute_cooldown_publication_transaction(
                                    alias_family=alias_family,
                                    candidate=candidate,
                                    plan=probe_failure_plan,
                                    publish_cooldown_memory_fn=publish_cooldown_memory_fn,
                                    persist_cooldown_fn=persist_cooldown_fn,
                                )
                            )
                        except BaseException as publication_exc:
                            _attempt_records._attach_kimi_managed_account_publication_telemetry(
                                attempt_record=attempt_record,
                                candidate=candidate,
                                error_class=early_pre_commit_error_class,
                                kimi_failure_metadata=probe_failure_plan.kimi_failure_metadata,
                                plan=probe_failure_plan,
                                requested_ttl_seconds=publication_requested_ttl_seconds,
                                publication_error=publication_exc,
                            )
                            raise
                        _attempt_records._attach_kimi_managed_account_publication_telemetry(
                            attempt_record=attempt_record,
                            candidate=candidate,
                            error_class=early_pre_commit_error_class,
                            kimi_failure_metadata=probe_failure_plan.kimi_failure_metadata,
                            plan=probe_failure_plan,
                            requested_ttl_seconds=publication_requested_ttl_seconds,
                            transaction_result=publication_transaction_result,
                        )
                    # Mutation complete (or no plan): signal intent.
                    if intent is not None:
                        intent.complete(error=probe_failure_exc)
                        alias_routing_state.publication_intents.remove(intent)
                except BaseException as cleanup_exc:
                    # BaseException-safe: covers CancelledError, KeyboardInterrupt,
                    # SystemExit, and any exception from cooldown mutation.
                    if intent is not None and not intent.done.is_set():
                        intent.complete(error=cleanup_exc)
                        alias_routing_state.publication_intents.remove(intent)
                    raise

                reload_label = str(
                    candidate.get("codex_oauth_account_label") or ""
                )
                reload_account_hash = str(
                    candidate.get("codex_oauth_account_hash") or ""
                ) or None
                reload_lane_key = str(
                    candidate.get("codex_oauth_lane_key") or ""
                ) or None
                token_invalidated_reload = None
                if (
                    early_pre_commit_error_class == "token_invalidated"
                    and not wire_replay_prohibited
                    and reload_label
                    and reload_account_hash is not None
                    and reload_lane_key is not None
                    and reload_label not in token_invalidated_reload_attempts
                    and _session_affinity_mod().reset_released_request_session_owner_guard(
                        request
                    )
                ):
                    token_invalidated_reload = (
                        await _codex_oauth_mod.reload_codex_oauth_credential_after_token_invalidated(
                            request,
                            account_label=reload_label,
                            model=str(candidate.get("model") or "") or None,
                            expected_account_hash=reload_account_hash,
                            expected_lane_key=reload_lane_key,
                        )
                    )
                    if (
                        _codex_oauth_mod.get_codex_oauth_credential_reload_outcome(
                            request,
                            account_label=reload_label,
                        )
                        != "lock_contention"
                    ):
                        token_invalidated_reload_attempts.add(reload_label)
                    if token_invalidated_reload is not None:
                        if (
                            token_invalidated_reload.account_label != reload_label
                            or token_invalidated_reload.account_hash
                            != reload_account_hash
                            or token_invalidated_reload.lane_key != reload_lane_key
                            or _codex_oauth_mod._bind_codex_oauth_candidate_to_request(
                                request,
                                candidate,
                            )
                            is None
                        ):
                            token_invalidated_reload = None
                    if token_invalidated_reload is not None:
                        attempt_record["token_invalidated_reload"] = {
                            "account_label": reload_label,
                            "credential_material_changed": True,
                            "same_account_retry": True,
                        }
                        _record_auto_agent_alias_attempt_failure(
                            alias_family=alias_family,
                            alias_model=alias_model,
                            request=request,
                            prepared_request_body=prepared_request_body,
                            selection=selection,
                            attempts=attempts,
                            attempt_record=attempt_record,
                            error_class="token_invalidated",
                            add_alias_metadata_fn=add_alias_metadata_fn,
                        )
                        verbose_proxy_logger.debug(
                            "%s auto-agent alias %s reloaded changed Codex "
                            "OAuth credential for account %s after "
                            "token_invalidated; retrying same account once",
                            log_label,
                            alias_model,
                            reload_label,
                        )
                        attempt_record = _codex_auto_agent_candidate_public_shape(
                            candidate,
                            lane_key=selection.get("lane_key"),
                            reason="token_invalidated_same_account_reload",
                        )
                        attempt_record["attempted_provider_call"] = False
                        continue

                # --- failure handling (post-release) ---------------------------
                failure_exc = probe_failure_exc
                assert failure_exc is not None
                if getattr(failure_exc, "aawm_cleanup_timeout", False):
                    _raise_terminal_alias_failure(failure_exc)
                if (
                    _classify_codex_cohere_candidate_failure(
                        failure_exc,
                        candidate=candidate,
                        is_codex_alias=codex_failure_evidence_alias is not None,
                        attempted_provider_call=attempted_provider_call,
                    )
                    == COHERE_CANCELLATION_FAILURE_CLASS
                ):
                    _raise_cohere_cancellation(failure_exc)
                if isinstance(failure_exc, ProviderCallReplayBlocked) or getattr(
                    failure_exc,
                    "aawm_openai_wire_replay_blocked",
                    False,
                ):
                    attempt_record["status"] = (
                        "terminal_openai_wire_replay_blocked"
                    )
                    attempt_record["failure_phase"] = (
                        "openai_wire_replay_blocked"
                    )
                    attempt_record["attempted_provider_call"] = False
                    attempt_record["wire_commitment"] = getattr(
                        failure_exc,
                        "wire_commitment",
                        None,
                    )
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class="openai_wire_replay_blocked",
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    _raise_terminal_alias_failure(
                        failure_exc,
                        extra_fields={
                            "wire_commitment": getattr(
                                failure_exc,
                                "wire_commitment",
                                None,
                            ),
                            "request_call_ledger": getattr(
                                failure_exc,
                                "ledger_snapshot",
                                None,
                            ),
                        },
                    )
                if isinstance(failure_exc, ProviderCallLedgerExhausted) or getattr(
                    failure_exc,
                    "aawm_call_ledger_exhausted",
                    False,
                ):
                    attempt_record["status"] = (
                        "terminal_request_call_ledger_exhausted"
                    )
                    attempted_provider_call = bool(
                        attempt_record.get("attempted_provider_call")
                    )
                    attempt_record["attempted_provider_call"] = (
                        attempted_provider_call
                    )
                    attempt_record["request_call_ledger"] = (
                        getattr(failure_exc, "ledger_snapshot", None)
                    )
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class="request_call_ledger_exhausted",
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    _raise_terminal_alias_failure(
                        failure_exc,
                        preserve_upstream_failure=True,
                        extra_fields={
                            "request_call_ledger": getattr(
                                failure_exc,
                                "ledger_snapshot",
                                None,
                            )
                        },
                    )
                cursor_sanitized_proto_structure = (
                    _extract_cursor_sanitized_proto_structure(
                        failure_exc,
                        candidate=candidate,
                    )
                )
                if cursor_sanitized_proto_structure is not None:
                    attempt_record[
                        _CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD
                    ] = cursor_sanitized_proto_structure
                if _is_cursor_session_continuation_failure(
                    failure_exc,
                    candidate=candidate,
                ):
                    continuation_evidence = getattr(
                        failure_exc, _CURSOR_CONTINUATION_EVIDENCE_FIELD, None
                    )
                    if isinstance(continuation_evidence, dict):
                        attempt_record[_CURSOR_CONTINUATION_EVIDENCE_FIELD] = dict(
                            continuation_evidence
                        )
                    continuation_error_class = (
                        _classify_codex_auto_agent_retryable_exhaustion(
                            failure_exc,
                            candidate=candidate,
                            attempted_provider_call=attempted_provider_call,
                        )
                        or "continuation_state_unavailable"
                    )
                    continuation_plan = probe_failure_plan
                    _update_codex_auto_agent_retryable_attempt_record(
                        attempt_record=attempt_record,
                        exc=failure_exc,
                        error_class=continuation_error_class,
                        cooldown_seconds=(
                            continuation_plan.duration_seconds
                            if continuation_plan is not None
                            else 0.0
                        ),
                        cooldown_scope=(
                            continuation_plan.applied_scope
                            if continuation_plan is not None
                            else "none"
                        ),
                        alias_model=alias_model,
                        candidate=candidate,
                    )
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=continuation_error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    fresh_fallback_body = (
                        _cursor_session_continuation_replay_safe_fresh_dispatch_body(
                            failure_exc
                        )
                    )
                    if fresh_fallback_body is not None:
                        sa_mod = _session_affinity_mod()
                        base_session_identity = session_owner_identity
                        if not isinstance(base_session_identity, str) or not (
                            base_session_identity.strip()
                        ):
                            # Do not inject leftover Cursor/parent lease
                            # identity just because this request omitted one.
                            # The skip-rebind helper mints from this request's
                            # call id, or fail-closes when no identity exists.
                            base_session_identity = None
                        prepared_request_body = fresh_fallback_body
                        has_continuation_state = _codex_auto_agent_request_has_continuation_state(
                            prepared_request_body
                        )
                        has_previous_response_id = bool(
                            prepared_request_body.get("previous_response_id")
                        )
                        if replay_safety is not None:
                            replay_safety = (
                                sa_mod.classify_session_owner_replay_safety_body(
                                    prepared_request_body
                                )
                            )
                        account_failover_replay_safe = (
                            replay_safety.safe
                            if replay_safety is not None
                            else True
                        )
                        rebind_cursor_skip = getattr(
                            sa_mod,
                            "rebind_request_session_owner_after_cursor_replay_skip",
                            None,
                        )
                        rebound = True
                        if callable(rebind_cursor_skip):
                            rebound = rebind_cursor_skip(
                                request,
                                rebuilt_body=prepared_request_body,
                                base_session_identity=base_session_identity,
                            )
                        if not attempted_provider_call:
                            _refund_selection_budget_if_no_provider_egress(
                                attempt_record=attempt_record,
                                budget_was_counted=selection_budget_counted,
                                selection_provider_egress_reached=(
                                    selection_provider_egress_reached
                                ),
                            )
                        if rebound is False:
                            lease_after = None
                            get_lease = getattr(
                                sa_mod,
                                "get_request_session_owner_lease",
                                None,
                            )
                            if callable(get_lease):
                                lease_after = get_lease(request)
                            classify = getattr(
                                sa_mod,
                                "classify_session_owner_replay_safety_body",
                                None,
                            )
                            rebuilt_replay_safety = replay_safety
                            if callable(classify):
                                rebuilt_replay_safety = classify(
                                    prepared_request_body
                                )
                            replay_safe = (
                                rebuilt_replay_safety.safe
                                if rebuilt_replay_safety is not None
                                else (not has_previous_response_id)
                            )
                            if not replay_safe or has_previous_response_id:
                                failure_phase = (
                                    "session_owner_redispatch_previous_response_id"
                                )
                            elif (
                                lease_after is not None
                                and getattr(
                                    lease_after, "held_reservation", False
                                )
                                and getattr(
                                    lease_after, "reservation_token", None
                                )
                                and not getattr(lease_after, "released", False)
                            ):
                                failure_phase = (
                                    "session_owner_held_lease_on_identity_transition"
                                )
                            elif lease_after is not None:
                                failure_phase = (
                                    "session_owner_request_lease_identity_conflict"
                                )
                            else:
                                failure_phase = (
                                    "session_owner_redispatch_missing_identity"
                                )
                            session_identity = None
                            if lease_after is not None:
                                session_identity = getattr(
                                    lease_after, "session_identity", None
                                )
                            if not isinstance(session_identity, str) or not (
                                session_identity.strip()
                            ):
                                session_identity = base_session_identity
                            if not isinstance(session_identity, str) or not (
                                session_identity.strip()
                            ):
                                session_identity = None
                            sa_mod.raise_session_owner_redispatch_required(
                                session_identity=session_identity,
                                alias_model=(
                                    selection.get("alias_model") or alias_model
                                ),
                                candidate=candidate,
                                failure_phase=failure_phase,
                                attempted_provider_call=attempted_provider_call,
                                request=request,
                                replay_safety=rebuilt_replay_safety,
                            )
                        deterministically_ineligible_candidate_keys.add(cooldown_key)
                        last_retryable_exc = failure_exc
                        break
                    _raise_terminal_alias_failure(
                        failure_exc,
                        extra_fields=(
                            {
                                field_name: value
                                for field_name, value in (
                                    (
                                        "aawm_passthrough_request_shape_summary",
                                        cursor_replay_rejection_request_shape_summary,
                                    ),
                                    (
                                        "cursor_replay_fresh_dispatch_reject",
                                        cursor_replay_fresh_dispatch_reject,
                                    ),
                                )
                                if value is not None
                            }
                            or None
                        ),
                    )
                kimi_failure_metadata = _get_safe_kimi_code_probe_failure_metadata(
                    failure_exc,
                    candidate=candidate,
                )
                kimi_terminal_policy = kimi_retry_disposition(
                    candidate,
                    kimi_failure_metadata,
                )
                if (
                    kimi_terminal_policy is not None
                    and kimi_terminal_policy.retryable is False
                ):
                    terminal_detail = kimi_code_terminal_http_detail(
                        failure_exc,
                        candidate,
                    )
                    if terminal_detail is None:
                        terminal_detail = (
                            kimi_terminal_policy.http_status,
                            {
                                "error": {
                                    "message": kimi_terminal_policy.error_code,
                                    "type": kimi_terminal_policy.kind,
                                    "code": kimi_terminal_policy.error_code,
                                }
                            },
                        )
                    terminal_http = HTTPException(
                        status_code=terminal_detail[0],
                        detail=terminal_detail[1],
                    )
                    setattr(terminal_http, "kimi_code_retryable", False)
                    setattr(terminal_http, "kimi_code_failure_kind", kimi_terminal_policy.kind)
                    _raise_terminal_alias_failure(terminal_http)
                error_class = _classify_kimi_code_auto_agent_probe_failure(kimi_failure_metadata)
                if error_class is None:
                    error_class = _classify_kimi_invalid_request_failure(
                        failure_exc,
                        candidate=candidate,
                        kimi_failure_metadata=kimi_failure_metadata,
                    )
                if error_class is None:
                    error_class = _classify_codex_cohere_candidate_failure(
                        failure_exc,
                        candidate=candidate,
                        is_codex_alias=codex_failure_evidence_alias is not None,
                        attempted_provider_call=attempted_provider_call,
                    )
                if error_class is None:
                    error_class = _classify_codex_zai_coding_plan_candidate_failure(
                        failure_exc,
                        candidate=candidate,
                        attempted_provider_call=attempted_provider_call,
                    )
                if error_class is None:
                    error_class = _classify_codex_opencode_go_candidate_failure(
                        failure_exc,
                        candidate=candidate,
                        attempted_provider_call=attempted_provider_call,
                    )
                if error_class is None:
                    error_class = _classify_codex_auto_agent_retryable_exhaustion(
                        failure_exc,
                        candidate=candidate,
                        attempted_provider_call=attempted_provider_call,
                    )
                if error_class is None:
                    error_class = fresh_codex_auth_error_class
                if attempt_record.get(SCHEMA_REJECTION_KEY) is not None:
                    error_class, _ = resolve_schema_rejection_failure_identity(
                        failure_class=error_class,
                        error_code=attempt_record.get("error_code"),
                    )
                if nous_preflight_reselect_eligible:
                    error_class = "candidate_deterministically_ineligible"
                if kimi_contract_preflight_reselect_eligible:
                    error_class = "candidate_deterministically_ineligible"
                if wire_replay_prohibited:
                    recovery_decision = _observe_capacity_recovery(
                        failure_exc,
                        candidate=candidate,
                        error_class=error_class,
                        alternate_route_available=(
                            not _provider_owned_continuation()
                            and not has_previous_response_id
                        ),
                    )
                    if recovery_decision.action in {
                        CapacityRecoveryAction.RETRY_SAME_ROUTE,
                        CapacityRecoveryAction.ROUTE_TRANSITION,
                        CapacityRecoveryAction.REDISPATCH,
                    }:
                        wire_replay_prohibited = False
                    provider_returned = getattr(
                        failure_exc, "_aawm_provider_returned", None
                    )
                    if not isinstance(provider_returned, bool):
                        provider_returned = getattr(
                            failure_exc, "provider_returned", None
                        )
                    error_payload = getattr(failure_exc, "error_payload", None)
                    event_type = (
                        error_payload.get("type")
                        if isinstance(error_payload, dict)
                        else None
                    )
                    request_ledger = get_request_provider_call_ledger(request)
                    capacity_retry_authorized = None
                    if request_ledger is not None:
                        capacity_retry_authorized = bool(
                            request_ledger.snapshot().get(
                                "capacity_retry_authorized"
                            )
                            is True
                        )
                    if (
                        capacity_retry_coordinator is not None
                        and is_openai_capacity_recovery_safe(
                            wire_commitment,
                            provider_returned=provider_returned,
                            capacity_retry_authorized=capacity_retry_authorized,
                            status_code=_extract_adapter_exception_status_code(
                                failure_exc
                            ),
                            error_class=error_class,
                            error_payload=error_payload,
                            event_type=event_type,
                        )
                    ):
                        wire_replay_prohibited = False
                if wire_replay_prohibited:
                    terminal_error_class = (
                        error_class
                        or early_pre_commit_error_class
                        or "provider_terminal_error"
                    )
                    _update_codex_auto_agent_retryable_attempt_record(
                        attempt_record=attempt_record,
                        exc=failure_exc,
                        error_class=terminal_error_class,
                        cooldown_seconds=0.0,
                        cooldown_scope="none",
                        alias_model=alias_model,
                        candidate=candidate,
                    )
                    attempt_record["status"] = (
                        "terminal_openai_wire_replay_blocked"
                    )
                    attempt_record["failure_phase"] = (
                        "openai_wire_replay_blocked"
                    )
                    attempt_record["wire_commitment"] = wire_commitment
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=terminal_error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    _raise_terminal_alias_failure(
                        failure_exc,
                        preserve_upstream_failure=True,
                        extra_fields={"wire_commitment": wire_commitment},
                    )
                _remember_capacity_failure(
                    failure_exc=failure_exc,
                    error_class=error_class,
                    attempted_provider_call=attempted_provider_call,
                )
                expiry_source = _capacity_expiry_source(
                    failure_exc=failure_exc,
                    error_class=error_class,
                )
                if expiry_source is not None:
                    _terminate_alias_capacity_retry_expiry(
                        failure_exc=expiry_source[0],
                        error_class=expiry_source[1],
                        kimi_failure_metadata=kimi_failure_metadata,
                    )
                if capacity_retry_coordinator is not None:
                    capacity_error_status_code = (
                        _extract_adapter_exception_status_code(failure_exc)
                    )
                    if (
                        error_class
                        not in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
                    ):
                        capacity_retry_coordinator.record_terminal(
                            "non_capacity_error",
                            error_class=error_class or "unknown",
                            status_code=capacity_error_status_code,
                        )
                if error_class is None:
                    if alias_family == "codex_auto_agent":
                        record_terminal_alias_failure(
                            failure_exc,
                            selected_provider=candidate.get("provider"),
                            selected_model=candidate.get("model"),
                            attempted_provider_call=attempted_provider_call,
                        )
                    raise _proxy_exception_for_unclassified_probe_failure(failure_exc)
                if attempted_provider_call:
                    failed_provider_candidate_keys.add(cooldown_key)
                deterministically_ineligible = (
                    _error_signals._is_codex_auto_agent_candidate_deterministically_ineligible(
                        failure_exc
                    )
                    or nous_preflight_reselect_eligible
                    or grok_native_version_preflight_reselect_eligible
                    or kimi_contract_preflight_reselect_eligible
                )
                fresh_dispatch = _genuinely_fresh_dispatch(selection)
                validated_unowned_replay = _validated_unowned_replay(selection)
                deterministic_exclusion_eligible = (
                    fresh_dispatch or validated_unowned_replay
                )
                marker_reason: str | None = None
                if (
                    deterministically_ineligible
                    and deterministic_exclusion_eligible
                    and not nous_preflight_reselect_eligible
                    and not grok_native_version_preflight_reselect_eligible
                    and not kimi_contract_preflight_reselect_eligible
                ):
                    marker_reason = (
                        getattr(failure_exc, "ineligibility_reason", None)
                        or "deterministic_candidate_ineligible"
                    )
                elif (
                    fresh_dispatch
                    and account_failover_replay_safe
                    and attempted_provider_call
                    and bool(str(candidate.get("route_family") or "").strip())
                    and not str(candidate.get("route_family") or "").strip().lower().startswith(
                        "anthropic_"
                    )
                    and error_class
                    in {"upstream_timeout", "upstream_transient_internal"}
                ):
                    marker_reason = error_class
                elif (
                    _error_signals._is_codex_auto_agent_cursor_agent_candidate(
                        candidate
                    )
                    and error_class
                    in {"upstream_timeout", "upstream_transient_internal"}
                ):
                    marker_reason = error_class
                if marker_reason is not None:
                    try:
                        semantic_marker = (
                            await alias_routing_state.mark_candidate_semantic_ineligibility(
                                alias_family=alias_family,
                                candidate_key=cooldown_key,
                                reason=marker_reason,
                            )
                        )
                    except Exception:
                        semantic_marker = None
                    if semantic_marker is not None:
                        attempt_record[
                            "candidate_semantic_ineligibility_reason"
                        ] = semantic_marker.get("reason")
                        attempt_record[
                            "candidate_semantic_ineligibility_state_source"
                        ] = semantic_marker.get("state_source") or "memory"
                        attempt_record[
                            "candidate_semantic_ineligibility_remaining_seconds"
                        ] = semantic_marker.get("remaining_seconds")
                if (
                    deterministically_ineligible
                    and (
                        deterministic_exclusion_eligible
                        or (replay_safety is not None and replay_safety.safe)
                    )
                ):
                    if deterministic_exclusion_eligible:
                        if xai_no_io_selection_skip_reason is None:
                            _refund_selection_budget_if_no_provider_egress(
                                attempt_record=attempt_record,
                                budget_was_counted=selection_budget_counted,
                                selection_provider_egress_reached=(
                                    selection_provider_egress_reached
                                ),
                            )
                    deterministically_ineligible_candidate_keys.add(cooldown_key)
                last_retryable_exc = failure_exc
                native_grok_recovery_candidate = (
                    _is_codex_auto_agent_native_grok_4_5_candidate(candidate)
                )
                native_grok_cooldown_scope = (
                    probe_failure_plan.applied_scope
                    if probe_failure_plan is not None
                    else "none"
                )
                native_grok_retry_eligible = (
                    _is_codex_auto_agent_native_grok_continuation_transient_retry_eligible(
                        is_native_grok_4_5_candidate=(
                            native_grok_recovery_candidate
                        ),
                        has_continuation_state=_provider_owned_continuation(),
                        error_class=error_class,
                        cooldown_scope=native_grok_cooldown_scope,
                    )
                )
                if native_grok_retry_eligible:
                    if failover_ordinal > 0:
                        provider_candidate_attempts += 1
                    native_grok_continuation_transient_provider_attempts += 1
                    (
                        should_retry_same_candidate,
                        same_candidate_backoff_seconds,
                        native_grok_retry_metadata,
                    ) = _plan_codex_auto_agent_native_grok_continuation_transient_retry(
                        is_native_grok_4_5_candidate=(
                            native_grok_recovery_candidate
                        ),
                        has_continuation_state=_provider_owned_continuation(),
                        error_class=error_class,
                        cooldown_scope=native_grok_cooldown_scope,
                        provider_attempt=(
                            native_grok_continuation_transient_provider_attempts
                        ),
                        provider=str(candidate.get("provider") or "") or None,
                        model=str(candidate.get("model") or "") or None,
                        route_family=str(candidate.get("route_family") or "") or None,
                        max_attempts=native_grok_continuation_transient_max_attempts,
                    )
                    if native_grok_retry_metadata is not None:
                        attempt_record[
                            "native_grok_continuation_retry"
                        ] = native_grok_retry_metadata
                    error_tokens = _update_codex_auto_agent_retryable_attempt_record(
                        attempt_record=attempt_record,
                        exc=failure_exc,
                        error_class=error_class,
                        cooldown_seconds=(
                            probe_failure_plan.duration_seconds
                            if probe_failure_plan is not None
                            else 0.0
                        ),
                        cooldown_scope=native_grok_cooldown_scope,
                        alias_model=alias_model,
                        candidate=candidate,
                    )
                    attempt_record["shadow_failure_action"] = (
                        _error_signals.build_shadow_failure_action_decision_from_exc(
                            failure_exc,
                            candidate=candidate,
                            current_error_class=error_class,
                            current_cooldown_scope=native_grok_cooldown_scope,
                            current_status=attempt_record.get("status"),
                        ).to_observability_dict()
                    )
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    verbose_proxy_logger.debug(
                        "%s auto-agent alias %s target %s/%s hit %s on "
                        "native continuation attempt %s; cooldown %.1fs scope=%s "
                        "tokens=%s",
                        log_label,
                        alias_model,
                        candidate["provider"],
                        candidate["model"],
                        error_class,
                        len(attempts),
                        0.0,
                        native_grok_cooldown_scope,
                        sorted(error_tokens),
                    )
                    if should_retry_same_candidate:
                        # Native-grok backoff sleep is NEVER inside the probe lock.
                        if (
                            same_candidate_backoff_seconds
                            and same_candidate_backoff_seconds > 0
                        ):
                            await asyncio.sleep(same_candidate_backoff_seconds)
                        attempt_record = _codex_auto_agent_candidate_public_shape(
                            candidate,
                            lane_key=selection.get("lane_key"),
                            reason="native_grok_continuation_same_candidate_retry",
                        )
                        attempt_record["attempted_provider_call"] = False
                        continue
                    # Native policy owns terminal behavior after its exact
                    # request-scoped budget is exhausted.
                    _raise_terminal_alias_failure(last_retryable_exc)
                account_slot = _codex_oauth_candidate_slot(candidate)
                if (
                    error_class
                    in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
                    or error_class == "openai_response_protection_unavailable"
                ):
                    same_account_transient_attempts_by_slot[account_slot] = (
                        same_account_transient_attempts_by_slot.get(account_slot, 0)
                        + 1
                    )
                pre_commit_retry_plan = _error_signals.plan_responses_pre_commit_retry(
                    error_class=error_class,
                    same_account_transient_attempts=(
                        same_account_transient_attempts_by_slot.get(
                            account_slot, 0
                        )
                    ),
                    elapsed_seconds=(
                        capacity_retry_coordinator.elapsed_seconds
                        if capacity_retry_coordinator is not None
                        else time.monotonic() - request_retry_started_at
                    ),
                    budget=(
                        capacity_retry_coordinator.budget
                        if capacity_retry_coordinator is not None
                        else request_retry_budget
                    ),
                    openai_alpha_capacity_retry_enabled=(
                        _error_signals._is_openai_alpha_capacity_retry_enabled(
                            request=request,
                            candidate=candidate,
                            is_codex_alias=is_codex_alias,
                        )
                        and capacity_retry_coordinator is not None
                    ),
                )
                # Non-OpenAI adapters often surface typed 429/5xx exceptions
                # without LiteLLM's private provider-return marker.  Mark a
                # structured transient response before retry, rotation, or
                # redispatch decisions consume this attempt. Transport and
                # unknown failures remain unmarked.
                if (
                    attempt_record.get("attempted_provider_call") is True
                    and attempt_record.get("provider_returned") is not True
                    and str(candidate.get("provider") or "").strip().lower()
                    not in {"", "openai"}
                    and error_class
                    in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
                    and (
                        attempt_record.get("error_status_code")
                        or _extract_adapter_exception_status_code(failure_exc)
                    )
                    in {408, 429, 500, 502, 503, 504, 529}
                ):
                    attempt_record["provider_returned"] = True
                capacity_recovery_decision = None
                capacity_route_transition_decision = None
                if (
                    attempted_provider_call
                    and error_class
                    in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
                ):
                    # The local planner still carries provider-specific
                    # cooldown policy, but it cannot decide whether a
                    # capacity result is replay-safe.  Ask the request owner
                    # before allowing same-account retry or account/candidate
                    # rotation.  This also covers caller-managed hidden retry,
                    # whose exception arrives here after observing the same
                    # failure without consuming the route decision.
                    capacity_recovery_decision = _observe_capacity_recovery(
                        failure_exc,
                        candidate=candidate,
                        error_class=error_class,
                        alternate_route_available=(
                            not _provider_owned_continuation()
                            and not has_previous_response_id
                        ),
                    )
                    if capacity_recovery_decision.action in {
                        CapacityRecoveryAction.REPLAY_VETO,
                        CapacityRecoveryAction.BUDGET_EXHAUSTED,
                        CapacityRecoveryAction.TERMINAL,
                    }:
                        # Do not let a local 429/5xx classifier reopen a
                        # request whose owner has already established an
                        # unknown outcome, invalid ledger, cancellation, or
                        # exhausted request budget.  The terminal helper will
                        # reuse this decision and emit the correct handoff or
                        # veto metadata exactly once.
                        _raise_terminal_alias_failure(
                            failure_exc,
                            preserve_upstream_failure=True,
                        )
                    if capacity_recovery_decision.action is CapacityRecoveryAction.REDISPATCH:
                        # Redispatch is a caller handoff, never a local retry.
                        # Let the terminal helper consume the acknowledged
                        # owner decision and raise the established redispatch
                        # exception with the original attempt evidence.
                        _raise_terminal_alias_failure(
                            failure_exc,
                            preserve_upstream_failure=True,
                        )
                    if capacity_recovery_decision.action is CapacityRecoveryAction.ROUTE_TRANSITION:
                        capacity_route_transition_decision = (
                            capacity_recovery_decision
                        )
                        # Skip the local same-account wait.  The next action
                        # must be an account/candidate transition under the
                        # same request owner and ledger.
                        prefer_account_failover = True
                    elif capacity_recovery_decision.action is CapacityRecoveryAction.RETRY_SAME_ROUTE:
                        # The retry branch below is the concrete consumer of
                        # this decision.  It must not be left pending for the
                        # stream finalizer to interpret as a terminal event.
                        if not capacity_recovery_owner.decision_consumed(
                            capacity_recovery_decision
                        ):
                            capacity_recovery_owner.consume_decision(
                                capacity_recovery_decision,
                                consumer="alias-same-route-retry",
                            )
                        if pre_commit_retry_plan["action"] != "retry_same_account":
                            pre_commit_retry_plan = {
                                **pre_commit_retry_plan,
                                "action": "retry_same_account",
                            }
                prefer_account_failover = _prefer_codex_oauth_account_failover(
                    candidate=candidate,
                    selection=selection,
                    error_class=error_class,
                    attempt_record=attempt_record,
                    provider_status_code=_extract_adapter_exception_status_code(
                        failure_exc
                    ),
                )
                if (
                    capacity_recovery_decision is not None
                    and capacity_recovery_decision.action
                    is CapacityRecoveryAction.RETRY_SAME_ROUTE
                ):
                    # The request-scoped owner is authoritative: a local
                    # quota/exhaustion hint must not turn its bounded
                    # same-route retry into an account rotation.
                    prefer_account_failover = False
                elif capacity_route_transition_decision is not None:
                    prefer_account_failover = True
                provider_capacity_rotation_due = (
                    same_account_transient_attempts_by_slot.get(account_slot, 0)
                    >= _error_signals.RESPONSES_PRE_COMMIT_TRANSIENT_MAX_ATTEMPTS
                    and error_class
                    in {
                        "rate_limited",
                        "server_overloaded",
                        "upstream_overloaded",
                        "capacity_exhausted",
                    }
                    and attempted_provider_call
                    and attempt_record.get("provider_returned") is True
                    and not _provider_owned_continuation()
                    and not has_previous_response_id
                    and account_failover_replay_safe
                    and _is_codex_oauth_account_candidate is not None
                    and _is_codex_oauth_account_candidate(candidate)
                )
                if (
                    capacity_recovery_decision is not None
                    and capacity_recovery_decision.action
                    is CapacityRecoveryAction.RETRY_SAME_ROUTE
                ):
                    provider_capacity_rotation_due = False
                elif capacity_route_transition_decision is not None:
                    provider_capacity_rotation_due = True
                if provider_capacity_rotation_due:
                    # The bounded same-account retry has already been
                    # consumed. A fresh provider-confirmed no-effect failure
                    # may now rotate to the portable acct1/acct2 lane instead
                    # of entering another long capacity wait or terminalizing.
                    prefer_account_failover = True
                if (
                    not prefer_account_failover
                    and not _provider_owned_continuation()
                    and pre_commit_retry_plan["action"] == "retry_same_account"
                ):
                    wait_seconds = float(pre_commit_retry_plan["wait_seconds"] or 0.0)
                    attempt_record["pre_commit_retry"] = {
                        "action": pre_commit_retry_plan["action"],
                        "error_class": error_class,
                        "wait_seconds": wait_seconds,
                        "apply_account_exhaustion_cooldown": False,
                    }
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    if wait_seconds > 0:
                        if capacity_retry_coordinator is not None:
                            try:
                                wakeup_reason = await await_with_client_disconnect(
                                    lambda: capacity_retry_coordinator.sleep_with_wakeup(
                                        wait_seconds,
                                        error_class=error_class,
                                        status_code=capacity_error_status_code,
                                    ),
                                    request=request,
                                )
                            except ClientDisconnectedCancellation:
                                capacity_retry_coordinator.record_terminal(
                                    "client_disconnected",
                                    error_class=error_class or "client_disconnected",
                                    status_code=capacity_error_status_code,
                                )
                                raise
                            except asyncio.CancelledError:
                                capacity_retry_coordinator.record_terminal(
                                    "cancelled",
                                    error_class=error_class or "cancelled",
                                    status_code=capacity_error_status_code,
                                )
                                raise
                            capacity_retry_coordinator.record_retry(
                                wakeup_reason,
                                error_class=error_class,
                                status_code=capacity_error_status_code,
                            )
                        else:
                            await asyncio.sleep(wait_seconds)
                    attempt_record = _codex_auto_agent_candidate_public_shape(
                        candidate,
                        lane_key=selection.get("lane_key"),
                        reason="responses_pre_commit_same_account_retry",
                    )
                    attempt_record["attempted_provider_call"] = False
                    continue
                owner_forced_transition = False
                if (
                    pre_commit_retry_plan["action"] == "pre_stream_unavailable"
                    and error_class in _error_signals._RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES
                ):
                    recovery_decision = _observe_capacity_recovery(
                        failure_exc,
                        candidate=candidate,
                        error_class=error_class,
                        alternate_route_available=(
                            not _provider_owned_continuation()
                            and not has_previous_response_id
                        ),
                    )
                    owner_forced_transition = recovery_decision.action in {
                        CapacityRecoveryAction.RETRY_SAME_ROUTE,
                        CapacityRecoveryAction.ROUTE_TRANSITION,
                        CapacityRecoveryAction.REDISPATCH,
                    }
                if (
                    not prefer_account_failover
                    and pre_commit_retry_plan["action"] == "pre_stream_unavailable"
                    and not owner_forced_transition
                ):
                    attempt_record["pre_commit_retry"] = {
                        "action": pre_commit_retry_plan["action"],
                        "error_class": error_class,
                        "wait_seconds": pre_commit_retry_plan["wait_seconds"],
                        "apply_account_exhaustion_cooldown": False,
                        "retryable": True,
                    }
                    if error_class == "openai_response_protection_unavailable":
                        _raise_terminal_alias_failure(
                            failure_exc,
                            preserve_upstream_failure=True,
                        )
                    if _provider_owned_continuation():
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail={
                                "error": {
                                    "message": (
                                        "Upstream Responses stream failed before "
                                        "the first client byte."
                                    ),
                                    "type": error_class,
                                    "code": "responses_pre_commit_retry_exhausted",
                                    "retryable": True,
                                }
                            },
                            headers={
                                "Retry-After": str(
                                    int(
                                        pre_commit_retry_plan["wait_seconds"]
                                        or 10
                                    )
                                )
                            },
                        )
                    _exclude_codex_auto_agent_request_local_candidate_without_cooldown(
                        request,
                        candidate=candidate,
                        lane_key=selection.get("lane_key"),
                    )
                # The plan was resolved inside the probe lock above.  After probe
                # lock release, execute_cooldown_publication_transaction performed
                # the atomic memory publish + durable commit + local index update
                # under the family lock + sorted probe locks (canonical order).
                # Post-release only the request-local action remains.
                plan = probe_failure_plan
                assert plan is not None
                cooldown_seconds = cohere_monthly_publication_duration(plan)
                if plan.request_local_action == "request_local_cooldown":
                    _apply_request_local_cooldown_from_plan(
                        request,
                        candidate=candidate,
                        lane_key=selection.get("lane_key"),
                        cooldown_seconds=cooldown_seconds,
                    )
                cooldown_scope = plan.applied_scope
                error_tokens = _update_codex_auto_agent_retryable_attempt_record(
                    attempt_record=attempt_record,
                    exc=failure_exc,
                    error_class=error_class,
                    cooldown_seconds=cooldown_seconds,
                    cooldown_scope=cooldown_scope,
                    alias_model=alias_model,
                    candidate=candidate,
                    kimi_failure_metadata=kimi_failure_metadata,
                )
                if xai_no_io_selection_skip_reason is not None:
                    _account_xai_no_io_selection(
                        attempt_record=attempt_record,
                        reason=xai_no_io_selection_skip_reason,
                        budget_was_counted=selection_budget_counted,
                        selection_provider_egress_reached=(
                            selection_provider_egress_reached
                        ),
                    )
                    if not xai_no_io_selection_reselect_eligible:
                        attempt_record["status"] = "terminal_xai_no_io"
                        _record_auto_agent_alias_attempt_failure(
                            alias_family=alias_family,
                            alias_model=alias_model,
                            request=request,
                            prepared_request_body=prepared_request_body,
                            selection=selection,
                            attempts=attempts,
                            attempt_record=attempt_record,
                            error_class=error_class,
                            add_alias_metadata_fn=add_alias_metadata_fn,
                        )
                        _raise_terminal_alias_failure(failure_exc)
                # D1-586: observational shadow action only. Does not change retry,
                # failover, sleep, admission, or cooldown enforcement paths.
                attempt_record["shadow_failure_action"] = (
                    _error_signals.build_shadow_failure_action_decision_from_exc(
                        failure_exc,
                        candidate=candidate,
                        current_error_class=error_class,
                        current_cooldown_scope=cooldown_scope,
                        current_status=attempt_record.get("status"),
                    ).to_observability_dict()
                )
                if (
                    error_class == "provider_terminal_error"
                    and _error_signals._is_codex_auto_agent_cursor_agent_provider_terminal_response(
                        failure_exc,
                        candidate=candidate,
                        attempted_provider_call=attempted_provider_call,
                    )
                ):
                    attempt_record["status"] = (
                        "terminal_provider_error_no_cooldown"
                    )
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    _raise_terminal_alias_failure(failure_exc)
                authenticated_token_pin = (
                    _is_authenticated_codex_continuation_pin(selection)
                )
                durable_source_snapshot = (
                    await _read_native_openai_responses_owner_snapshot(
                        candidate=candidate,
                        selection=selection,
                    )
                )
                account_failover_planned = (
                    False
                    if authenticated_token_pin
                    and not account_failover_replay_safe
                    else _plan_codex_oauth_account_failover(
                        request,
                        candidate=candidate,
                        selection=selection,
                        attempt_record=attempt_record,
                        error_class=error_class,
                        has_continuation_state=_provider_owned_continuation(),
                        has_previous_response_id=has_previous_response_id,
                        has_account_bound_state=bool(
                            selection.get("has_account_bound_state")
                        ),
                        account_failover_replay_safe=account_failover_replay_safe,
                        provider_status_code=attempt_record.get(
                            "error_status_code"
                        ),
                        allow_provider_capacity_rotation=(
                            provider_capacity_rotation_due
                        ),
                    )
                )
                if account_failover_planned:
                    _carry_native_openai_responses_owner_snapshot(
                        durable_source_snapshot
                    )
                fresh_candidate_transition = (
                    capacity_route_transition_decision is not None
                    and not account_failover_planned
                    and is_codex_alias
                    and _genuinely_fresh_dispatch(selection)
                )
                if (
                    capacity_route_transition_decision is not None
                    and (account_failover_planned or fresh_candidate_transition)
                ):
                    pending_capacity_route_transition = (
                        capacity_route_transition_decision
                    )
                    pending_capacity_route_transition_from_key = cooldown_key
                if (
                    (cooldown_scope == "none" or fresh_candidate_transition)
                    and not _provider_owned_continuation()
                    and not deterministically_ineligible
                    and (
                        xai_no_io_selection_skip_reason is None
                        or xai_no_io_selection_reselect_eligible
                    )
                ):
                    _exclude_codex_auto_agent_request_local_candidate_without_cooldown(
                        request,
                        candidate=candidate,
                        lane_key=selection.get("lane_key"),
                    )
                if (
                    error_class == "token_invalidated"
                    and (
                        (
                            _provider_owned_continuation()
                            and not account_failover_replay_safe
                        )
                        or (
                            authenticated_token_pin
                            and has_continuation_state
                        )
                    )
                    and not account_failover_planned
                ):
                    attempt_record["status"] = (
                        "terminal_authenticated_continuation_unavailable"
                        if authenticated_token_pin
                        else "terminal_in_flight_token_invalidated"
                    )
                    failure_body = _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                        redispatch_required=not authenticated_token_pin,
                        defer_terminal_error=True,
                    )
                    if authenticated_token_pin:
                        _raise_authenticated_codex_continuation_unavailable(
                            candidate=candidate,
                            selection=selection,
                            attempt_record=attempt_record,
                            attempts=attempts,
                            failure_body=failure_body,
                            error_tokens=error_tokens,
                            cooldown_seconds=cooldown_seconds,
                            cooldown_scope="none",
                            failure_phase="token_invalidated_continuation",
                        )
                    failure_metadata = failure_body.get("litellm_metadata") or {}
                    try:
                        raise_redispatch_required_fn(
                            candidate=candidate,
                            lane_key=selection.get("lane_key"),
                            cooldown_seconds=0.0,
                            error_tokens=error_tokens,
                            alias_model=alias_model,
                            error_class=error_class,
                            cooldown_scope="none",
                            error_status_code=attempt_record.get("error_status_code"),
                            error_type=attempt_record.get("error_type"),
                            error_code=attempt_record.get("error_code"),
                            retry_after_seconds=0.0,
                            failure_phase="token_invalidated_continuation",
                            attempted_provider_call=attempt_record.get(
                                "attempted_provider_call"
                            ),
                            audit_events=failure_metadata.get(
                                "aawm_alias_routing_audit_events"
                            ),
                            attempts=failure_metadata.get(attempts_metadata_key),
                            skipped_candidates=failure_metadata.get(
                                skipped_candidates_metadata_key
                            ),
                        )
                    except HTTPException as final_exc:
                        _emit_validated_redispatch_terminal_event(
                            exc=final_exc,
                            request=request,
                            alias_family=alias_family,
                            alias_model=alias_model,
                            request_body=prepared_request_body,
                            selection=selection,
                            attempts=attempts,
                            emit_pre_attempt_terminal_event=(
                                _emit_auto_agent_alias_pre_attempt_terminal_event
                            ),
                        )
                        raise
                if (
                    _provider_owned_continuation()
                    and cooldown_scope != "none"
                    and not account_failover_planned
                    and not (
                        error_class == "candidate_unavailable"
                        and account_failover_replay_safe
                    )
                ):
                    attempt_record["status"] = (
                        "terminal_authenticated_continuation_unavailable"
                        if authenticated_token_pin
                        else "terminal_in_flight_cooldown_set"
                    )
                    failure_body = _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                        redispatch_required=not authenticated_token_pin,
                        defer_terminal_error=True,
                    )
                    if authenticated_token_pin:
                        _raise_authenticated_codex_continuation_unavailable(
                            candidate=candidate,
                            selection=selection,
                            attempt_record=attempt_record,
                            attempts=attempts,
                            failure_body=failure_body,
                            error_tokens=error_tokens,
                            cooldown_seconds=cooldown_seconds,
                            cooldown_scope=cooldown_scope,
                            failure_phase=(
                                attempt_record.get("failure_phase")
                                or "authenticated_continuation_cooldown"
                            ),
                        )
                    failure_metadata = failure_body.get("litellm_metadata") or {}
                    verbose_proxy_logger.debug(
                        "%s auto-agent alias %s target %s/%s hit %s "
                        "for an in-flight session on attempt %s; signaling redispatch",
                        log_label,
                        alias_model,
                        candidate["provider"],
                        candidate["model"],
                        error_class,
                        len(attempts),
                    )
                    try:
                        raise_redispatch_required_fn(
                            candidate=candidate,
                            lane_key=selection.get("lane_key"),
                            cooldown_seconds=cooldown_seconds,
                            error_tokens=error_tokens,
                            alias_model=alias_model,
                            error_class=error_class,
                            cooldown_scope=cooldown_scope,
                            error_status_code=attempt_record.get("error_status_code"),
                            error_type=attempt_record.get("error_type"),
                            error_code=attempt_record.get("error_code"),
                            retry_after_seconds=attempt_record.get("retry_after_seconds"),
                            failure_phase=attempt_record.get("failure_phase"),
                            attempted_provider_call=attempt_record.get(
                                "attempted_provider_call"
                            ),
                            audit_events=failure_metadata.get(
                                "aawm_alias_routing_audit_events"
                            ),
                            attempts=failure_metadata.get(attempts_metadata_key),
                            skipped_candidates=failure_metadata.get(
                                skipped_candidates_metadata_key
                            ),
                        )
                    except HTTPException as final_exc:
                        _emit_validated_redispatch_terminal_event(
                            exc=final_exc,
                            request=request,
                            alias_family=alias_family,
                            alias_model=alias_model,
                            request_body=prepared_request_body,
                            selection=selection,
                            attempts=attempts,
                            emit_pre_attempt_terminal_event=(
                                _emit_auto_agent_alias_pre_attempt_terminal_event
                            ),
                        )
                        raise
                if account_failover_planned:
                    if (
                        selection_budget_counted
                        and not selection_provider_egress_reached
                        and attempt_record.get(
                            "provider_attempt_budget_refunded"
                        )
                        is not True
                    ):
                        provider_candidate_attempts = max(
                            0,
                            provider_candidate_attempts - 1,
                        )
                        attempt_record["provider_attempt_budget_refunded"] = True
                    else:
                        attempt_record.setdefault(
                            "provider_attempt_budget_refunded",
                            False,
                        )
                    _mark_auto_agent_alias_request_failover_pending(
                        request,
                        attempt_record,
                    )
                    _record_auto_agent_alias_attempt_failure(
                        alias_family=alias_family,
                        alias_model=alias_model,
                        request=request,
                        prepared_request_body=prepared_request_body,
                        selection=selection,
                        attempts=attempts,
                        attempt_record=attempt_record,
                        error_class=error_class,
                        add_alias_metadata_fn=add_alias_metadata_fn,
                    )
                    verbose_proxy_logger.debug(
                        "%s auto-agent alias %s moving from Codex OAuth "
                        "account %s after %s",
                        log_label,
                        alias_model,
                        candidate.get("codex_oauth_account_label"),
                        error_class,
                    )
                    break
                if (
                    failover_ordinal > 0
                    and xai_no_io_selection_skip_reason is None
                    and (
                        attempted_provider_call
                        or selection_provider_egress_reached
                    )
                ):
                    provider_candidate_attempts += 1
                _record_auto_agent_alias_attempt_failure(
                    alias_family=alias_family,
                    alias_model=alias_model,
                    request=request,
                    prepared_request_body=prepared_request_body,
                    selection=selection,
                    attempts=attempts,
                    attempt_record=attempt_record,
                    error_class=error_class,
                    add_alias_metadata_fn=add_alias_metadata_fn,
                )
                verbose_proxy_logger.debug(
                    "%s auto-agent alias %s target %s/%s hit %s on attempt %s; " "cooldown %.1fs scope=%s tokens=%s",
                    log_label,
                    alias_model,
                    candidate["provider"],
                    candidate["model"],
                    error_class,
                    len(attempts),
                    cooldown_seconds,
                    cooldown_scope,
                    sorted(error_tokens),
                )
                break

        finally:
            # D1-564: encompass every post-admission path. Lease must not
            # leak on attempt-record, cooldown precheck, probe-lock,
            # follower-wait, provider I/O, cancellation, or exception.
            if admission_lease is not None:
                try:
                    await _admission_mod().release_provider_lane_admission(
                        admission_lease
                    )
                except Exception:  # noqa: BLE001
                    pass
                admission_lease = None
    if last_retryable_exc is not None:
        _raise_terminal_alias_failure(last_retryable_exc)
    raise HTTPException(
        status_code=429,
        detail=no_candidate_detail,
    )


def _resolve_failure_plan(  # noqa: PLR0915
    *,
    resolve_cooldown_publication_fn: ResolveCooldownPublicationFn,
    record_codex_failure_evidence_fn: RecordCodexFailureEvidenceFn,
    request: "Request",
    candidate: dict[str, Any],
    selection: dict[str, Any],
    attempt_record: dict[str, Any],
    exc: Exception,
    codex_failure_evidence_alias: Optional[str],
    kimi_failure_metadata_fn: GetKimiFailureMetadataFn,
    classify_kimi_fn: ClassifyKimiFailureFn,
    classify_retryable_fn: ClassifyRetryableFailureFn,
    grok_quota_fn: IsGrokAccountQuotaFailureFn,
    cooldown_seconds_fn: GetCooldownSecondsFn,
    fresh_codex_auth_error_class: Optional[str] = None,
    match_provider_attributed_model_unavailable_fn: MatchProviderAttributedModelUnavailableFn = (
        _error_signals._match_codex_auto_agent_provider_attributed_model_unavailable
    ),
) -> CooldownPublicationPlan:
    """Resolve ONE publication plan for ``exc`` (pure, no I/O).

    The resolver records alias-scoped Codex failure evidence when the caller
    identifies a Codex configured alias, then resolves scope/target keys
    without cooldown-map or durable writes.
    """
    from .attempt_records import (
        _attach_opencode_go_rejection_to_attempt_record,
        _attach_schema_rejection_to_attempt_record,
    )

    if isinstance(exc, ProviderCallLedgerExhausted) or getattr(
        exc,
        "aawm_call_ledger_exhausted",
        False,
    ):
        return CooldownPublicationPlan(
            memory_keys=(),
            durable_keys=(),
            duration_seconds=0.0,
            applied_scope="none",
            request_local_action=None,
            grok_account_quota_exhausted=False,
            kimi_failure_metadata=None,
            allow_ttl_shrink=False,
        )

    if _is_grok_native_version_preflight_failure(exc, candidate=candidate):
        attempt_record["attempted_provider_call"] = False
        attempt_record["provider_cooldown"] = False
        attempt_record["provider_attempt_charge"] = False
        return CooldownPublicationPlan(
            memory_keys=(),
            durable_keys=(),
            duration_seconds=0.0,
            applied_scope="none",
            request_local_action=None,
            grok_account_quota_exhausted=False,
            kimi_failure_metadata=None,
            allow_ttl_shrink=False,
        )

    if (
        _is_kimi_code_contract_preflight_failure(exc, candidate=candidate)
        and attempt_record.get("attempted_provider_call") is False
    ):
        attempt_record["attempted_provider_call"] = False
        attempt_record["provider_cooldown"] = False
        attempt_record["provider_attempt_charge"] = False
        return CooldownPublicationPlan(
            memory_keys=(),
            durable_keys=(),
            duration_seconds=0.0,
            applied_scope="none",
            request_local_action=None,
            grok_account_quota_exhausted=False,
            kimi_failure_metadata=None,
            allow_ttl_shrink=False,
        )

    attempted_provider_call = _store_attempt_failure_state(attempt_record, exc)
    schema_rejection = _attach_schema_rejection_to_attempt_record(
        attempt_record=attempt_record,
        exc=exc,
        candidate=candidate,
    )
    _attach_opencode_go_rejection_to_attempt_record(
        attempt_record=attempt_record,
        exc=exc,
        candidate=candidate,
        request=request,
    )
    if _is_cursor_session_continuation_failure(exc, candidate=candidate):
        # This is loss of one retained session, not evidence against unrelated
        # requests. Bypass the evidence accumulator as well as timed cooldowns.
        return CooldownPublicationPlan(
            memory_keys=(),
            durable_keys=(),
            duration_seconds=0.0,
            applied_scope="none",
            request_local_action=None,
        )
    if (
        _error_signals._is_codex_auto_agent_candidate_deterministically_ineligible(
            exc
        )
        and not _is_cursor_session_continuation_failure(exc, candidate=candidate)
    ):
        return CooldownPublicationPlan(
            memory_keys=(),
            durable_keys=(),
            duration_seconds=0.0,
            applied_scope="none",
            request_local_action=None,
            grok_account_quota_exhausted=False,
            kimi_failure_metadata=None,
            allow_ttl_shrink=False,
        )
    if _is_nous_credential_preflight_failure(exc, candidate=candidate):
        return CooldownPublicationPlan(
            memory_keys=(),
            durable_keys=(),
            duration_seconds=0.0,
            applied_scope="none",
            request_local_action=None,
            grok_account_quota_exhausted=False,
            kimi_failure_metadata=None,
            allow_ttl_shrink=False,
        )

    def _accepts_attempted_provider_call(fn: Any) -> bool:
        try:
            signature = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        parameter = signature.parameters.get("attempted_provider_call")
        return parameter is not None or any(
            item.kind == inspect.Parameter.VAR_KEYWORD
            for item in signature.parameters.values()
        )

    kimi_failure_metadata = kimi_failure_metadata_fn(exc, candidate=candidate)
    error_class = classify_kimi_fn(kimi_failure_metadata)
    if error_class is None:
        error_class = _classify_kimi_invalid_request_failure(
            exc,
            candidate=candidate,
            kimi_failure_metadata=kimi_failure_metadata,
        )
    if error_class is None:
        error_class = _classify_codex_cohere_candidate_failure(
            exc,
            candidate=candidate,
            is_codex_alias=codex_failure_evidence_alias is not None,
            attempted_provider_call=attempted_provider_call,
        )
    if error_class == COHERE_CANCELLATION_FAILURE_CLASS:
        return CooldownPublicationPlan()
    if error_class is None:
        error_class = _classify_codex_zai_coding_plan_candidate_failure(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )
    if error_class is None:
        error_class = _classify_codex_opencode_go_candidate_failure(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )
    provider_attributed_model_unavailable = None
    if error_class is None:
        provider_attributed_model_unavailable = (
            match_provider_attributed_model_unavailable_fn(
                exc,
                candidate=candidate,
                attempted_provider_call=attempted_provider_call,
            )
        )
        if provider_attributed_model_unavailable is not None:
            error_class = provider_attributed_model_unavailable.error_class
    if error_class is None:
        if _accepts_attempted_provider_call(classify_retryable_fn):
            error_class = classify_retryable_fn(
                exc,
                candidate=candidate,
                attempted_provider_call=attempted_provider_call,
            )
        else:
            error_class = classify_retryable_fn(exc, candidate=candidate)
    if error_class is None:
        error_class = fresh_codex_auth_error_class
    if schema_rejection is not None:
        error_class, _ = resolve_schema_rejection_failure_identity(
            failure_class=error_class,
            error_code=attempt_record.get("error_code"),
        )
    grok_account_quota_exhausted = grok_quota_fn(exc, candidate=candidate)
    if _accepts_attempted_provider_call(cooldown_seconds_fn):
        cooldown_seconds = cooldown_seconds_fn(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )
    else:
        cooldown_seconds = cooldown_seconds_fn(exc, candidate=candidate)
    # The legacy evidence classifier treats every 404 as model-unavailable.
    # Unmatched Cursor model/auth failures remain terminal and must not enter
    # either the evidence gate or request-local cooldown resolution.
    unmatched_cursor_terminal_error = (
        provider_attributed_model_unavailable is None
        and error_class == "provider_terminal_error"
        and _error_signals._is_codex_auto_agent_cursor_agent_provider_terminal_response(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )
    )
    if unmatched_cursor_terminal_error:
        return CooldownPublicationPlan(
            applied_scope="none",
            grok_account_quota_exhausted=grok_account_quota_exhausted,
            kimi_failure_metadata=kimi_failure_metadata,
        )
    if codex_failure_evidence_alias is not None:
        record_codex_failure_evidence_fn(
            canonical_alias=codex_failure_evidence_alias,
            cooldown_key=selection["cooldown_key"],
            exc=exc,
            attempt_record=attempt_record,
            cooldown_seconds=(
                cooldown_seconds if error_class == "usage_limit_reached" else None
            ),
        )
    plan = _apply_zen_account_cooldown_scope(
        apply_cohere_monthly_cooldown_horizon(
            _apply_cohere_credential_cooldown_scope(
                resolve_cooldown_publication_fn(
                    request=request,
                    candidate=candidate,
                    lane_key=selection.get("lane_key"),
                    selected_cooldown_key=selection["cooldown_key"],
                    cooldown_seconds=cooldown_seconds,
                    error_class=error_class,
                    grok_account_quota_exhausted=grok_account_quota_exhausted,
                    kimi_failure_metadata=kimi_failure_metadata,
                    codex_failure_evidence_alias=codex_failure_evidence_alias,
                ),
                candidate=candidate,
                scope=_recall_cohere_cooldown_scope(exc),
                cooldown_seconds=cooldown_seconds,
                credential_sentinel=read_cohere_attempt_credential_sentinel(
                    exc,
                    request,
                ),
            ),
            exc,
        ),
        request=request,
        candidate=candidate,
        exc=exc,
    )
    if getattr(plan, "applied_scope", "none") != "none":
        attempt_record["cooldown_seconds"] = round(
            float(getattr(plan, "duration_seconds", 0.0)),
            3,
        )
        attempt_record["cooldown_scope"] = getattr(
            plan,
            "applied_scope",
            "none",
        )
    return plan
