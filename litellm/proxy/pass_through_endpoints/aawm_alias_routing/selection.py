"""Candidate selection, state construction, availability shaping, and selection errors.

Wave 5B extraction from ``llm_passthrough_endpoints.py``.  Behavior-preserving
relocation only; no logic changes.

Dependencies on the god module are injected via :func:`configure_selection_runtime`.
Direct imports from sibling Wave 4/5A modules (``lane_keys``, ``snapshot_select``,
``openrouter_quota``, ``policy``) are used where those modules own the symbols.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import AbstractSet, Any, Awaitable, Callable, Optional, Sequence

from collections.abc import Mapping  # host binding for installed selection helpers

from fastapi import HTTPException, Request

from litellm._logging import verbose_proxy_logger
from litellm.llms.kimi_code.metadata_gate import KimiMetadataGate
from litellm.llms.kimi_code.quota_identity import KimiQuotaTable
from litellm.llms.kimi_code.request_path import (
    kimi_metadata_skip_reason,
    kimi_quota_skip,
)
from litellm.llms.alibaba_token_plan.chat.transformation import (
    ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE
    as _ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE,
    alibaba_token_plan_account_quota_cooldown_key,
    resolve_alibaba_token_plan_subscription_identity,
    subscription_identity_for_candidate,
)
from litellm.secret_managers.codex_oauth_inventory import CodexOAuthInventory
from litellm.utils import get_model_info

from . import admission as _admission
from . import cooldown_state as _cooldown_state
from . import codex_quota_balance as _codex_quota_balance
from .cooldown_state import _attach_aawm_alias_routing_state_sources
from .lane_keys import (
    cohere_credential_lane_cooldown_key,
    openrouter_account_lane_cooldown_key,
    openrouter_credit_lane_cooldown_key,
    resolve_cohere_credential_lane_sentinel,
    resolve_openrouter_credential_lane_key,
    resolve_selected_zen_account_sentinel,
    zen_account_cooldown_key,
    _codex_auto_agent_candidate_key,
    _resolve_anthropic_auto_agent_native_cooldown_lane_key,
    _resolve_codex_auto_agent_openai_cooldown_lane_key,
    _resolve_codex_auto_agent_xai_lane_key,
)
from .openrouter_quota import _apply_openrouter_durable_quota_candidate_cooldown
from .policy import (
    ANTHROPIC_AUTO_AGENT_NATIVE_PROVIDER as _ANTHROPIC_AUTO_AGENT_NATIVE_PROVIDER,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY as _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_LANE_KEY as _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_LANE_KEY,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER as _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
    CODEX_AUTO_AGENT_COHERE_LANE_KEY as _CODEX_AUTO_AGENT_COHERE_LANE_KEY,
    CODEX_AUTO_AGENT_COHERE_PROVIDER as _CODEX_AUTO_AGENT_COHERE_PROVIDER,
    CODEX_AUTO_AGENT_NOUS_LANE_KEY as _CODEX_AUTO_AGENT_NOUS_LANE_KEY,
    CODEX_AUTO_AGENT_NOUS_PROVIDER as _CODEX_AUTO_AGENT_NOUS_PROVIDER,
    CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY as _CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY,
    CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER as _CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER,
    CODEX_AUTO_AGENT_NVIDIA_LANE_KEY as _CODEX_AUTO_AGENT_NVIDIA_LANE_KEY,
    CODEX_AUTO_AGENT_NVIDIA_PROVIDER as _CODEX_AUTO_AGENT_NVIDIA_PROVIDER,
    CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY as _CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY,
    CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER as _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER,
    CODEX_AUTO_AGENT_NATIVE_PROVIDER as _CODEX_AUTO_AGENT_NATIVE_PROVIDER,
    CODEX_AUTO_AGENT_OPENCODE_LANE_KEY as _CODEX_AUTO_AGENT_OPENCODE_LANE_KEY,
    CODEX_AUTO_AGENT_OPENCODE_PROVIDER as _CODEX_AUTO_AGENT_OPENCODE_PROVIDER,
    CODEX_AUTO_AGENT_OPENCODE_GO_LANE_KEY as _CODEX_AUTO_AGENT_OPENCODE_GO_LANE_KEY,
    CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER as _CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER,
    CODEX_AUTO_AGENT_OPENROUTER_PROVIDER as _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER,
    CODEX_AUTO_AGENT_XAI_PROVIDER as _CODEX_AUTO_AGENT_XAI_PROVIDER,
)
from .request_metadata import _normalize_tui_family
from .snapshot_select import (
    _build_snapshot_selection_receipt,
    _commit_round_robin_selection,
    _lookup_active_snapshot_canonical_alias,
    _resolve_aawm_alias_selection_enumeration,
    _select_snapshot_candidates,
)
from .state import alias_routing_state

_aawm_selection = sys.modules[__name__]


def _extract_single_encrypted_reasoning_item(request_body: Mapping[str, Any]) -> str | None:
    """Return the sole opaque reasoning item, preserving surrounding messages."""
    if request_body.get("previous_response_id"):
        return None
    items = request_body.get("input")
    if not isinstance(items, list):
        return None
    reasoning = [
        item
        for item in items
        if isinstance(item, Mapping) and item.get("type") == "reasoning"
    ]
    if len(reasoning) != 1:
        return None
    encrypted = reasoning[0].get("encrypted_content")
    return encrypted if isinstance(encrypted, str) and encrypted else None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Injected runtime seams (god-module / cooldown_state.py dependencies)
# ---------------------------------------------------------------------------
_get_codex_active_cooldown_state: Optional[Callable[[str], Awaitable[tuple[float, str]]]] = None
_get_anthropic_active_cooldown_state: Optional[Callable[[str], Awaitable[tuple[float, str]]]] = None
_get_anthropic_merged_codex_openai_cooldown_state: Optional[Callable[[str], Awaitable[tuple[float, str]]]] = None
_set_codex_cooldown: Optional[Callable[[str, float], Awaitable[object]]] = None
_set_anthropic_cooldown: Optional[Callable[[str, float], Awaitable[object]]] = None
_get_codex_session_affinity: Optional[Callable[[Optional[str]], Awaitable[Optional[dict[str, Any]]]]] = None
_get_anthropic_session_affinity: Optional[Callable[[Optional[str]], Awaitable[Optional[dict[str, Any]]]]] = None
_get_openrouter_adapter_active_cooldown_seconds: Optional[Callable[[Optional[str]], Awaitable[float]]] = None
_extract_client_product_label: Optional[Callable[[Request, dict[str, Any]], Optional[str]]] = None
_resolve_codex_session_key: Optional[Callable[..., Optional[str]]] = None
_resolve_anthropic_session_key: Optional[Callable[..., Optional[str]]] = None
_has_continuation_state: Optional[Callable[[Any], bool]] = None
_has_account_bound_state: Optional[Callable[[Any], bool]] = None
_is_grok_account_quota_candidate: Optional[Callable[[Optional[dict[str, Any]]], bool]] = None
_get_grok_account_quota_lane_cooldown_key: Optional[Callable[[Any, Optional[str]], Optional[str]]] = None
_is_kimi_code_candidate: Optional[Callable[[Optional[dict[str, Any]]], bool]] = None
_get_kimi_managed_account_cooldown_key: Optional[Callable[[], str]] = None
_kimi_metadata_gate: Optional[KimiMetadataGate] = None
_kimi_quota_table: Optional[KimiQuotaTable] = None
_kimi_request_gate_hosts: list[dict] = []
_get_codex_quota_observation_pool: Optional[Callable[[], Awaitable[Any]]] = None
_get_codex_quota_observation_environment: Optional[Callable[[], Optional[str]]] = None

_CODEX_OAUTH_QUOTA_CACHE_TTL_SECONDS = 30.0
_CODEX_OAUTH_QUOTA_FAILURE_RETRY_SECONDS = 5.0
_CODEX_OAUTH_QUOTA_LOOKUP_TIMEOUT_SECONDS = 0.5
_CODEX_OAUTH_QUOTA_VALIDITY_DEFAULT_SECONDS = 600.0
_CODEX_OAUTH_QUOTA_VALIDITY_ENV = "AAWM_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS"
_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_DEFAULT_PCT = 10.0
_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_ENV = "AAWM_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_PCT"
_CODEX_OAUTH_QUOTA_CLIENT = "codex"
_CODEX_OAUTH_QUOTA_SOURCE = "codex_quota_poll"
_CODEX_OAUTH_QUOTA_SHARED_SCOPE = "shared"
_CODEX_OAUTH_QUOTA_FAMILY_OVERALL = "overall"
_CODEX_OAUTH_QUOTA_FAMILY_SPARK = "spark"
_SHARED_ACCOUNT_QUOTA_CACHE_TTL_SECONDS = 30.0
_SHARED_ACCOUNT_QUOTA_FAILURE_RETRY_SECONDS = 5.0
_SHARED_ACCOUNT_QUOTA_LOOKUP_TIMEOUT_SECONDS = 0.5
_ALIBABA_TOKEN_PLAN_QUOTA_CLIENT = "qwen-cloud-console"
_ALIBABA_TOKEN_PLAN_QUOTA_SOURCE = "alibaba_token_plan_usage"
_ALIBABA_TOKEN_PLAN_QUOTA_PARSER_VERSION = "alibaba_token_plan_usage_v3"
_ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS = frozenset({"5h", "7d", "monthly"})
_ALIBABA_TOKEN_PLAN_QUOTA_TYPE = "credits"
_ALIBABA_TOKEN_PLAN_QUOTA_UNIT = "credits"
_ALIBABA_TOKEN_PLAN_QUOTA_CACHE_TTL_SECONDS = _SHARED_ACCOUNT_QUOTA_CACHE_TTL_SECONDS
_ALIBABA_TOKEN_PLAN_QUOTA_FAILURE_RETRY_SECONDS = _SHARED_ACCOUNT_QUOTA_FAILURE_RETRY_SECONDS
_ALIBABA_TOKEN_PLAN_QUOTA_LOOKUP_TIMEOUT_SECONDS = _SHARED_ACCOUNT_QUOTA_LOOKUP_TIMEOUT_SECONDS
_ZAI_CODING_PLAN_QUOTA_CLIENT = "zai-coding-plan"
_ZAI_CODING_PLAN_QUOTA_SOURCE = "zai_coding_plan_quota_poll"
_ZAI_CODING_PLAN_QUOTA_TYPES = frozenset({"credits", "percent", "count"})
_ZAI_CODING_PLAN_QUOTA_WINDOWS = frozenset({"5h", "7d"})
_ZAI_CODING_PLAN_QUOTA_MAX_AGE_SECONDS = 900.0
_ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE = "customerId_sha256"
_CODEX_OAUTH_QUOTA_CURRENT_ROWS_SQL = """
-- Codex OAuth quota is account-global; runtime environment is provenance only.
SELECT DISTINCT ON (
    account_hash,
    COALESCE(model, ''),
    quota_key
)
    observed_at,
    provider,
    model,
    account_hash,
    quota_key,
    quota_period,
    quota_type,
    expected_reset_at,
    remaining_pct,
    raw_provider_fields,
    evidence,
    NULLIF(BTRIM(evidence->>'environment'), '') AS environment,
    source
FROM public.rate_limit_observations
WHERE provider = $1
  AND client = $2
  AND source = $3
  AND account_hash = ANY($4::text[])
ORDER BY
    account_hash,
    COALESCE(model, ''),
    quota_key,
    observed_at DESC,
    id DESC
"""

_SHARED_ACCOUNT_QUOTA_CURRENT_ROWS_SQL = """
SELECT DISTINCT ON (
    NULLIF(BTRIM(evidence->>'environment'), ''),
    account_hash,
    COALESCE(model, ''),
    quota_key
)
    observed_at,
    provider,
    client,
    model,
    account_hash,
    quota_key,
    quota_period,
    quota_type,
    expected_reset_at,
    remaining_pct,
    quota_limit,
    quota_remaining,
    raw_provider_fields,
    evidence,
    NULLIF(BTRIM(evidence->>'environment'), '') AS environment,
    source
FROM public.rate_limit_observations
WHERE provider = $1
  AND client = $2
  AND source = $3
  AND NULLIF(BTRIM(evidence->>'environment'), '') = $4
ORDER BY
    NULLIF(BTRIM(evidence->>'environment'), ''),
    account_hash,
    COALESCE(model, ''),
    quota_key,
    observed_at DESC,
    id DESC
"""


_ALIBABA_TOKEN_PLAN_QUOTA_CURRENT_ROWS_SQL = _SHARED_ACCOUNT_QUOTA_CURRENT_ROWS_SQL

# Newest semantically complete Coding Plan generation, not the latest row of
# each quota_key. Database: aawm_tristore. Hot rows stay bounded by
# public.aawm_archive_rate_limit_observations_daily
# (scripts/apply_rate_limit_observation_retention_2026_09_02.sql), indexed by
# rate_limit_observations_retention_observed_at_id_idx on (observed_at, id).
_ZAI_CODING_PLAN_NEWEST_COMPLETE_GENERATION_SQL = """
WITH newest_complete_generation AS (
    SELECT account_hash, evidence->>'generation_id' AS generation_id
    FROM (
        SELECT
            account_hash,
            evidence->>'generation_id' AS generation_id,
            max(observed_at) AS newest_observed_at,
            row_number() OVER (
                PARTITION BY account_hash
                ORDER BY max(observed_at) DESC, evidence->>'generation_id' DESC
            ) AS generation_rank
        FROM public.rate_limit_observations
        WHERE provider = $1
          AND client = $2
          AND source = $3
          AND NULLIF(BTRIM(evidence->>'environment'), '') = $4
          AND evidence->>'generation_complete' = 'true'
          AND NULLIF(BTRIM(evidence->>'generation_id'), '') IS NOT NULL
        GROUP BY account_hash, evidence->>'generation_id'
    ) AS ranked_generations
    WHERE generation_rank = 1
)
SELECT
    observations.observed_at,
    observations.provider,
    observations.client,
    observations.model,
    observations.account_hash,
    observations.quota_key,
    observations.quota_period,
    observations.quota_type,
    observations.expected_reset_at,
    observations.remaining_pct,
    observations.quota_limit,
    observations.quota_remaining,
    observations.raw_provider_fields,
    observations.evidence,
    NULLIF(BTRIM(observations.evidence->>'environment'), '') AS environment,
    observations.source
FROM public.rate_limit_observations AS observations
JOIN newest_complete_generation
  ON observations.account_hash = newest_complete_generation.account_hash
 AND observations.evidence->>'generation_id' = newest_complete_generation.generation_id
WHERE observations.provider = $1
  AND observations.client = $2
  AND observations.source = $3
  AND NULLIF(BTRIM(observations.evidence->>'environment'), '') = $4
  AND observations.evidence->>'generation_complete' = 'true'
ORDER BY observations.observed_at DESC, observations.quota_key ASC
"""


def configure_selection_runtime(
    *,
    get_codex_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
    get_anthropic_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
    get_anthropic_merged_codex_openai_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
    set_codex_cooldown: Callable[[str, float], Awaitable[object]],
    set_anthropic_cooldown: Callable[[str, float], Awaitable[object]],
    get_codex_session_affinity: Callable[[Optional[str]], Awaitable[Optional[dict[str, Any]]]],
    get_anthropic_session_affinity: Callable[[Optional[str]], Awaitable[Optional[dict[str, Any]]]],
    get_openrouter_adapter_active_cooldown_seconds: Callable[[Optional[str]], Awaitable[float]],
    extract_client_product_label: Callable[[Request, dict[str, Any]], Optional[str]],
    resolve_codex_session_key: Callable[..., Optional[str]],
    resolve_anthropic_session_key: Callable[..., Optional[str]],
    has_continuation_state: Callable[[Any], bool],
    has_account_bound_state: Optional[Callable[[Any], bool]] = None,
    is_grok_account_quota_candidate: Callable[[Optional[dict[str, Any]]], bool],
    get_grok_account_quota_lane_cooldown_key: Callable[[Any, Optional[str]], Optional[str]],
    is_kimi_code_candidate: Callable[[Optional[dict[str, Any]]], bool],
    get_kimi_managed_account_cooldown_key: Callable[[], str],
    get_codex_quota_observation_pool: Optional[Callable[[], Awaitable[Any]]] = None,
    get_codex_quota_observation_environment: Optional[Callable[[], Optional[str]]] = None,
) -> None:
    """Bind god-module / cooldown_state.py owned dependencies."""
    global _get_codex_active_cooldown_state
    _get_codex_active_cooldown_state = get_codex_active_cooldown_state
    global _get_anthropic_active_cooldown_state
    _get_anthropic_active_cooldown_state = get_anthropic_active_cooldown_state
    global _get_anthropic_merged_codex_openai_cooldown_state
    _get_anthropic_merged_codex_openai_cooldown_state = get_anthropic_merged_codex_openai_cooldown_state
    global _set_codex_cooldown
    _set_codex_cooldown = set_codex_cooldown
    global _set_anthropic_cooldown
    _set_anthropic_cooldown = set_anthropic_cooldown
    global _get_codex_session_affinity
    _get_codex_session_affinity = get_codex_session_affinity
    global _get_anthropic_session_affinity
    _get_anthropic_session_affinity = get_anthropic_session_affinity
    global _get_openrouter_adapter_active_cooldown_seconds
    _get_openrouter_adapter_active_cooldown_seconds = get_openrouter_adapter_active_cooldown_seconds
    global _extract_client_product_label
    _extract_client_product_label = extract_client_product_label
    global _resolve_codex_session_key
    _resolve_codex_session_key = resolve_codex_session_key
    global _resolve_anthropic_session_key
    _resolve_anthropic_session_key = resolve_anthropic_session_key
    global _has_continuation_state
    _has_continuation_state = has_continuation_state
    global _has_account_bound_state
    _has_account_bound_state = has_account_bound_state
    global _is_grok_account_quota_candidate
    _is_grok_account_quota_candidate = is_grok_account_quota_candidate
    global _get_grok_account_quota_lane_cooldown_key
    _get_grok_account_quota_lane_cooldown_key = get_grok_account_quota_lane_cooldown_key
    global _is_kimi_code_candidate
    _is_kimi_code_candidate = is_kimi_code_candidate
    global _get_kimi_managed_account_cooldown_key
    _get_kimi_managed_account_cooldown_key = get_kimi_managed_account_cooldown_key
    global _get_codex_quota_observation_pool
    _get_codex_quota_observation_pool = get_codex_quota_observation_pool
    global _get_codex_quota_observation_environment
    _get_codex_quota_observation_environment = get_codex_quota_observation_environment



# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _auto_agent_alias_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_codex_request_redispatch_ordinal(
    request_body: dict[str, Any],
) -> Optional[int]:
    metadata = request_body.get("litellm_metadata")
    for candidate in (
        metadata if isinstance(metadata, dict) else None,
        request_body,
    ):
        if not isinstance(candidate, dict):
            continue
        for field in (
            "redispatch_ordinal",
            "agent_redispatch_ordinal",
            "dispatch_ordinal",
            "aawm_redispatch_ordinal",
        ):
            value = candidate.get(field)
            if isinstance(value, bool):
                continue
            float_value = _auto_agent_alias_float(value)
            if float_value is None or float_value <= 0:
                continue
            if not math.isfinite(float_value):
                continue
            int_value = int(float_value)
            if int_value <= 0:
                continue
            if float(int_value) != float_value:
                continue
            return int_value
    return None


def _resolve_codex_request_mode_and_ordinal(
    *,
    has_continuation_state: bool,
    request_body: dict[str, Any],
    server_validated_replay: bool = False,
) -> tuple[str, Optional[int]]:
    redispatch_ordinal = _extract_codex_request_redispatch_ordinal(request_body)
    # The ordinal is client-visible telemetry only. A fresh redispatch mode is
    # authorized solely by server-owned validation bound to the exact rebuilt
    # replay body.
    if server_validated_replay:
        return "fresh_redispatch", redispatch_ordinal
    if has_continuation_state:
        return "ordinary_continuation", None
    return "fresh", None


# ---------------------------------------------------------------------------
# Candidate public shaping
# ---------------------------------------------------------------------------


def _codex_auto_agent_candidate_public_shape(
    candidate: dict[str, Any],
    *,
    lane_key: Optional[str] = None,
    cooldown_seconds: Optional[float] = None,
    reason: Optional[str] = None,
    account_display: Optional[str] = None,
    include_account_identity: bool = True,
) -> dict[str, Any]:
    shaped: dict[str, Any] = {
        "provider": candidate["provider"],
        "model": candidate["model"],
        "route_family": candidate["route_family"],
        "selection_priority": candidate.get("selection_priority"),
    }
    if "last_resort" in candidate:
        shaped["last_resort"] = candidate["last_resort"]
    for field in (
        "resolved_alias",
        "cooldown_identity_tag",
        "selection_receipt",
    ):
        if candidate.get(field) is not None:
            shaped[field] = candidate[field]
    for source_field, public_field in (
        ("codex_oauth_account_label", "account_label"),
        ("codex_oauth_account_hash", "account_hash"),
        ("codex_oauth_lane_key", "account_lane"),
        ("codex_oauth_account_display", "account_display"),
        ("codex_oauth_account_priority", "account_priority"),
        ("codex_oauth_account_weight", "account_weight"),
        ("codex_oauth_credential_affinity", "credential_affinity"),
        ("codex_oauth_selection_strategy", "selection_strategy"),
        (
            "codex_oauth_inventory_generation",
            "codex_oauth_inventory_generation",
        ),
        ("xai_oauth_account_label", "account_label"),
        ("xai_oauth_account_hash", "account_hash"),
        ("xai_oauth_lane_key", "account_lane"),
        ("xai_oauth_scope_identity", "account_scope"),
        ("xai_oauth_account_priority", "account_priority"),
        ("xai_oauth_credential_affinity", "credential_affinity"),
    ):
        if not include_account_identity and source_field in {
            "codex_oauth_account_label",
            "codex_oauth_account_hash",
            "codex_oauth_lane_key",
            "codex_oauth_account_display",
        }:
            continue
        value = candidate.get(source_field)
        if value is not None or (source_field == "codex_oauth_inventory_generation" and source_field in candidate):
            shaped[public_field] = value
    if lane_key is not None and include_account_identity:
        shaped["lane_key"] = lane_key
    if cooldown_seconds is not None:
        shaped["cooldown_seconds"] = round(float(cooldown_seconds), 3)
    if reason is not None:
        shaped["reason"] = reason
    if account_display is not None and include_account_identity:
        shaped["account_display"] = account_display
    return shaped


def _attempt_has_provider_call(attempt: Mapping[str, Any]) -> bool:
    """Treat explicit no-I/O records as skips; preserve legacy missing flags."""
    if attempt.get("terminal_disposition") == "skipped":
        return False
    return attempt.get("attempted_provider_call") is not False


def _provider_attempt_count(attempts: Sequence[Any]) -> int:
    return sum(isinstance(attempt, Mapping) and _attempt_has_provider_call(attempt) for attempt in attempts)


def _provider_attempt_record_index(
    attempts: Sequence[Any],
    attempt_number: Any,
) -> Optional[int]:
    if isinstance(attempt_number, bool):
        return None
    try:
        target = int(attempt_number)
    except (TypeError, ValueError):
        return None
    if target < 1:
        return None
    provider_attempt_number = 0
    for raw_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping) or not _attempt_has_provider_call(attempt):
            continue
        provider_attempt_number += 1
        if provider_attempt_number == target:
            return raw_index
    return None


_AUTO_AGENT_ACCOUNT_IDENTITY_FIELDS = frozenset(
    {
        "account",
        "account_label",
        "account_hash",
        "account_lane",
        "account_display",
        "account_ref",
        "lane_key",
        "prior_account_hash",
        "attempted_account_hashes",
        "codex_oauth_account_label",
        "codex_oauth_account_hash",
        "codex_oauth_lane_key",
        "codex_oauth_account_display",
        "codex_auto_agent_selected_account_label",
        "codex_auto_agent_selected_account_hash",
        "codex_auto_agent_selected_account_lane",
        "codex_auto_agent_selected_account_display",
        "session_owner_account_lane",
    }
)


def _redact_auto_agent_account_identity(
    value: Any,
    *,
    redact_cooldown_keys: bool = False,
) -> Any:
    """Remove account identity from client-visible alias diagnostics."""
    excluded_fields = _AUTO_AGENT_ACCOUNT_IDENTITY_FIELDS
    if redact_cooldown_keys:
        excluded_fields = excluded_fields | {
            "cooldown_key",
            "logical_cooldown_key",
        }
    if isinstance(value, dict):
        return {
            key: _redact_auto_agent_account_identity(
                nested,
                redact_cooldown_keys=redact_cooldown_keys,
            )
            for key, nested in value.items()
            if key not in excluded_fields
        }
    if isinstance(value, list):
        return [
            _redact_auto_agent_account_identity(
                item,
                redact_cooldown_keys=redact_cooldown_keys,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _redact_auto_agent_account_identity(
                item,
                redact_cooldown_keys=redact_cooldown_keys,
            )
            for item in value
        )
    return value


def _codex_oauth_routing_candidate_fields(inventory: Any) -> dict[str, Any]:
    routing = inventory.routing
    return {
        "codex_oauth_credential_affinity": routing.credential_affinity,
        "codex_oauth_selection_strategy": routing.strategy,
    }


# ---------------------------------------------------------------------------
# Candidate availability
# ---------------------------------------------------------------------------


def _is_auto_agent_candidate_state_available(state: dict[str, Any]) -> bool:
    return state["cooldown_seconds"] <= 0 and state.get("skip_reason") is None


def _cohere_observation_exhausted(
    observation: Mapping[str, Any],
    *,
    period: str,
    rpm_limit: Optional[float] = None,
) -> bool:
    if period == "rpm" and rpm_limit is None:
        return False
    used_names = (
        ("quota_used", "monthly_used", "used_monthly", "used")
        if period == "monthly"
        else ("quota_used", "rpm_used", "rolling_minute_used", "used")
    )
    used = next(
        (
            float(value)
            for name in used_names
            if (value := observation.get(name)) is not None and not isinstance(value, bool) and _is_finite_number(value)
        ),
        None,
    )
    if used is None:
        return False
    if period == "monthly":
        return used >= 1000
    return used >= float(rpm_limit)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _cohere_local_quota_exhausted(
    candidate: Mapping[str, Any],
    *,
    state_manager: Any = alias_routing_state,
    now_epoch: Optional[float] = None,
) -> tuple[bool, Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    if (
        str(candidate.get("provider") or "").strip().lower() != "cohere"
        or str(candidate.get("lane_key") or "").strip() != "cohere_native"
    ):
        return False, None, None
    model = str(candidate.get("model") or "").strip()
    monthly = state_manager.resolve_cohere_monthly_observation(now_epoch=now_epoch)
    if _cohere_observation_exhausted(monthly or {}, period="monthly"):
        return True, monthly, None
    try:
        model_info = get_model_info(
            model=model,
            custom_llm_provider="cohere",
        )
    except Exception:
        model_info = None
    rpm = model_info.get("rpm") if isinstance(model_info, Mapping) else None
    if not _is_finite_number(rpm) or float(rpm) <= 0:
        return False, monthly, None
    rpm_observation = state_manager.resolve_cohere_rpm_observation(
        model=model,
        now_epoch=now_epoch,
    )
    return (
        _cohere_observation_exhausted(
            rpm_observation or {},
            period="rpm",
            rpm_limit=float(rpm),
        ),
        monthly,
        rpm_observation,
    )


def _apply_cohere_local_quota_state(
    state: dict[str, Any],
    *,
    now_epoch: Optional[float] = None,
) -> dict[str, Any]:
    candidate = state.get("candidate")
    if not isinstance(candidate, Mapping):
        return state
    candidate_with_lane = {**candidate, "lane_key": state.get("lane_key")}
    exhausted, monthly, rpm = _cohere_local_quota_exhausted(
        candidate_with_lane,
        now_epoch=now_epoch,
    )
    for period, observation in (("monthly", monthly), ("rpm", rpm)):
        if observation is not None:
            state.setdefault("cohere_quota_observations", {})[period] = observation
    if exhausted and state.get("skip_reason") is None:
        state["skip_reason"] = "quota_exhausted"
        state["cooldown_state_source"] = "cohere_local_quota"
    return state


def _build_auto_agent_skipped_candidates_from_states(
    states: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    skipped: list[dict[str, Any]] = []
    for state in states:
        if _is_auto_agent_candidate_state_available(state):
            continue
        shaped = _codex_auto_agent_candidate_public_shape(
            state["candidate"],
            lane_key=state["lane_key"],
            cooldown_seconds=(state["cooldown_seconds"] if state["cooldown_seconds"] > 0 else None),
            reason=state.get("skip_reason") or "cooldown",
        )
        for field in (
            "cooldown_key",
            "cooldown_state_source",
            "cooldown_scope",
            "failure_phase",
            "attempted_provider_call",
            "provider_returned",
            "upstream_status_code",
            "error_status_code",
            "error_code",
            "error_type",
            "auth_status",
            "quota_remaining_pct",
            "quota_snapshot_age_seconds",
            "quota_windows",
            "candidate_semantic_ineligibility_reason",
            "candidate_semantic_ineligibility_state_source",
            "candidate_semantic_ineligibility_remaining_seconds",
        ):
            if field in state:
                shaped[field] = state[field]
        skipped.append(shaped)
    return skipped


def _build_auto_agent_terminal_candidate_inventory(  # noqa: PLR0915
    *,
    request: Request,
    alias_model: str,
    ingress: str,
    attempts: Optional[list[dict[str, Any]]] = None,
    skipped_candidates: Optional[list[dict[str, Any]]] = None,
    traversal_budget_exhausted: bool = False,
) -> list[dict[str, Any]]:
    """Account for every compiled candidate in one terminal inventory."""

    normalized_attempts = [attempt for attempt in attempts or [] if isinstance(attempt, dict)]
    stored_skipped = getattr(
        request.state,
        "aawm_alias_terminal_skipped_candidates",
        None,
    )

    def _separate_skipped_projection_rows(
        candidate_rows: Optional[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Remove only rows proven to project the request-local skip snapshot."""

        if not isinstance(candidate_rows, list):
            return []
        if not isinstance(stored_skipped, list):
            return [candidate for candidate in candidate_rows if isinstance(candidate, dict)]
        stored_projection = _redact_auto_agent_account_identity(
            stored_skipped,
            redact_cooldown_keys=True,
        )
        consumed_projection_indexes: set[int] = set()
        separate_rows: list[dict[str, Any]] = []
        for candidate in candidate_rows:
            if not isinstance(candidate, dict):
                continue
            projection_index = next(
                (
                    index
                    for index, projected in enumerate(stored_projection)
                    if index not in consumed_projection_indexes and projected == candidate
                ),
                None,
            )
            if projection_index is None:
                separate_rows.append(candidate)
            else:
                consumed_projection_indexes.add(projection_index)
        return separate_rows

    def _identity(candidate: Mapping[str, Any]) -> tuple[str, str, str]:
        return (
            str(candidate.get("provider") or ""),
            str(candidate.get("model") or ""),
            str(candidate.get("route_family") or ""),
        )

    def _first_identity_value(
        candidate: Mapping[str, Any],
        *fields: str,
    ) -> str:
        for field in fields:
            value = str(candidate.get(field) or "").strip()
            if value:
                return value
        return ""

    def _identity_value(
        candidate: Mapping[str, Any],
        field: str,
    ) -> tuple[str, Any]:
        if field not in candidate or candidate[field] is None:
            return ("missing", None)
        value = candidate[field]
        if isinstance(value, str):
            value = value.strip()
        return ("present", value)

    def _occurrence_discriminator(
        candidate: Mapping[str, Any],
    ) -> tuple[Any, ...]:
        """Identify one compiled route occurrence without account state.

        Provider/model/route are not sufficient: nested aliases can promote
        the same route at a different priority or across the last-resort
        boundary. The owning alias and cooldown identity distinguish
        otherwise identical compiled occurrences. Priority presence is
        explicit so a configured ``0`` is not collapsed into a missing value.
        These fields are retained on captured attempt/skip records.
        """

        return (
            *_identity(candidate),
            _identity_value(candidate, "selection_priority"),
            _identity_value(candidate, "last_resort"),
            _first_identity_value(candidate, "resolved_alias"),
            _first_identity_value(candidate, "cooldown_identity_tag"),
        )

    def _capture_identity(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        """Identify one route occurrence plus its account/lane/cooldown."""

        return (
            _occurrence_discriminator(candidate),
            _first_identity_value(
                candidate,
                "account_hash",
                "codex_oauth_account_hash",
                "xai_oauth_account_hash",
            ),
            _first_identity_value(
                candidate,
                "account_lane",
                "codex_oauth_lane_key",
                "xai_oauth_lane_key",
            ),
            _first_identity_value(candidate, "lane_key"),
            _first_identity_value(
                candidate,
                "cooldown_key",
                "logical_cooldown_key",
            ),
            _first_identity_value(candidate, "cooldown_scope"),
        )

    def _skip_identity(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            *_capture_identity(candidate),
            _first_identity_value(candidate, "skip_reason", "reason") or "unavailable",
            _first_identity_value(
                candidate,
                "candidate_semantic_ineligibility_reason",
            ),
        )

    normalized_skipped: list[dict[str, Any]] = []
    normalized_skipped_by_identity: dict[tuple[Any, ...], dict[str, Any]] = {}
    skipped_sources: list[list[dict[str, Any]]] = []
    if isinstance(stored_skipped, list):
        skipped_sources.append(stored_skipped)
    separate_skipped_rows = _separate_skipped_projection_rows(skipped_candidates)
    if separate_skipped_rows:
        skipped_sources.append(separate_skipped_rows)
    for source in skipped_sources:
        for candidate in source:
            if not isinstance(candidate, dict):
                continue
            occurrence_identity = _skip_identity(candidate)
            existing = normalized_skipped_by_identity.get(occurrence_identity)
            if existing is None:
                normalized_skipped_by_identity[occurrence_identity] = candidate
                normalized_skipped.append(candidate)
                continue
            for field, value in candidate.items():
                if existing.get(field) is None and value is not None:
                    existing[field] = value

    compiled_candidates = list(
        _resolve_aawm_alias_selection_enumeration(
            request,
            alias_model,
            ingress=ingress,
        ).candidates
    )
    # Captured records are authoritative for an occurrence.  Group provider
    # attempts by exact account/lane/cooldown identity so failover records do
    # not overwrite one another, while preserving the provider-attempt count
    # within each captured occurrence.
    provider_attempt_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    terminal_skip_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for attempt_index, attempt in enumerate(normalized_attempts):
        if attempt.get("terminal_disposition") == "skipped":
            group_identity = _skip_identity(attempt)
            groups = terminal_skip_groups
        else:
            group_identity = _capture_identity(attempt)
            groups = provider_attempt_groups
        group = groups.get(group_identity)
        if group is None:
            group = {
                "occurrence": _occurrence_discriminator(attempt),
                "first_index": attempt_index,
                "records": [],
            }
            groups[group_identity] = group
        group["records"].append(attempt)

    skip_metadata_fields = (
        "account_label",
        "account_hash",
        "account_lane",
        "account_display",
        "account_priority",
        "account_weight",
        "credential_affinity",
        "selection_strategy",
        "codex_oauth_inventory_generation",
        "lane_key",
        "cooldown_key",
        "cooldown_seconds",
        "cooldown_state_source",
        "cooldown_scope",
        "failure_phase",
        "provider_returned",
        "upstream_status_code",
        "error_status_code",
        "error_code",
        "error_type",
        "auth_status",
        "quota_remaining_pct",
        "quota_snapshot_age_seconds",
        "quota_windows",
        "candidate_semantic_ineligibility_reason",
        "candidate_semantic_ineligibility_state_source",
        "candidate_semantic_ineligibility_remaining_seconds",
        "skip_reason",
        "provider_attempt_budget_refunded",
        "logical_cooldown_key",
        "selection_reason",
        "status",
        "error_class",
        "source_error",
        "error_tokens",
        "retry_after_seconds",
        "attempted_provider_call",
        "provider_returned",
        "terminal_disposition",
        "origin",
        "outcome",
        "attempt_count",
        "quota_balancing",
        "selection_diagnostics",
        "subattempts",
        "subattempt_count",
        "logical_provider_send_count",
        "hidden_logical_retry_count",
        "provider_call_count",
        "aggregate_usage",
        "aggregate_usage_status",
        "aggregate_usage_subtotal",
        "ciphertext_repair_blocked",
        "ciphertext_repair_retry_eligible",
        "downstream_response_committed",
    )

    def _apply_skip_overlay(
        shaped: dict[str, Any],
        skipped: Mapping[str, Any],
    ) -> dict[str, Any]:
        for field in skip_metadata_fields:
            if field in skipped:
                shaped[field] = skipped[field]
        shaped["terminal_disposition"] = "skipped"
        shaped["attempted_provider_call"] = False
        shaped["reason"] = skipped.get("skip_reason") or skipped.get("reason") or "unavailable"
        return shaped

    def _shape_captured_attempt(
        attempt: Mapping[str, Any],
    ) -> dict[str, Any]:
        shaped = _codex_auto_agent_candidate_public_shape(dict(attempt))
        if "last_resort" in attempt:
            shaped["last_resort"] = attempt["last_resort"]
        else:
            shaped.pop("last_resort", None)
        if attempt.get("reasoning_effort") is not None:
            shaped["reasoning_effort"] = attempt["reasoning_effort"]
        for field in skip_metadata_fields:
            if field in attempt:
                shaped[field] = attempt[field]
        return shaped

    def _render_provider_attempt_group(
        group: Mapping[str, Any],
    ) -> dict[str, Any]:
        records = group["records"]
        last_attempt = records[-1]
        shaped = _shape_captured_attempt(last_attempt)
        shaped.update(
            {
                "terminal_disposition": "attempted",
                "attempt_count": _provider_attempt_count(records),
                "outcome": (last_attempt.get("status") or last_attempt.get("error_class") or "attempted"),
            }
        )
        continue_reason = last_attempt.get("error_class")
        if continue_reason is not None:
            shaped["reason"] = continue_reason
        return shaped

    def _render_terminal_skip_group(
        group: Mapping[str, Any],
    ) -> dict[str, Any]:
        shaped = _shape_captured_attempt(group["records"][-1])
        return _apply_skip_overlay(shaped, group["records"][-1])

    captured_groups: list[dict[str, Any]] = [
        *provider_attempt_groups.values(),
        *terminal_skip_groups.values(),
    ]
    terminal_skip_identities = set(terminal_skip_groups)
    for skipped_index, skipped_candidate in enumerate(normalized_skipped):
        occurrence_identity = _skip_identity(skipped_candidate)
        if occurrence_identity in terminal_skip_identities:
            continue
        captured_groups.append(
            {
                "occurrence": _occurrence_discriminator(skipped_candidate),
                "first_index": len(normalized_attempts) + skipped_index,
                "records": [skipped_candidate],
                "kind": "skipped_candidate",
            }
        )
    for group in provider_attempt_groups.values():
        group["kind"] = "provider_attempt"
    for group in terminal_skip_groups.values():
        group["kind"] = "terminal_skip"
    captured_groups.sort(key=lambda group: int(group["first_index"]))
    captured_groups_by_occurrence: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for group in captured_groups:
        captured_groups_by_occurrence.setdefault(group["occurrence"], []).append(group)

    consumed_group_ids: set[int] = set()
    inventory: list[dict[str, Any]] = []
    for candidate in compiled_candidates:
        occurrence = _occurrence_discriminator(candidate)
        captured_for_occurrence = captured_groups_by_occurrence.get(occurrence)
        if captured_for_occurrence:
            for group in captured_for_occurrence:
                group_id = id(group)
                if group_id in consumed_group_ids:
                    continue
                consumed_group_ids.add(group_id)
                if group["kind"] == "provider_attempt":
                    inventory.append(_render_provider_attempt_group(group))
                elif group["kind"] == "terminal_skip":
                    inventory.append(_render_terminal_skip_group(group))
                else:
                    inventory.append(
                        _apply_skip_overlay(
                            _shape_captured_attempt(group["records"][-1]),
                            group["records"][-1],
                        )
                    )
            continue
        shaped = _codex_auto_agent_candidate_public_shape(candidate)
        if candidate.get("reasoning_effort") is not None:
            shaped["reasoning_effort"] = candidate["reasoning_effort"]
        shaped["terminal_disposition"] = "skipped"
        shaped["attempted_provider_call"] = False
        shaped["reason"] = "traversal_budget_exhausted" if traversal_budget_exhausted else "not_reached_before_terminal"
        inventory.append(shaped)

    for group in captured_groups:
        if id(group) in consumed_group_ids:
            continue
        consumed_group_ids.add(id(group))
        if group["kind"] == "provider_attempt":
            inventory.append(_render_provider_attempt_group(group))
        elif group["kind"] == "terminal_skip":
            inventory.append(_render_terminal_skip_group(group))
        else:
            inventory.append(
                _apply_skip_overlay(
                    _shape_captured_attempt(group["records"][-1]),
                    group["records"][-1],
                )
            )
    return inventory


# ---------------------------------------------------------------------------
# Request-local cooldown / exclusion helpers
# ---------------------------------------------------------------------------


def _get_codex_auto_agent_request_local_cooldown_key(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
) -> str:
    return _codex_auto_agent_candidate_key(
        candidate,
        lane_key or "__default__",
        cooldown_identity_tag=candidate.get("cooldown_identity_tag"),
    )


def _get_codex_auto_agent_request_local_cooldown_state(
    request: Request,
) -> dict[str, float]:
    state = getattr(request.state, "aawm_alias_request_local_cooldown_until", None)
    if isinstance(state, dict):
        return state
    state = {}
    setattr(request.state, "aawm_alias_request_local_cooldown_until", state)
    return state


def _get_codex_auto_agent_request_local_cooldown_seconds(
    request: Request,
    *,
    cooldown_key: str,
) -> float:
    until = _get_codex_auto_agent_request_local_cooldown_state(request).get(
        cooldown_key,
        0.0,
    )
    remaining = max(0.0, until - time.monotonic())
    if remaining <= 0:
        _get_codex_auto_agent_request_local_cooldown_state(request).pop(
            cooldown_key,
            None,
        )
        return 0.0
    return remaining


def _peek_codex_auto_agent_request_local_cooldown_seconds(
    request: Request,
    *,
    cooldown_key: str,
) -> float:
    state = getattr(request.state, "aawm_alias_request_local_cooldown_until", None)
    if not isinstance(state, dict):
        return 0.0
    until = state.get(cooldown_key, 0.0)
    return max(0.0, until - time.monotonic())


def _set_codex_auto_agent_request_local_cooldown(
    request: Request,
    *,
    cooldown_key: str,
    cooldown_seconds: float,
) -> None:
    ttl_seconds = max(0.0, float(cooldown_seconds))
    if ttl_seconds <= 0:
        return
    until = time.monotonic() + ttl_seconds
    state = _get_codex_auto_agent_request_local_cooldown_state(request)
    current_until = state.get(cooldown_key, 0.0)
    if until > current_until:
        state[cooldown_key] = until


def _get_codex_auto_agent_request_local_excluded_keys(
    request: Request,
) -> set[str]:
    excluded = getattr(request.state, "aawm_alias_request_local_excluded_keys", None)
    if isinstance(excluded, set):
        return excluded
    excluded = set()
    setattr(request.state, "aawm_alias_request_local_excluded_keys", excluded)
    return excluded


def _peek_codex_auto_agent_request_local_excluded_keys(
    request: Request,
) -> AbstractSet[str]:
    excluded = getattr(request.state, "aawm_alias_request_local_excluded_keys", None)
    return excluded if isinstance(excluded, set) else frozenset()


def _codex_oauth_candidate_slot(
    candidate: dict[str, Any],
) -> Optional[str]:
    account_hash = candidate.get("codex_oauth_account_hash") or candidate.get("xai_oauth_account_hash")
    if not account_hash:
        return None
    base_slot = _codex_oauth_candidate_base_slot(candidate)
    if base_slot is None:
        return None
    return f"{base_slot}:{account_hash}"


def _codex_oauth_candidate_base_slot(
    candidate: dict[str, Any],
) -> Optional[str]:
    if not (candidate.get("codex_oauth_account_hash") or candidate.get("xai_oauth_account_hash")):
        return None
    return "{}:{}:{}:{}".format(
        candidate.get("provider") or "",
        candidate.get("model") or "",
        candidate.get("route_family") or "",
        candidate.get("config_epoch_tag") or "",
    )


def _get_codex_oauth_request_local_blocked_slots(
    request: Request,
) -> set[str]:
    blocked = getattr(
        request.state,
        "aawm_codex_oauth_request_local_blocked_slots",
        None,
    )
    if isinstance(blocked, set):
        return blocked
    blocked = set()
    setattr(
        request.state,
        "aawm_codex_oauth_request_local_blocked_slots",
        blocked,
    )
    return blocked


def _peek_codex_oauth_request_local_blocked_slots(
    request: Request,
) -> AbstractSet[str]:
    blocked = getattr(
        request.state,
        "aawm_codex_oauth_request_local_blocked_slots",
        None,
    )
    return blocked if isinstance(blocked, set) else frozenset()


def _block_codex_oauth_request_local_candidate_slot(
    request: Request,
    *,
    candidate: dict[str, Any],
) -> None:
    slot = _codex_oauth_candidate_slot(candidate)
    if slot is not None:
        _get_codex_oauth_request_local_blocked_slots(request).add(slot)


def _get_codex_oauth_request_local_failover_context(
    request: Request,
    *,
    candidate: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    context = getattr(
        request.state,
        "aawm_codex_oauth_request_local_failover_context",
        None,
    )
    if not isinstance(context, dict):
        return None
    context = dict(context)
    if candidate is not None:
        candidate_base_slot = _codex_oauth_candidate_base_slot(candidate)
        if context.get("base_slot") != candidate_base_slot:
            identity = context.get("candidate_identity")
            if not isinstance(identity, dict):
                return None
            for field in ("provider", "model", "route_family"):
                expected = str(identity.get(field) or "")
                actual = str(candidate.get(field) or "")
                if expected != actual:
                    return None
    return context


def _apply_codex_oauth_failover_context_to_state(
    request: Request,
    state: dict[str, Any],
) -> dict[str, Any]:
    candidate = state["candidate"]
    if not _is_codex_oauth_account_candidate(candidate):
        return state
    state["failover_ordinal"] = 0
    context = _get_codex_oauth_request_local_failover_context(
        request,
        candidate=candidate,
    )
    if context is None or candidate.get("codex_oauth_account_hash") in set(
        context.get("attempted_account_hashes") or ()
    ):
        return state
    state["failover_ordinal"] = len(context.get("attempted_account_hashes") or ())
    state["prior_account_outcome"] = dict(context.get("prior_account_outcome") or {})
    return state


def _get_xai_oauth_request_local_failover_context(
    request: Request,
    *,
    candidate: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    context = getattr(
        request.state,
        "aawm_xai_oauth_request_local_failover_context",
        None,
    )
    if not isinstance(context, dict):
        return None
    context = dict(context)
    if candidate is not None:
        candidate_slot = _codex_oauth_candidate_slot(candidate)
        if context.get("slot") != candidate_slot:
            identity = context.get("candidate_identity")
            if not isinstance(identity, dict):
                return None
            for field in ("provider", "model", "route_family"):
                if str(identity.get(field) or "") != str(candidate.get(field) or ""):
                    return None
    return context


def _apply_xai_oauth_failover_context_to_state(
    request: Request,
    state: dict[str, Any],
) -> dict[str, Any]:
    candidate = state["candidate"]
    if not _is_xai_oauth_account_candidate(candidate):
        return state
    state["failover_ordinal"] = 0
    context = _get_xai_oauth_request_local_failover_context(
        request,
        candidate=candidate,
    )
    account_hash = candidate.get("xai_oauth_account_hash")
    if context is None or account_hash in set(context.get("attempted_account_hashes") or ()):
        return state
    state["failover_ordinal"] = len(context.get("attempted_account_hashes") or ())
    state["prior_account_outcome"] = dict(context.get("prior_account_outcome") or {})
    return state


def _plan_xai_oauth_account_failover(
    request: Request,
    *,
    candidate: dict[str, Any],
    selection: dict[str, Any],
    attempt_record: dict[str, Any],
    error_class: str,
    has_continuation_state: bool,
    has_previous_response_id: bool = False,
    has_account_bound_state: bool = False,
    provider_status_code: Optional[int] = None,
) -> bool:
    """Move one fresh managed xAI request to one untraversed account."""

    if not _is_xai_oauth_account_candidate(candidate):
        return False
    if (
        has_continuation_state
        or has_previous_response_id
        or has_account_bound_state
        or selection.get("has_account_bound_state")
        or selection.get("in_flight_session")
        or attempt_record.get("attempted_provider_call") is not True
        or attempt_record.get("provider_returned") is not True
    ):
        return False
    if provider_status_code not in {401, 429} and error_class != "usage_limit_reached":
        return False

    account_hash = candidate.get("xai_oauth_account_hash")
    if not isinstance(account_hash, str) or not account_hash:
        return False
    existing = _get_xai_oauth_request_local_failover_context(
        request,
        candidate=candidate,
    )
    attempted_account_hashes = list((existing or {}).get("attempted_account_hashes") or ())
    if account_hash in attempted_account_hashes:
        attempt_record["account_failover_limit_reached"] = True
        return False

    prior_account_outcome = {
        "account_label": candidate.get("xai_oauth_account_label"),
        "account_hash": account_hash,
        "account_lane": candidate.get("xai_oauth_lane_key"),
        "account_scope": candidate.get("xai_oauth_scope_identity"),
        "outcome": error_class,
        "failure_phase": attempt_record.get("failure_phase"),
        "attempted_provider_call": True,
        "provider_returned": True,
    }
    for field in (
        "cooldown_seconds",
        "provider_resets_in_seconds",
        "provider_resets_at",
    ):
        value = attempt_record.get(field)
        if value is not None:
            prior_account_outcome[field] = value
    prior_account_outcome = {key: value for key, value in prior_account_outcome.items() if value is not None}
    attempted_account_hashes.append(account_hash)
    prior_account_outcomes = list((existing or {}).get("prior_account_outcomes") or ())
    prior_account_outcomes.append(prior_account_outcome)
    setattr(
        request.state,
        "aawm_xai_oauth_request_local_failover_context",
        {
            "slot": _codex_oauth_candidate_slot(candidate),
            "candidate_identity": {field: candidate.get(field) for field in ("provider", "model", "route_family")},
            "attempted_account_hashes": attempted_account_hashes,
            "prior_account_hash": account_hash,
            "prior_account_outcomes": prior_account_outcomes,
            "prior_account_outcome": prior_account_outcome,
        },
    )
    _exclude_codex_auto_agent_request_local_candidate_without_cooldown(
        request,
        candidate=candidate,
        lane_key=selection.get("lane_key"),
    )
    attempt_record["account_failover_planned"] = True
    attempt_record["xai_oauth_account_failover_planned"] = True
    return True


def _codex_oauth_account_exhaustion_is_confirmed(  # noqa: PLR0915
    *,
    candidate: dict[str, Any],
    selection: Mapping[str, Any],
    attempt_record: Mapping[str, Any],
    error_class: str,
    provider_status_code: Optional[int],
) -> bool:
    """Authorize rotation only for exhaustion attributed to this account."""
    if error_class not in {
        "usage_limit_reached",
        "candidate_unavailable",
        "capacity_exhausted",
        "server_overloaded",
    }:
        return False
    account_hash = str(candidate.get("codex_oauth_account_hash") or "").strip()
    if not account_hash:
        return False

    admission_decision = str(attempt_record.get("admission_decision") or "").strip()
    if admission_decision == "confirmed_exhausted":
        return str(attempt_record.get("admission_account_hash") or "").strip() == account_hash

    attempted_provider_call = attempt_record.get("attempted_provider_call") is True
    provider_returned = attempt_record.get("provider_returned") is True
    if (
        error_class in {"capacity_exhausted", "server_overloaded"}
        and attempted_provider_call
        and provider_returned
    ):
        snapshot = attempt_record.get("send_ledger_snapshot")
        if not isinstance(snapshot, Mapping):
            return False
        reservations = snapshot.get("reservations")
        if not isinstance(reservations, list) or not reservations:
            return False
        reservation = reservations[-1]
        if not isinstance(reservation, Mapping):
            return False
        recorded_fingerprint = str(
            reservation.get("account_fingerprint") or ""
        ).strip()
        if not recorded_fingerprint:
            return False
        lane_key = str(selection.get("lane_key") or "").strip()
        if not lane_key:
            lane_key = str(
                candidate.get("codex_oauth_lane_key") or ""
            ).strip()
        normalized_account_hash = " ".join(account_hash.split())
        normalized_lane_key = " ".join(lane_key.split()) if lane_key else None
        if not normalized_account_hash:
            return False
        identity_input = "|".join(
            value or "" for value in (normalized_account_hash, normalized_lane_key)
        )
        expected_fingerprint = hashlib.sha256(
            identity_input.encode("utf-8")
        ).hexdigest()[:16]
        return recorded_fingerprint == expected_fingerprint
    if error_class == "usage_limit_reached" and (
        attempted_provider_call and provider_returned
    ):
        raw_status_code = (
            provider_status_code if provider_status_code is not None else attempt_record.get("error_status_code")
        )
        try:
            status_code = int(raw_status_code)
        except (TypeError, ValueError):
            status_code = None
        error_code = str(attempt_record.get("error_code") or "").strip().lower()
        error_tokens = {
            str(token).strip().lower() for token in (attempt_record.get("error_tokens") or ()) if str(token).strip()
        }
        if status_code == 429 and (error_code == "usage_limit_reached" or "usage_limit_reached" in error_tokens):
            return True
    elif attempted_provider_call or provider_returned:
        if error_class != "usage_limit_reached":
            return False
        return True

    def _iter_observations(value: Any) -> Sequence[Mapping[str, Any]]:
        observations: list[Mapping[str, Any]] = []
        if isinstance(value, Mapping):
            observations.append(value)
            nested_windows = value.get("windows")
            if isinstance(nested_windows, list):
                observations.extend(window for window in nested_windows if isinstance(window, Mapping))
            for nested_key in ("valid_windows", "weekly"):
                nested_value = value.get(nested_key)
                if isinstance(nested_value, Mapping):
                    observations.append(nested_value)
                elif isinstance(nested_value, list):
                    observations.extend(window for window in nested_value if isinstance(window, Mapping))
        elif isinstance(value, list):
            observations.extend(window for window in value if isinstance(window, Mapping))
        return observations

    quota_sources = (
        selection.get("quota_observation"),
        selection.get("codex_oauth_quota_evidence"),
        selection.get("quota_exhausted_windows"),
        selection.get("quota_windows"),
    )
    for source in quota_sources:
        for window in _iter_observations(source):
            observed_account_hash = str(
                window.get("account_hash") or window.get("codex_oauth_account_hash") or ""
            ).strip()
            if observed_account_hash and observed_account_hash != account_hash:
                continue
            normalized = dict(window)
            normalized.setdefault(
                "quota_period",
                normalized.get("window"),
            )
            normalized.setdefault(
                "expected_reset_at",
                normalized.get("reset_at"),
            )
            normalized.setdefault(
                "observation_age_seconds",
                normalized.get("snapshot_age_seconds"),
            )
            if not _codex_oauth_quota_window_is_confirmed_exhausted(normalized):
                continue
            if not _admission.is_confirmed_account_usage_exhaustion(normalized):
                continue
            return True
    return False


def _plan_codex_oauth_account_failover(
    request: Request,
    *,
    candidate: dict[str, Any],
    selection: dict[str, Any],
    attempt_record: dict[str, Any],
    error_class: str,
    has_continuation_state: bool,
    has_previous_response_id: bool = False,
    has_account_bound_state: bool = False,
    account_failover_replay_safe: bool = False,
    provider_status_code: Optional[int] = None,
    allow_provider_capacity_rotation: bool = False,
) -> bool:
    """Plan a request-local move to another eligible account for one slot."""

    def reject(reason: str) -> bool:
        attempt_record["account_failover_rejection_reason"] = reason
        return False

    attempt_record.pop("account_failover_rejection_reason", None)
    if _is_xai_oauth_account_candidate(candidate):
        return _plan_xai_oauth_account_failover(
            request,
            candidate=candidate,
            selection=selection,
            attempt_record=attempt_record,
            error_class=error_class,
            has_continuation_state=has_continuation_state,
            has_previous_response_id=has_previous_response_id,
            has_account_bound_state=has_account_bound_state,
            provider_status_code=provider_status_code,
        )
    if not _is_codex_oauth_account_candidate(candidate):
        return reject("candidate_not_codex_oauth")
    if (has_account_bound_state or selection.get("has_account_bound_state")) and not account_failover_replay_safe:
        return reject("account_bound_state_nonportable")
    if has_previous_response_id and not account_failover_replay_safe:
        return reject("previous_response_id_nonportable")
    interchangeable = candidate.get("codex_oauth_credential_affinity") == "interchangeable"
    if has_continuation_state and not interchangeable:
        return reject("account_not_interchangeable_for_continuation")

    existing = _get_codex_oauth_request_local_failover_context(
        request,
        candidate=candidate,
    )
    account_hash = candidate.get("codex_oauth_account_hash")
    attempted_account_hashes = list((existing or {}).get("attempted_account_hashes") or ())
    if account_hash in attempted_account_hashes:
        attempt_record["account_failover_limit_reached"] = True
        return reject("account_failover_limit_reached")

    account_exhaustion_confirmed = _codex_oauth_account_exhaustion_is_confirmed(
        candidate=candidate,
        selection=selection,
        attempt_record=attempt_record,
        error_class=error_class,
        provider_status_code=provider_status_code,
    )
    credential_rejected = (
        error_class == "token_invalidated"
        and provider_status_code == 401
        and attempt_record.get("attempted_provider_call") is True
        and attempt_record.get("provider_returned") is True
    )
    credential_rejected_before_dispatch = (
        error_class == "token_invalidated"
        and has_continuation_state
        and account_failover_replay_safe
        and selection.get("failure_phase") == "pre_dispatch_credential_rejected"
        and attempt_record.get("admission_decision") == "credential_rejected"
        and attempt_record.get("admission_account_hash") == account_hash
        and attempt_record.get("attempted_provider_call") is False
        and attempt_record.get("provider_returned") is False
    )
    if not (account_exhaustion_confirmed or credential_rejected or credential_rejected_before_dispatch):
        provider_capacity_rotation = (
            allow_provider_capacity_rotation
            and error_class
            in {
                "rate_limited",
                "server_overloaded",
                "upstream_overloaded",
                "capacity_exhausted",
            }
            and attempt_record.get("attempted_provider_call") is True
            and attempt_record.get("provider_returned") is True
            and (
                provider_status_code in {429, 529}
                or error_class
                in {
                    "server_overloaded",
                    "upstream_overloaded",
                    "capacity_exhausted",
                }
            )
        )
        if not provider_capacity_rotation:
            return reject("account_exhaustion_not_confirmed")
        attempt_record["account_failover_reason"] = (
            "provider_capacity_retry_after_same_account"
        )

    prior_account_outcome: dict[str, Any] = {
        "account_label": candidate.get("codex_oauth_account_label"),
        "account_hash": candidate.get("codex_oauth_account_hash"),
        "account_lane": candidate.get("codex_oauth_lane_key"),
        "outcome": error_class,
        "failure_phase": attempt_record.get("failure_phase"),
        "attempted_provider_call": attempt_record.get("attempted_provider_call"),
        "failure_origin": (
            "local_admission"
            if attempt_record.get("attempted_provider_call") is False
            else "upstream"
            if attempt_record.get("provider_returned") is True
            else attempt_record.get("failure_origin")
        ),
        "provider_returned": attempt_record.get("provider_returned"),
        "provider_status_code": (
            provider_status_code if attempt_record.get("provider_returned") is True else None
        ),
        "error_code": attempt_record.get("error_code"),
    }
    for field in (
        "quota_snapshot_age_seconds",
        "quota_windows",
        "terminal_reset",
    ):
        value = selection.get(field)
        if value is not None:
            prior_account_outcome[field] = value
    for field in ("cooldown_seconds", "provider_resets_in_seconds", "provider_resets_at"):
        value = attempt_record.get(field)
        if value is not None:
            prior_account_outcome[field] = value
    prior_account_outcome = {key: value for key, value in prior_account_outcome.items() if value is not None}
    attempted_account_hashes.append(account_hash)
    prior_account_outcomes = list((existing or {}).get("prior_account_outcomes") or ())
    prior_account_outcomes.append(prior_account_outcome)
    setattr(
        request.state,
        "aawm_codex_oauth_request_local_failover_context",
        {
            "slot": _codex_oauth_candidate_slot(candidate),
            "base_slot": _codex_oauth_candidate_base_slot(candidate),
            "candidate_identity": {field: candidate.get(field) for field in ("provider", "model", "route_family")},
            "attempted_account_hashes": attempted_account_hashes,
            "prior_account_hash": account_hash,
            "prior_account_outcomes": prior_account_outcomes,
            "prior_account_outcome": prior_account_outcome,
            "portable_replay": bool(account_failover_replay_safe),
        },
    )
    _exclude_codex_auto_agent_request_local_candidate_without_cooldown(
        request,
        candidate=candidate,
        lane_key=selection.get("lane_key"),
    )
    attempt_record["account_failover_planned"] = True
    return True


def _exclude_codex_auto_agent_request_local_candidate(
    request: Request,
    *,
    cooldown_key: str,
) -> None:
    _get_codex_auto_agent_request_local_excluded_keys(request).add(cooldown_key)


def _exclude_codex_auto_agent_request_local_candidate_without_cooldown(
    request: Request,
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
) -> None:
    _exclude_codex_auto_agent_request_local_candidate(
        request,
        cooldown_key=_get_codex_auto_agent_request_local_cooldown_key(
            candidate=candidate,
            lane_key=lane_key,
        ),
    )


def _apply_request_local_cooldown_from_plan(
    request: Request,
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
) -> None:
    """Apply a request-local cooldown + exclusion for a request-local plan (R3-1)."""
    request_local_key = _get_codex_auto_agent_request_local_cooldown_key(
        candidate=candidate,
        lane_key=lane_key,
    )
    _set_codex_auto_agent_request_local_cooldown(
        request,
        cooldown_key=request_local_key,
        cooldown_seconds=cooldown_seconds,
    )
    _exclude_codex_auto_agent_request_local_candidate(
        request,
        cooldown_key=request_local_key,
    )


def _apply_codex_auto_agent_request_local_candidate_state(
    request: Request,
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
) -> tuple[float, Optional[str], Optional[str]]:
    request_local_cooldown_key = _get_codex_auto_agent_request_local_cooldown_key(
        candidate=candidate,
        lane_key=lane_key,
    )
    request_local_cooldown_seconds = _peek_codex_auto_agent_request_local_cooldown_seconds(
        request,
        cooldown_key=request_local_cooldown_key,
    )
    if request_local_cooldown_seconds > cooldown_seconds:
        cooldown_seconds = request_local_cooldown_seconds
        cooldown_state_source = "request_local"
    if request_local_cooldown_key in _peek_codex_auto_agent_request_local_excluded_keys(request):
        if request_local_cooldown_seconds <= 0:
            cooldown_seconds = max(cooldown_seconds, 0.001)
        cooldown_state_source = "request_local"
        skip_reason = "request_local_transient_failure"
    account_slot = _codex_oauth_candidate_slot(candidate)
    if account_slot is not None and account_slot in _peek_codex_oauth_request_local_blocked_slots(request):
        cooldown_state_source = "request_local"
        skip_reason = "account_failover_limit"
    return cooldown_seconds, cooldown_state_source, skip_reason


# ---------------------------------------------------------------------------
# Forced / adapter / Kimi / Grok lane cooldown application
# ---------------------------------------------------------------------------


async def _apply_codex_auto_agent_forced_candidate_cooldown(
    *,
    cooldown_key: str,
    cooldown_seconds: float,
) -> None:
    assert _set_codex_cooldown is not None
    await _set_codex_cooldown(cooldown_key, cooldown_seconds)


async def _apply_anthropic_auto_agent_forced_candidate_cooldown(
    *,
    cooldown_key: str,
    cooldown_seconds: float,
) -> None:
    assert _set_anthropic_cooldown is not None
    await _set_anthropic_cooldown(cooldown_key, cooldown_seconds)


async def _apply_codex_auto_agent_adapter_local_candidate_cooldown(
    *,
    candidate: dict[str, Any],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
) -> tuple[float, Optional[str], Optional[str]]:
    """Merge process-local adapter cooldown evidence into alias selection state."""
    provider = candidate.get("provider")
    model = candidate.get("model")
    adapter_seconds = 0.0
    if provider == _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER:
        assert _get_openrouter_adapter_active_cooldown_seconds is not None
        adapter_seconds = await _get_openrouter_adapter_active_cooldown_seconds(model)
    if adapter_seconds <= 0:
        return cooldown_seconds, cooldown_state_source, skip_reason
    if adapter_seconds > cooldown_seconds:
        cooldown_seconds = adapter_seconds
        cooldown_state_source = "adapter_local"
    if cooldown_seconds > 0 and skip_reason is None:
        skip_reason = "adapter_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason


async def _get_openrouter_account_lane_cooldown_state(
    cooldown_key: str,
) -> tuple[float, str]:
    """Merge Codex and Anthropic views for the hashed OpenRouter account key.

    Codex and Anthropic cooldown stores are separate. Account-wide 401/403
    publishes ``openrouter:__account__:<lane>`` into one family; sibling
    suppression on the other ingress has to read both stores. Candidate,
    credit, rate, and free-quota keys stay family-scoped.
    """
    assert _get_codex_active_cooldown_state is not None
    assert _get_anthropic_active_cooldown_state is not None
    anthropic_seconds, anthropic_source = await _get_anthropic_active_cooldown_state(cooldown_key)
    codex_seconds, codex_source = await _get_codex_active_cooldown_state(cooldown_key)
    return _cooldown_state._format_merged_alias_family_cooldown_state_source(
        anthropic_seconds=anthropic_seconds,
        anthropic_source=anthropic_source,
        codex_seconds=codex_seconds,
        codex_source=codex_source,
    )


async def _apply_openrouter_account_lane_cooldown(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
) -> tuple[float, Optional[str], Optional[str], Optional[str]]:
    """Suppress sibling OpenRouter models sharing the hashed credential lane."""
    key = openrouter_account_lane_cooldown_key(candidate, lane_key)
    if key is None:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    seconds, source = await _get_openrouter_account_lane_cooldown_state(key)
    if seconds <= 0:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    if seconds > cooldown_seconds:
        cooldown_seconds = seconds
        cooldown_state_source = source
    if skip_reason is None:
        skip_reason = "credential_account_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason, "account"


async def _apply_cohere_credential_lane_cooldown(
    *,
    candidate: dict[str, Any],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    get_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
) -> tuple[float, Optional[str], Optional[str], Optional[str]]:
    """Suppress sibling Cohere models that share one hashed credential sentinel.

    Reads the existing alias cooldown store for the key that would be used now.
    Publication of an in-flight failure uses the fingerprint captured when that
    attempt selected its key, so a replacement key stays eligible here. A
    missing fingerprint, a different credential, or a non-Cohere candidate does
    not inherit the cooldown. RPM remains on the model key and is not consulted
    here.
    """

    if candidate.get("provider") != "cohere":
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    sentinel = resolve_cohere_credential_lane_sentinel()
    key = cohere_credential_lane_cooldown_key(candidate, sentinel)
    if key is None:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    seconds, source = await get_active_cooldown_state(key)
    if seconds <= 0:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    if seconds > cooldown_seconds:
        cooldown_seconds = seconds
        cooldown_state_source = source
    if skip_reason is None:
        skip_reason = "cohere_credential_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason, "credential"


async def _apply_zen_account_lane_cooldown(
    *,
    request: Request,
    candidate: dict[str, Any],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    get_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
) -> tuple[float, Optional[str], Optional[str], Optional[str]]:
    """Suppress both Zen models that share the selected account sentinel.

    OpenCode Go and other providers do not match the Zen cooldown key.
    Model-specific cooldowns stay on the candidate key and are not read here.
    """

    if candidate.get("provider") != "opencode_zen":
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    sentinel = await resolve_selected_zen_account_sentinel()
    key = zen_account_cooldown_key(candidate, sentinel)
    if key is None:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    request_local = key in _peek_codex_auto_agent_request_local_excluded_keys(request)
    seconds, source = await get_active_cooldown_state(key)
    if seconds <= 0 and not request_local:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    if seconds > cooldown_seconds:
        cooldown_seconds = seconds
        cooldown_state_source = source
    elif request_local and cooldown_state_source is None:
        cooldown_state_source = "zen_account_request_local"
    if skip_reason is None:
        skip_reason = "zen_account_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason, "account"


async def _apply_kimi_code_managed_account_lane_cooldown(
    *,
    candidate: dict[str, Any],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    get_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
) -> tuple[float, Optional[str], Optional[str], Optional[str]]:
    """Apply one Kimi managed-account lane without conflating candidate gates."""
    assert _is_kimi_code_candidate is not None
    assert _get_kimi_managed_account_cooldown_key is not None
    if not _is_kimi_code_candidate(candidate):
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    managed_seconds, managed_source = await get_active_cooldown_state(_get_kimi_managed_account_cooldown_key())
    if managed_seconds <= 0:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    if managed_seconds >= cooldown_seconds:
        cooldown_seconds = managed_seconds
        cooldown_state_source = f"kimi_managed_account:{managed_source}"
    if skip_reason is None:
        skip_reason = "managed_account_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason, "managed_account"


def bind_kimi_request_gates(
    *,
    metadata_gate: Optional[KimiMetadataGate] = None,
    quota_table: Optional[KimiQuotaTable] = None,
) -> None:
    """Install the process-local Kimi metadata and quota gates used by selection.

    Callers hydrate the table and observe authenticated ``/models`` payloads
    before selection. Selection then consults both gates for every
    ``kimi_code`` candidate. Passing None clears that gate.
    """

    global _kimi_metadata_gate, _kimi_quota_table
    _kimi_metadata_gate = metadata_gate
    _kimi_quota_table = quota_table
    for host_globals in _kimi_request_gate_hosts:
        host_globals["_kimi_metadata_gate"] = _kimi_metadata_gate
        host_globals["_kimi_quota_table"] = _kimi_quota_table


def _apply_kimi_code_request_gates(
    *,
    candidate: dict[str, Any],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    now: Optional[float] = None,
) -> tuple[float, Optional[str], Optional[str], Optional[str]]:
    """Gate one Kimi candidate on metadata eligibility and exact quota identity.

    Other providers return unchanged. An ineligible or exhausted candidate
    gets a skip reason and is not selected. Plan exhaustion is recorded as
    ``quota_global_dimension``. The published cooldown key is the canonical
    quota identity key.
    """

    if candidate.get("provider") != _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER:
        return cooldown_seconds, cooldown_state_source, skip_reason, None
    observed_at = time.time() if now is None else now
    metadata_reason = kimi_metadata_skip_reason(
        candidate,
        _kimi_metadata_gate,
        now=observed_at,
    )
    plan_reason, plan_key = kimi_quota_skip(
        candidate,
        _kimi_quota_table,
        now=observed_at,
        dimension="plan",
    )
    model_reason, model_key = kimi_quota_skip(
        candidate,
        _kimi_quota_table,
        now=observed_at,
        dimension="model",
    )
    quota_reason = plan_reason or model_reason
    published_key = plan_key if plan_reason is not None else model_key
    reason = metadata_reason or quota_reason
    if reason is None:
        return cooldown_seconds, cooldown_state_source, skip_reason, published_key
    if skip_reason is None:
        skip_reason = reason
    if cooldown_state_source is None:
        cooldown_state_source = f"kimi_request_gate:{reason}"
    return cooldown_seconds, cooldown_state_source, skip_reason, published_key


async def _apply_openrouter_credit_lane_cooldown(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    get_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
) -> tuple[float, Optional[str], Optional[str]]:
    key = openrouter_credit_lane_cooldown_key(candidate, lane_key)
    if key is None:
        return cooldown_seconds, cooldown_state_source, skip_reason
    seconds, source = await get_active_cooldown_state(key)
    if seconds > cooldown_seconds:
        cooldown_seconds, cooldown_state_source = seconds, source
    if seconds > 0 and skip_reason is None:
        skip_reason = "credential_credit_exhausted"
    return cooldown_seconds, cooldown_state_source, skip_reason


async def _apply_codex_auto_agent_grok_account_lane_cooldown(
    *,
    candidate: Any,
    lane_key: Optional[str],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    get_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
) -> tuple[float, Optional[str], Optional[str]]:
    assert _get_grok_account_quota_lane_cooldown_key is not None
    lane_cooldown_key = _get_grok_account_quota_lane_cooldown_key(
        candidate,
        lane_key,
    )
    if lane_cooldown_key is None:
        return cooldown_seconds, cooldown_state_source, skip_reason
    lane_seconds, lane_source = await get_active_cooldown_state(lane_cooldown_key)
    if lane_seconds > cooldown_seconds:
        cooldown_seconds = lane_seconds
        cooldown_state_source = lane_source
    if lane_seconds > 0 and skip_reason is None:
        skip_reason = "account_quota_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason


async def _apply_codex_auto_agent_alibaba_token_plan_account_cooldown(
    *,
    candidate: dict[str, Any],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    get_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
) -> tuple[float, Optional[str], Optional[str]]:
    """Suppress every Alibaba Token Plan candidate during shared account cooling."""
    if candidate.get("provider") != _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER:
        return cooldown_seconds, cooldown_state_source, skip_reason
    cooldown_key = alibaba_token_plan_account_quota_cooldown_key(subscription_identity_for_candidate(candidate))
    if cooldown_key is None:
        return cooldown_seconds, cooldown_state_source, skip_reason
    account_seconds, account_source = await get_active_cooldown_state(cooldown_key)
    if account_seconds > cooldown_seconds:
        cooldown_seconds = account_seconds
        cooldown_state_source = f"alibaba_token_plan_account:{account_source}"
    if account_seconds > 0 and skip_reason is None:
        skip_reason = "account_quota_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason


async def _apply_codex_auto_agent_zai_coding_plan_account_cooldown(
    *,
    candidate: dict[str, Any],
    cooldown_seconds: float,
    cooldown_state_source: Optional[str],
    skip_reason: Optional[str],
    get_active_cooldown_state: Callable[[str], Awaitable[tuple[float, str]]],
) -> tuple[float, Optional[str], Optional[str]]:
    """Suppress every Z.AI Coding Plan candidate during shared account cooling."""
    if candidate.get("provider") != _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER:
        return cooldown_seconds, cooldown_state_source, skip_reason
    account_seconds, account_source = await get_active_cooldown_state(
        _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
    )
    if account_seconds > cooldown_seconds:
        cooldown_seconds = account_seconds
        cooldown_state_source = f"zai_coding_plan_account:{account_source}"
    if account_seconds > 0 and skip_reason is None:
        skip_reason = "account_quota_cooldown"
    return cooldown_seconds, cooldown_state_source, skip_reason


def alibaba_token_plan_quota_legacy_omission_allowed(field: str) -> bool:
    """Legacy omission policy for Alibaba Token Plan quota rows.

    Omitted ``quota_unit``, evidence ``subscription_identity``, and evidence
    ``subscription_identity_source`` stay compatible: historical rows written
    before those stamps existed remain valid when ``quota_type`` is
    ``credits`` and ``account_hash`` is present. A stamped unit or identity
    that is present must still match the contract. Missing ``quota_type``,
    parser version, window, source, client, environment, or account hash is
    not a compatible omission.
    """

    return field in {
        "quota_unit",
        "subscription_identity",
        "subscription_identity_source",
    }


def _alibaba_token_plan_quota_unit_matches_contract(
    *,
    raw_provider_fields: Any,
    evidence: Mapping[str, Any],
) -> bool:
    """Require the canonical credits unit when a unit stamp is present.

    Check ``raw_provider_fields.quota_unit`` first, then ``evidence.quota_unit``.
    An omitted unit is the one compatible legacy case; any other unit rejects.
    """

    raw_fields = _codex_oauth_quota_json_mapping(raw_provider_fields)
    if "quota_unit" in raw_fields:
        return raw_fields.get("quota_unit") == _ALIBABA_TOKEN_PLAN_QUOTA_UNIT
    if "quota_unit" in evidence:
        return evidence.get("quota_unit") == _ALIBABA_TOKEN_PLAN_QUOTA_UNIT
    return alibaba_token_plan_quota_legacy_omission_allowed("quota_unit")


def _alibaba_token_plan_quota_observation_from_row(
    row: Any,
    *,
    expected_environment: str,
) -> Optional[dict[str, Any]]:
    """Accept a row only when it matches the Token Plan credits contract.

    Required and not legacy-omissible: ``quota_type`` exactly ``credits``,
    parser version ``alibaba_token_plan_usage_v3``, source
    ``alibaba_token_plan_usage``, client ``qwen-cloud-console``, environment
    equal to ``expected_environment``, a non-empty ``account_hash``, and a
    window in ``{5h, 7d, monthly}`` that agrees across evidence, quota period,
    and quota key. A present ``quota_unit`` must be ``credits``. A present
    subscription identity must equal ``account_hash``. Rows that fail never
    become observations that replace normalized state.
    """

    try:
        values = dict(row)
    except Exception:
        return None
    environment = str(values.get("environment") or "").strip()
    if environment != expected_environment:
        return None
    try:
        evidence = _codex_oauth_quota_json_mapping(values.get("evidence"))
    except Exception:
        return None
    if (
        values.get("provider") != _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER
        or values.get("client") != _ALIBABA_TOKEN_PLAN_QUOTA_CLIENT
        or values.get("source") != _ALIBABA_TOKEN_PLAN_QUOTA_SOURCE
        or evidence.get("parser_version") != _ALIBABA_TOKEN_PLAN_QUOTA_PARSER_VERSION
        or evidence.get("telemetry_status") != "valid"
    ):
        return None
    if values.get("quota_type") != _ALIBABA_TOKEN_PLAN_QUOTA_TYPE:
        return None
    if not _alibaba_token_plan_quota_unit_matches_contract(
        raw_provider_fields=values.get("raw_provider_fields"),
        evidence=evidence,
    ):
        return None
    account_hash = values.get("account_hash")
    if not isinstance(account_hash, str) or not account_hash.strip():
        return None
    account_hash = account_hash.strip()
    stamped_identity = str(evidence.get("subscription_identity") or "").strip()
    identity_source = evidence.get("subscription_identity_source")
    if (
        (stamped_identity and stamped_identity != account_hash)
        or (
            identity_source not in (None, "")
            and identity_source != _ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE
        )
    ):
        return None
    evidence_window = str(evidence.get("window") or "")
    row_window = str(values.get("quota_period") or "")
    window = evidence_window
    if window not in _ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS:
        return None
    expected_quota_key = (
        f"alibaba_token_plan_{window}:{_ALIBABA_TOKEN_PLAN_QUOTA_TYPE}"
    )
    if (
        evidence_window != row_window
        or values.get("quota_key") != expected_quota_key
    ):
        return None
    observed_at = alias_routing_state._quota_observation_timestamp(
        values.get("observed_at"),
    )
    expected_reset_at = alias_routing_state._quota_observation_timestamp(
        values.get("expected_reset_at"),
    )
    remaining_pct = values.get("remaining_pct")
    if (
        observed_at is None
        or isinstance(remaining_pct, bool)
        or not isinstance(remaining_pct, (int, float))
        or not math.isfinite(float(remaining_pct))
        or not 0.0 <= float(remaining_pct) <= 100.0
    ):
        return None
    return {
        "provider": _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        "model": values.get("model"),
        "account_hash": account_hash,
        "subscription_identity": stamped_identity or account_hash,
        "environment": environment,
        "quota_key": values.get("quota_key"),
        "quota_period": window,
        "quota_type": _ALIBABA_TOKEN_PLAN_QUOTA_TYPE,
        "remaining_pct": float(remaining_pct),
        "observed_at": observed_at,
        "expected_reset_at": expected_reset_at,
        "status": "fresh",
        "exhausted": float(remaining_pct) <= 0.0,
        "source": _ALIBABA_TOKEN_PLAN_QUOTA_SOURCE,
    }


def _shared_account_quota_row_account_hash(
    row: Any,
    *,
    provider: str,
    client: str,
    source: str,
    expected_environment: str,
) -> Optional[str]:
    """Retain exact row identity even when its telemetry is unusable."""
    try:
        values = dict(row)
    except Exception:
        return None
    account_hash = str(values.get("account_hash") or "").strip()
    if (
        str(values.get("environment") or "").strip() != expected_environment
        or values.get("provider") != provider
        or values.get("client") != client
        or values.get("source") != source
        or not account_hash
    ):
        return None
    return account_hash


def _alibaba_token_plan_quota_row_account_hash(
    row: Any,
    *,
    expected_environment: str,
) -> Optional[str]:
    return _shared_account_quota_row_account_hash(
        row,
        provider=_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        client=_ALIBABA_TOKEN_PLAN_QUOTA_CLIENT,
        source=_ALIBABA_TOKEN_PLAN_QUOTA_SOURCE,
        expected_environment=expected_environment,
    )


async def _hydrate_shared_account_quota_observations(
    *,
    provider: str,
    client: str,
    source: str,
    hydration_slot: str,
    observation_from_row: Callable[..., Optional[dict[str, Any]]],
    label: str,
    state_manager: Optional[Any] = None,
    replace_only_accepted_accounts: bool = False,
    rows_sql: Optional[str] = None,
) -> None:
    """Hydrate one shared-account source through the common durable query.

    ``replace_only_accepted_accounts`` defaults off so other providers still
    replace every identity-matching account, including accounts whose rows
    fail telemetry. Alibaba sets it so a contract miss leaves the last-good
    snapshot in place.
    """
    state_manager = state_manager or alias_routing_state
    if _get_codex_quota_observation_pool is None or _get_codex_quota_observation_environment is None:
        return
    try:
        environment = str(_get_codex_quota_observation_environment() or "").strip()
    except Exception as exc:
        verbose_proxy_logger.debug(
            "%s quota environment resolution failed closed (error_class=%s)",
            label,
            exc.__class__.__name__,
        )
        return
    slot = str(hydration_slot or "").strip()
    if not environment or not slot:
        return
    due_slots = state_manager.codex_quota_hydration_due_account_hashes(
        (slot,),
        environment=environment,
    )
    if not due_slots:
        return
    async with state_manager.codex_quota_hydration_lock:
        due_slots = state_manager.codex_quota_hydration_due_account_hashes(
            (slot,),
            environment=environment,
        )
        if not due_slots:
            return
        try:

            async def _fetch_rows() -> Any:
                pool = await _get_codex_quota_observation_pool()
                return await pool.fetch(
                    rows_sql or _SHARED_ACCOUNT_QUOTA_CURRENT_ROWS_SQL,
                    provider,
                    client,
                    source,
                    environment,
                )

            rows = await asyncio.wait_for(
                _fetch_rows(),
                timeout=_SHARED_ACCOUNT_QUOTA_LOOKUP_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            state_manager.defer_codex_quota_hydration(
                due_slots,
                environment=environment,
                ttl_seconds=_SHARED_ACCOUNT_QUOTA_FAILURE_RETRY_SECONDS,
            )
            verbose_proxy_logger.debug(
                "%s quota hydration failed closed (error_class=%s)",
                label,
                exc.__class__.__name__,
            )
            return
        observations = [
            observation
            for row in rows
            if (
                observation := observation_from_row(
                    row,
                    expected_environment=environment,
                )
            )
        ]
        accepted_account_hashes = {
            str(observation.get("account_hash") or "").strip()
            for observation in observations
        }
        accepted_account_hashes.discard("")
        if replace_only_accepted_accounts:
            replacement_account_hashes = accepted_account_hashes
        else:
            replacement_account_hashes = {
                row_account_hash
                for row in rows
                if (
                    row_account_hash := _shared_account_quota_row_account_hash(
                        row,
                        provider=provider,
                        client=client,
                        source=source,
                        expected_environment=environment,
                    )
                )
            }
            replacement_account_hashes.update(accepted_account_hashes)
            replacement_account_hashes.discard("")
        if replacement_account_hashes:
            state_manager.replace_normalized_quota_observations(
                observations,
                provider=provider,
                source=source,
                account_hashes=tuple(sorted(replacement_account_hashes)),
            )
        state_manager.defer_codex_quota_hydration(
            due_slots,
            environment=environment,
            ttl_seconds=_SHARED_ACCOUNT_QUOTA_CACHE_TTL_SECONDS,
        )


async def _hydrate_alibaba_token_plan_quota_observations() -> None:
    """Hydrate exact-identity Alibaba rows for the configured environment.

    Replacement is limited to accounts with at least one contract-accepted
    observation. An all-invalid batch for an account does not erase its
    last-good snapshot.
    """

    await _hydrate_shared_account_quota_observations(
        provider=_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        client=_ALIBABA_TOKEN_PLAN_QUOTA_CLIENT,
        source=_ALIBABA_TOKEN_PLAN_QUOTA_SOURCE,
        hydration_slot=_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
        observation_from_row=_alibaba_token_plan_quota_observation_from_row,
        label="Alibaba Token Plan",
        replace_only_accepted_accounts=True,
    )


def _alibaba_observation_matches_subscription(
    observation: Mapping[str, Any],
    subscription_identity: str,
) -> bool:
    """Keep one subscription. A blank or different identity never matches."""

    account_hash = str(observation.get("account_hash") or "").strip()
    if not subscription_identity or not account_hash or account_hash != subscription_identity:
        return False
    stamped = str(observation.get("subscription_identity") or "").strip()
    return not stamped or stamped == subscription_identity


def _alibaba_token_plan_quota_evidence(
    *,
    state_manager: Optional[Any] = None,
    now_epoch: Optional[float] = None,
    subscription_identity: Optional[str] = None,
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve one subscription's evidence, or unknown without borrowing."""
    identity = str(subscription_identity or "").strip()
    if not identity:
        return None, []
    state_manager = state_manager or alias_routing_state
    try:
        configured_environment = str(_get_codex_quota_observation_environment() or "").strip()
    except Exception:
        return None, []
    now = time.time() if now_epoch is None else float(now_epoch)
    fresh_windows: dict[str, dict[str, Any]] = {}
    with state_manager._normalized_quota_observations_lock:
        observations = [
            dict(observation)
            for key, observation in (state_manager._normalized_quota_observations.items())
            if (key[0] == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER and key[4] == configured_environment)
        ]
    fresh = [
        observation
        for observation in observations
        if (
            0 <= now - observation["observed_at"] <= 900.0
            and str(observation.get("quota_period") or "") in _ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS
            and observation.get("quota_key") == ("alibaba_token_plan_" f"{observation.get('quota_period')}:credits")
            and isinstance(observation.get("exhausted"), bool)
            and _alibaba_observation_matches_subscription(
                observation,
                identity,
            )
        )
    ]
    if not fresh:
        return None, []
    confirmed_exhausted_windows = {
        str(observation.get("quota_period") or "")
        for observation in fresh
        if observation.get("exhausted") is True and observation.get("quota_period") in _ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS
    }
    if confirmed_exhausted_windows:
        return None, sorted(
            (
                observation
                for observation in fresh
                if observation.get("exhausted") is True
                and observation.get("quota_period") in confirmed_exhausted_windows
            ),
            key=lambda observation: str(observation.get("quota_period") or ""),
        )
    for observation in fresh:
        window = str(observation.get("quota_period") or "")
        if window not in _ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS:
            continue
        current = fresh_windows.get(window)
        current_exhausted = current is not None and current.get("exhausted") is True
        observation_exhausted = observation.get("exhausted") is True
        if (
            current is None
            or (observation_exhausted and not current_exhausted)
            or (not current_exhausted and observation["observed_at"] >= current["observed_at"])
        ):
            fresh_windows[window] = observation
    present = set(fresh_windows)
    if "5h" in present or "7d" in present:
        required = ("5h", "7d")
    elif "monthly" in present:
        required = ("monthly",)
    else:
        return None, []
    visible_periods = required
    if "monthly" in present and "monthly" not in required:
        visible_periods = (*required, "monthly")
    window_ages: list[dict[str, Any]] = []
    required_ages: list[float] = []
    missing_required_windows: list[str] = []
    for period in visible_periods:
        observation = fresh_windows.get(period)
        if observation is None:
            window_ages.append(
                {
                    "quota_period": period,
                    "observation_age_seconds": None,
                    "status": "missing",
                }
            )
            if period in required:
                missing_required_windows.append(period)
            continue
        age = max(0.0, now - float(observation["observed_at"]))
        window_ages.append(
            {
                "quota_period": period,
                "observation_age_seconds": age,
                "status": "fresh",
            }
        )
        if period in required:
            required_ages.append(age)
    windows = [fresh_windows[window] for window in sorted(fresh_windows)]
    evidence: dict[str, Any] = {
        "provider": _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        "client": _ALIBABA_TOKEN_PLAN_QUOTA_CLIENT,
        "source": _ALIBABA_TOKEN_PLAN_QUOTA_SOURCE,
        "parser_version": _ALIBABA_TOKEN_PLAN_QUOTA_PARSER_VERSION,
        "telemetry_status": "valid",
        "account_hash": identity,
        "subscription_identity": identity,
        "observation_age_seconds": (
            None if missing_required_windows else max(required_ages)
        ),
        "freshness_status": (
            "missing_required_window" if missing_required_windows else "fresh"
        ),
        "missing_required_windows": missing_required_windows,
        "window_ages": window_ages,
        "windows": windows,
    }
    return evidence, windows


def _alibaba_direct_route_subscription_identity(identity: Optional[str]) -> Optional[str]:
    """Keep only a 64-hex sha256. Missing or mismatched values stay unknown."""

    normalized = str(identity or "").strip().lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        return None
    return normalized


def _alibaba_direct_route_decision(
    *,
    model: str,
    subscription_identity: Optional[str],
    exhausted: bool,
    cooldown_seconds: float,
) -> dict[str, Any]:
    """Prefer fresh exhaustion over an active account cooldown."""

    reason: Optional[str] = None
    if exhausted:
        reason = "quota_exhausted"
    elif cooldown_seconds > 0:
        reason = "account_quota_cooldown"
    return {
        "admit": reason is None,
        "reason": reason,
        "provider": "alibaba_token_plan",
        "model": model,
        "subscription_identity": subscription_identity,
    }


async def _alibaba_direct_route_account_cooldown_seconds(
    subscription_identity: str,
) -> float:
    """Read remaining account-cooldown seconds for one hashed identity.

    An unconfigured cooldown manager is not an active cooldown. Exhaustion is
    decided separately and is not swallowed here.
    """

    cooldown_key = alibaba_token_plan_account_quota_cooldown_key(
        subscription_identity
    )
    if cooldown_key is None:
        return 0.0
    try:
        _cooldown_seconds, _cooldown_source, _skip_reason = (
            await _apply_codex_auto_agent_alibaba_token_plan_account_cooldown(
                candidate={
                    "provider": _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
                    "subscription_identity": subscription_identity,
                },
                cooldown_seconds=0.0,
                cooldown_state_source=None,
                skip_reason=None,
                get_active_cooldown_state=_cooldown_state._get_codex_auto_agent_active_cooldown_state,
            )
        )
    except Exception:
        return 0.0
    if not isinstance(_cooldown_seconds, (int, float)) or isinstance(
        _cooldown_seconds, bool
    ):
        return 0.0
    if not math.isfinite(float(_cooldown_seconds)) or float(_cooldown_seconds) <= 0:
        return 0.0
    return float(_cooldown_seconds)


async def alibaba_token_plan_direct_route_admission(
    model: str,
) -> dict[str, Any]:
    """Admit or block one explicit ``alibaba_token_plan/<model>`` Codex route.

    Block only on fresh exact-account exhaustion or an active hashed-account
    cooldown. Unknown, stale, missing, or mismatched identity still calls the
    named model. Never reroute to another provider.
    """

    identity = _alibaba_direct_route_subscription_identity(
        resolve_alibaba_token_plan_subscription_identity()
    )
    if identity is None:
        return _alibaba_direct_route_decision(
            model=model,
            subscription_identity=None,
            exhausted=False,
            cooldown_seconds=0.0,
        )
    observation, windows = _alibaba_token_plan_quota_evidence(
        subscription_identity=identity,
    )
    exhausted = observation is None and bool(windows)
    cooldown_seconds = await _alibaba_direct_route_account_cooldown_seconds(
        identity
    )
    return _alibaba_direct_route_decision(
        model=model,
        subscription_identity=identity,
        exhausted=exhausted,
        cooldown_seconds=cooldown_seconds,
    )


def _attach_alibaba_token_plan_quota_state(
    state: dict[str, Any],
    *,
    state_manager: Optional[Any] = None,
    now_epoch: Optional[float] = None,
) -> dict[str, Any]:
    candidate = state.get("candidate")
    if not isinstance(candidate, dict):
        return state
    if (
        candidate.get("provider") != _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER
        or state.get("skip_reason") is not None
    ):
        return state
    observation, windows = _alibaba_token_plan_quota_evidence(
        state_manager=state_manager,
        now_epoch=now_epoch,
        subscription_identity=subscription_identity_for_candidate(candidate),
    )
    if observation is None:
        if windows:
            state["quota_windows"] = windows
            state["quota_exhausted_windows"] = windows
            state["skip_reason"] = "quota_exhausted"
            state["cooldown_state_source"] = "normalized_quota_observation"
        return state
    state["alibaba_token_plan_quota_observation"] = observation
    state["quota_windows"] = windows
    window_ages = observation.get("window_ages")
    if isinstance(window_ages, list):
        state["quota_window_ages"] = window_ages
    freshness_status = observation.get("freshness_status")
    if isinstance(freshness_status, str):
        state["quota_freshness_status"] = freshness_status
    missing_required_windows = observation.get("missing_required_windows")
    if isinstance(missing_required_windows, list):
        state["quota_missing_required_windows"] = missing_required_windows
    aggregate_age = observation.get("observation_age_seconds")
    if isinstance(aggregate_age, (int, float)) and not isinstance(aggregate_age, bool):
        state["quota_snapshot_age_seconds"] = round(float(aggregate_age), 3)
    state["quota_remaining_pct"] = min(
        float(window["remaining_pct"]) for window in windows
    )
    exhausted = [window for window in windows if window.get("exhausted")]
    if exhausted:
        state["quota_exhausted_windows"] = exhausted
        state["skip_reason"] = "quota_exhausted"
        state["cooldown_state_source"] = "normalized_quota_observation"
    return state


def _alibaba_token_plan_positive_windows_can_clear_account_cooldown(
    evidence: Mapping[str, Any],
    *,
    now_epoch: float,
) -> bool:
    """A lone positive window does not clear the account cooldown.

    Required siblings that are missing or not fresh keep the cooldown. Callers
    that only see the present `windows` list would otherwise treat that partial
    snapshot as a complete positive family.
    """
    if evidence.get("freshness_status") != "fresh":
        return False
    missing_required_windows = evidence.get("missing_required_windows")
    if isinstance(missing_required_windows, list) and missing_required_windows:
        return False
    windows = evidence.get("windows")
    if not isinstance(windows, list) or not windows:
        return False
    return all(
        isinstance(window, dict)
        and not window.get("exhausted")
        and isinstance(window.get("remaining_pct"), (int, float))
        and not isinstance(window.get("remaining_pct"), bool)
        and float(window["remaining_pct"]) > 0.0
        and isinstance(window.get("expected_reset_at"), (int, float))
        and not isinstance(window.get("expected_reset_at"), bool)
        and math.isfinite(float(window["expected_reset_at"]))
        and float(window["expected_reset_at"]) > now_epoch
        for window in windows
    )


async def _clear_alibaba_token_plan_account_quota_cooldown(
    evidence: Mapping[str, Any],
    *,
    delete_durable: bool = True,
) -> bool:
    windows = evidence.get("windows")
    if not isinstance(windows, list) or not windows:
        return False
    # Callers that only inspect `windows` can mistake one positive window for
    # a complete family. A missing required window keeps the cooldown.
    freshness_status = evidence.get("freshness_status")
    if freshness_status not in (None, "fresh"):
        return False
    missing_required_windows = evidence.get("missing_required_windows")
    if isinstance(missing_required_windows, list) and missing_required_windows:
        return False
    if any(
        window.get("exhausted")
        or float(window.get("remaining_pct", -1)) <= 0
        for window in windows
    ):
        return False
    cooldown_key = alibaba_token_plan_account_quota_cooldown_key(
        str(evidence.get("subscription_identity") or evidence.get("account_hash") or "")
    )
    if cooldown_key is None:
        return False
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state import (
        clear_alias_family_cooldown_state,
    )

    result = await clear_alias_family_cooldown_state(
        alias_family="codex",
        canonical_aliases=[_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY],
        cooldown_keys=[cooldown_key],
        delete_durable=delete_durable,
    )
    return bool(result)


def _zai_coding_plan_quota_number(value: Any) -> Optional[float]:
    """Parse a persisted quota number without rounding it to a whole percent."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _zai_coding_plan_control_remaining_pct(
    *,
    remaining_pct: Optional[float],
    quota_type: str,
    quota_limit: Optional[float],
    quota_remaining: Optional[float],
) -> Optional[float]:
    """Use absolute CREDIT_LIMIT remaining; keep other windows on their percent."""
    if quota_type == "credits" and quota_remaining is not None and quota_remaining >= 0.0:
        if quota_remaining == 0.0:
            return 0.0
        if quota_limit is not None and quota_limit > 0.0:
            return max(0.0, min(100.0, quota_remaining / quota_limit * 100.0))
    if remaining_pct is None or not 0.0 <= remaining_pct <= 100.0:
        return None
    return remaining_pct


def _zai_coding_plan_quota_exhausted(remaining_pct: float) -> bool:
    """0% remaining is exhausted. Any positive fraction stays available."""
    return remaining_pct <= 0.0


def _zai_generation_window_healthy(window: Any) -> bool:
    """True when one 5h or 7d window has remaining_pct strictly above 0."""
    if not isinstance(window, Mapping):
        return False
    period = str(window.get("quota_period") or window.get("window") or "").strip()
    if period not in _ZAI_CODING_PLAN_QUOTA_WINDOWS:
        return False
    remaining_pct = window.get("remaining_pct")
    if isinstance(remaining_pct, bool) or not isinstance(remaining_pct, (int, float)):
        return False
    if not math.isfinite(float(remaining_pct)):
        return False
    return not _zai_coding_plan_quota_exhausted(float(remaining_pct))


def active_zai_account_quota_publication(
    *,
    state_manager: Any = None,
) -> tuple[str | None, float | None]:
    """Generation recorded on the still-active shared Z.AI account cooldown.

    Returns ``(None, None)`` when that cooldown is absent or expired, so a
    healthy generation can clear a cooldown that is no longer in force.
    """

    manager = state_manager or alias_routing_state
    family = manager.family("codex")
    return family.active_cooldown_publication(
        _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
    )


def causing_zai_account_quota_generation(
    *,
    state_manager: Any = None,
    now_epoch: float | None = None,
) -> tuple[str | None, float | None]:
    """Newest complete cached generation that a live quota failure publishes.

    Reads the observations already hydrated for routing. A failure candidate
    does not carry a generation id. Exhausted windows still identify the
    generation: a 1308-1317 publish happens because that generation is
    exhausted, so the healthy-only evidence view is not the source.
    """

    manager = state_manager or alias_routing_state
    if _get_codex_quota_observation_environment is None:
        return None, None
    try:
        configured_environment = str(_get_codex_quota_observation_environment() or "").strip()
    except Exception:
        return None, None
    if not configured_environment:
        return None, None
    now = time.time() if now_epoch is None else float(now_epoch)
    with manager._normalized_quota_observations_lock:
        cached = [
            dict(observation)
            for key, observation in manager._normalized_quota_observations.items()
            if (
                key[0] == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER
                and key[4] == configured_environment
                and observation.get("source") == _ZAI_CODING_PLAN_QUOTA_SOURCE
            )
        ]
    newest_at_by_generation: dict[str, float] = {}
    complete_by_generation: dict[str, bool] = {}
    for observation in cached:
        evidence = observation.get("evidence")
        if not isinstance(evidence, Mapping):
            continue
        generation_id = str(evidence.get("generation_id") or "").strip()
        if not generation_id or evidence.get("generation_complete") is not True:
            complete_by_generation[generation_id] = False
            continue
        observed_at = manager._quota_observation_timestamp(observation.get("observed_at"))
        if (
            observed_at is None
            or now < observed_at
            or now - observed_at > _ZAI_CODING_PLAN_QUOTA_MAX_AGE_SECONDS
        ):
            complete_by_generation[generation_id] = False
            continue
        complete_by_generation.setdefault(generation_id, True)
        previous = newest_at_by_generation.get(generation_id)
        if previous is None or observed_at > previous:
            newest_at_by_generation[generation_id] = observed_at
    candidates = [
        generation_id
        for generation_id, complete in complete_by_generation.items()
        if complete and generation_id in newest_at_by_generation
    ]
    if not candidates:
        return None, None
    selected = max(candidates, key=lambda generation_id: (newest_at_by_generation[generation_id], generation_id))
    return selected, newest_at_by_generation[selected]


def stamp_zai_account_quota_publication_for_plan(
    plan: Any,
    *,
    state_manager: Any = None,
) -> None:
    """Stamp the cached generation when a plan publishes the shared account cooldown.

    The live publisher identifies that plan by ``memory_keys``. It does not
    read candidate generation fields. Any other plan is ignored.
    """

    memory_keys = tuple(getattr(plan, "memory_keys", ()) or ())
    if memory_keys != (_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,):
        return
    generation_id, observed_at = causing_zai_account_quota_generation(
        state_manager=state_manager,
    )
    if (
        isinstance(generation_id, str)
        and generation_id.strip()
        and isinstance(observed_at, (int, float))
        and not isinstance(observed_at, bool)
    ):
        record_zai_account_quota_publication(
            generation_id=generation_id,
            observed_at=float(observed_at),
            state_manager=state_manager,
        )


def record_zai_account_quota_publication(
    *,
    generation_id: str,
    observed_at: float,
    state_manager: Any = None,
) -> None:
    """Stamp the generation that published the shared Z.AI account cooldown."""

    manager = state_manager or alias_routing_state
    family = manager.family("codex")
    family.record_cooldown_publication(
        _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
        generation_id=generation_id,
        observed_at=observed_at,
    )


def zai_generation_can_clear_cooldown(
    generation: Mapping,
    *,
    active_generation_id: str | None,
    active_observed_at: float | None,
) -> bool:
    """Whether one complete generation may clear the shared account cooldown.

    Requires a non-empty generation id, ``generation_complete``,
    ``recovery_bearing``, a non-empty account hash, and healthy 5h and 7d
    windows (``remaining_pct`` > 0; 0.0 cannot clear, 0.01 can). A legacy
    row with no generation id, an incomplete generation, or a
    non-recovery-bearing generation cannot clear. When
    ``active_generation_id`` names a different generation, this generation
    clears only if its ``observed_at`` is strictly newer. The same id may
    clear again while it is still recovery-bearing.
    """

    generation_id = generation.get("generation_id")
    if not isinstance(generation_id, str) or not generation_id.strip():
        return False
    if generation.get("generation_complete") is not True:
        return False
    if generation.get("recovery_bearing") is not True:
        return False
    account_hash = str(generation.get("account_hash") or "").strip()
    if not account_hash:
        return False
    windows = generation.get("windows")
    if not isinstance(windows, Mapping):
        window_list = windows if isinstance(windows, list) else None
        if window_list is None:
            return False
        windows = {
            str(window.get("quota_period") or window.get("window") or "").strip(): window
            for window in window_list
            if isinstance(window, Mapping)
        }
    if set(windows) != set(_ZAI_CODING_PLAN_QUOTA_WINDOWS):
        return False
    if any(not _zai_generation_window_healthy(windows[period]) for period in _ZAI_CODING_PLAN_QUOTA_WINDOWS):
        return False
    if active_generation_id and active_generation_id != generation_id:
        observed_at = generation.get("observed_at")
        if isinstance(observed_at, bool) or not isinstance(observed_at, (int, float)):
            return False
        if active_observed_at is None or not isinstance(active_observed_at, (int, float)):
            return False
        if not math.isfinite(float(observed_at)) or not math.isfinite(float(active_observed_at)):
            return False
        if float(observed_at) <= float(active_observed_at):
            return False
    return True


def publish_zai_account_cooldown_telemetry(
    plan: Any,
    *,
    published_keys: tuple[str, ...],
    published_scope: str,
) -> dict:
    """Whether published cooldown telemetry matches the applied plan.

    ``agrees`` is true only when the published keys equal ``plan.memory_keys``,
    the published scope equals ``plan.applied_scope``, and the plan's durable
    keys equal its memory keys.
    """

    memory_keys = tuple(getattr(plan, "memory_keys", ()) or ())
    durable_keys = tuple(getattr(plan, "durable_keys", ()) or ())
    applied_scope = str(getattr(plan, "applied_scope", "") or "")
    agrees = (
        tuple(published_keys) == memory_keys
        and published_scope == applied_scope
        and durable_keys == memory_keys
    )
    return {
        "agrees": agrees,
        "memory_keys": memory_keys,
        "applied_scope": applied_scope,
    }


def _zai_coding_plan_quota_observation_from_row(
    row: Any,
    *,
    expected_environment: str,
    now_epoch: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Normalize one already-ingested Z.AI observation row.

    Durable observation loading belongs to the existing observation ingestion
    path. This parser is deliberately provider-bound and fail-closed so the
    normalized cache cannot accept evidence from another lane or identity
    source.
    """
    try:
        values = dict(row)
    except Exception:
        return None
    environment = str(values.get("environment") or "").strip()
    if not environment or environment != expected_environment:
        return None
    evidence = _codex_oauth_quota_json_mapping(values.get("evidence"))
    evidence_environment = str(evidence.get("environment") or "").strip()
    account_hash = str(values.get("account_hash") or "").strip()
    if (
        evidence_environment != expected_environment
        or values.get("provider") != _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER
        or values.get("client") != _ZAI_CODING_PLAN_QUOTA_CLIENT
        or values.get("source") != _ZAI_CODING_PLAN_QUOTA_SOURCE
        or evidence.get("account_hash") != account_hash
        or evidence.get("customerId_sha256") != account_hash
        or evidence.get("account_identity_source") != _ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE
        or evidence.get("telemetry_status") != "valid"
        or evidence.get("fresh") is not True
        or evidence.get("complete") is not True
        or evidence.get("health_status") != "healthy"
        or not account_hash
    ):
        return None
    row_window = str(values.get("quota_period") or "").strip()
    evidence_window = str(evidence.get("window") or "").strip()
    evidence_period = str(evidence.get("quota_period") or "").strip()
    if (
        not evidence_window
        or evidence_window != row_window
        or (evidence_period and evidence_period != row_window)
        or row_window not in _ZAI_CODING_PLAN_QUOTA_WINDOWS
    ):
        return None
    quota_type = str(values.get("quota_type") or "").strip().lower()
    if (
        quota_type not in _ZAI_CODING_PLAN_QUOTA_TYPES
        or values.get("quota_key") != f"zai_coding_plan_{row_window}:{quota_type}"
    ):
        return None
    observed_at = alias_routing_state._quota_observation_timestamp(values.get("observed_at"))
    expected_reset_at = alias_routing_state._quota_observation_timestamp(values.get("expected_reset_at"))
    remaining_pct = _zai_coding_plan_control_remaining_pct(
        remaining_pct=_zai_coding_plan_quota_number(values.get("remaining_pct")),
        quota_type=quota_type,
        quota_limit=_zai_coding_plan_quota_number(values.get("quota_limit")),
        quota_remaining=_zai_coding_plan_quota_number(values.get("quota_remaining")),
    )
    if observed_at is None or remaining_pct is None:
        return None
    now = time.time() if now_epoch is None else float(now_epoch)
    if now < observed_at or now - observed_at > _ZAI_CODING_PLAN_QUOTA_MAX_AGE_SECONDS:
        return None
    if expected_reset_at is not None and expected_reset_at <= now:
        return None
    return {
        "provider": _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
        "client": _ZAI_CODING_PLAN_QUOTA_CLIENT,
        "model": values.get("model"),
        "account_hash": account_hash,
        "environment": environment,
        "quota_key": values.get("quota_key"),
        "quota_period": row_window,
        "quota_type": quota_type,
        "remaining_pct": remaining_pct,
        "observed_at": observed_at,
        "expected_reset_at": expected_reset_at,
        "status": "fresh",
        "exhausted": _zai_coding_plan_quota_exhausted(remaining_pct),
        "source": _ZAI_CODING_PLAN_QUOTA_SOURCE,
        "evidence": evidence,
    }


async def _hydrate_zai_coding_plan_quota_observations(
    *,
    state_manager: Optional[Any] = None,
) -> None:
    """Hydrate the newest complete Z.AI generation, not mixed latest keys."""
    await _hydrate_shared_account_quota_observations(
        provider=_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
        client=_ZAI_CODING_PLAN_QUOTA_CLIENT,
        source=_ZAI_CODING_PLAN_QUOTA_SOURCE,
        hydration_slot=_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_LANE_KEY,
        observation_from_row=_zai_coding_plan_quota_observation_from_row,
        label="Z.AI Coding Plan",
        state_manager=state_manager,
        rows_sql=_ZAI_CODING_PLAN_NEWEST_COMPLETE_GENERATION_SQL,
    )


def _zai_coding_plan_quota_evidence(
    *,
    state_manager: Optional[Any] = None,
    now_epoch: Optional[float] = None,
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve one complete, fresh, healthy, single-account cache view."""
    state_manager = state_manager or alias_routing_state
    if _get_codex_quota_observation_environment is None:
        return None, []
    try:
        configured_environment = str(_get_codex_quota_observation_environment() or "").strip()
    except Exception:
        return None, []
    if not configured_environment:
        return None, []
    now = time.time() if now_epoch is None else float(now_epoch)
    with state_manager._normalized_quota_observations_lock:
        cached = [
            dict(observation)
            for key, observation in state_manager._normalized_quota_observations.items()
            if (
                key[0] == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER
                and key[4] == configured_environment
                and observation.get("source") == _ZAI_CODING_PLAN_QUOTA_SOURCE
            )
        ]
    usable: list[dict[str, Any]] = []
    for observation in cached:
        observed_at = state_manager._quota_observation_timestamp(observation.get("observed_at"))
        period = str(observation.get("quota_period") or "").strip()
        quota_type = str(observation.get("quota_type") or "").strip().lower()
        account_hash = str(observation.get("account_hash") or "").strip()
        quota_key = str(observation.get("quota_key") or "").strip()
        remaining_pct = observation.get("remaining_pct")
        evidence = _codex_oauth_quota_json_mapping(observation.get("evidence"))
        evidence_environment = str(evidence.get("environment") or "").strip()
        if (
            observed_at is None
            or now < observed_at
            or now - observed_at > _ZAI_CODING_PLAN_QUOTA_MAX_AGE_SECONDS
            or period not in _ZAI_CODING_PLAN_QUOTA_WINDOWS
            or quota_type not in _ZAI_CODING_PLAN_QUOTA_TYPES
            or quota_key != f"zai_coding_plan_{period}:{quota_type}"
            or not account_hash
            or observation.get("client") != _ZAI_CODING_PLAN_QUOTA_CLIENT
            or str(observation.get("environment") or "").strip() != configured_environment
            or evidence_environment != configured_environment
            or evidence.get("account_hash") != account_hash
            or evidence.get("customerId_sha256") != account_hash
            or evidence.get("account_identity_source") != _ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE
            or evidence.get("telemetry_status") != "valid"
            or evidence.get("fresh") is not True
            or evidence.get("complete") is not True
            or evidence.get("health_status") != "healthy"
            or observation.get("status") != "fresh"
            or observation.get("exhausted") not in {True, False}
            or isinstance(remaining_pct, bool)
            or not isinstance(remaining_pct, (int, float))
            or not math.isfinite(float(remaining_pct))
            or not 0.0 <= float(remaining_pct) <= 100.0
            or observation.get("exhausted") is not (float(remaining_pct) <= 0.0)
        ):
            continue
        reset_at = state_manager._quota_observation_timestamp(observation.get("expected_reset_at"))
        if reset_at is not None and reset_at <= now:
            continue
        usable.append(
            {
                **observation,
                "provider": _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
                "client": _ZAI_CODING_PLAN_QUOTA_CLIENT,
                "account_hash": account_hash,
                "environment": configured_environment,
                "quota_period": period,
                "quota_type": quota_type,
                "observed_at": observed_at,
                "expected_reset_at": reset_at,
                "remaining_pct": float(remaining_pct),
                "source": _ZAI_CODING_PLAN_QUOTA_SOURCE,
            }
        )
    account_hashes = {str(observation["account_hash"]).strip() for observation in usable}
    if not usable or len(account_hashes) != 1:
        return None, []
    by_window: dict[str, list[dict[str, Any]]] = {}
    for observation in usable:
        by_window.setdefault(observation["quota_period"], []).append(observation)
    if set(by_window) != set(_ZAI_CODING_PLAN_QUOTA_WINDOWS):
        return None, []
    # Multiple components in one window aggregate conservatively for quota
    # state. Clearance still requires one complete generation below; mixing
    # the latest 5h row of generation A with the latest 7d row of generation
    # B must not look healthy.
    windows = [
        _aggregate_zai_coding_plan_window_components(by_window[period])
        for period in sorted(by_window)
    ]
    generation_ids = {
        str(observation.get("evidence", {}).get("generation_id") or "").strip()
        for observation in usable
        if isinstance(observation.get("evidence"), Mapping)
        and str(observation.get("evidence", {}).get("generation_id") or "").strip()
    }
    generation_id = next(iter(generation_ids)) if len(generation_ids) == 1 else ""
    generation_complete = bool(generation_id) and all(
        observation.get("evidence", {}).get("generation_complete") is True
        for observation in usable
        if isinstance(observation.get("evidence"), Mapping)
    )
    recovery_bearing = bool(generation_id) and generation_complete and all(
        observation.get("evidence", {}).get("recovery_bearing") is True
        and observation.get("exhausted") is not True
        for observation in usable
    )
    observed_at = max(float(window["observed_at"]) for window in windows)
    exhausted = [window for window in windows if window.get("exhausted") is True]
    evidence = {
        "provider": _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
        "client": _ZAI_CODING_PLAN_QUOTA_CLIENT,
        "source": _ZAI_CODING_PLAN_QUOTA_SOURCE,
        "account_hash": next(iter(account_hashes)),
        "customerId_sha256": next(iter(account_hashes)),
        "account_identity_source": (_ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE),
        "environment": configured_environment,
        "telemetry_status": "valid",
        "fresh": True,
        "complete": True,
        "health_status": "healthy",
        "generation_id": generation_id or None,
        "generation_complete": generation_complete,
        "recovery_bearing": recovery_bearing,
        "observed_at": observed_at,
        "observation_age_seconds": max(0.0, now - observed_at),
        "windows": windows,
    }
    if exhausted:
        return None, exhausted
    if not generation_id or not generation_complete or not recovery_bearing:
        # Legacy and partial generations stay visible for state attachment
        # but cannot clear. Callers treat a missing generation_id as no clear.
        evidence["generation_complete"] = False
        evidence["recovery_bearing"] = False
        return evidence, windows
    return evidence, windows


def _aggregate_zai_coding_plan_window_components(
    components: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collapse one window's components. Any exhausted component exhausts it."""
    ordered = sorted(
        components,
        key=lambda component: float(component.get("observed_at") or 0.0),
    )
    latest = dict(ordered[-1])
    remaining_values = [
        float(component["remaining_pct"])
        for component in ordered
        if isinstance(component.get("remaining_pct"), (int, float))
        and not isinstance(component.get("remaining_pct"), bool)
    ]
    remaining_pct = min(remaining_values) if remaining_values else 0.0
    latest["remaining_pct"] = remaining_pct
    latest["exhausted"] = any(
        component.get("exhausted") is True or _zai_coding_plan_quota_exhausted(float(component["remaining_pct"]))
        for component in ordered
        if isinstance(component.get("remaining_pct"), (int, float))
        and not isinstance(component.get("remaining_pct"), bool)
    )
    latest["observed_at"] = max(float(component["observed_at"]) for component in ordered)
    return latest


def _attach_zai_coding_plan_quota_state(
    state: dict[str, Any],
    *,
    state_manager: Optional[Any] = None,
    now_epoch: Optional[float] = None,
) -> dict[str, Any]:
    candidate = state.get("candidate")
    if not isinstance(candidate, dict):
        return state
    if candidate.get("provider") != _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER or state.get("skip_reason") is not None:
        return state
    observation, windows = _zai_coding_plan_quota_evidence(
        state_manager=state_manager,
        now_epoch=now_epoch,
    )
    if observation is None:
        if windows:
            state["quota_windows"] = windows
            state["quota_exhausted_windows"] = windows
            state["skip_reason"] = "quota_exhausted"
            state["cooldown_state_source"] = "normalized_quota_observation"
        return state
    state["zai_coding_plan_quota_observation"] = observation
    state["quota_windows"] = windows
    state["quota_snapshot_age_seconds"] = round(
        float(observation["observation_age_seconds"]),
        3,
    )
    state["quota_remaining_pct"] = min(float(window["remaining_pct"]) for window in windows)
    return state


async def _clear_zai_coding_plan_account_quota_cooldown(
    evidence: Mapping[str, Any],
    *,
    delete_durable: bool = True,
    active_generation_id: str | None = None,
    active_observed_at: float | None = None,
) -> bool:
    generation_id = evidence.get("generation_id")
    if (
        not isinstance(generation_id, str)
        or not generation_id.strip()
        or evidence.get("generation_complete") is not True
        or evidence.get("recovery_bearing") is not True
    ):
        return False
    if (
        evidence.get("provider") != _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER
        or evidence.get("client") != _ZAI_CODING_PLAN_QUOTA_CLIENT
        or evidence.get("source") != _ZAI_CODING_PLAN_QUOTA_SOURCE
        or evidence.get("customerId_sha256") != evidence.get("account_hash")
        or evidence.get("account_identity_source") != _ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE
        or evidence.get("telemetry_status") != "valid"
        or evidence.get("fresh") is not True
        or evidence.get("complete") is not True
        or evidence.get("health_status") != "healthy"
    ):
        return False
    windows = evidence.get("windows")
    account_hash = str(evidence.get("account_hash") or "").strip()
    environment = str(evidence.get("environment") or "").strip()
    if (
        not isinstance(windows, list)
        or len(windows) != len(_ZAI_CODING_PLAN_QUOTA_WINDOWS)
        or not account_hash
        or not environment
        or _get_codex_quota_observation_environment is None
    ):
        return False
    try:
        configured_environment = str(_get_codex_quota_observation_environment() or "").strip()
    except Exception:
        return False
    if not configured_environment or environment != configured_environment:
        return False
    now = time.time()
    seen_windows: set[str] = set()
    for window in windows:
        if not isinstance(window, Mapping):
            return False
        window_evidence = _codex_oauth_quota_json_mapping(window.get("evidence"))
        period = str(window.get("quota_period") or "").strip()
        quota_type = str(window.get("quota_type") or "").strip().lower()
        remaining_pct = window.get("remaining_pct")
        reset_at = window.get("expected_reset_at")
        observed_at = alias_routing_state._quota_observation_timestamp(window.get("observed_at"))
        if (
            period not in _ZAI_CODING_PLAN_QUOTA_WINDOWS
            or period in seen_windows
            or quota_type not in _ZAI_CODING_PLAN_QUOTA_TYPES
            or window.get("quota_key") != f"zai_coding_plan_{period}:{quota_type}"
            or str(window.get("account_hash") or "").strip() != account_hash
            or str(window.get("environment") or "").strip() != configured_environment
            or window.get("client", _ZAI_CODING_PLAN_QUOTA_CLIENT) != _ZAI_CODING_PLAN_QUOTA_CLIENT
            or window.get("source") != _ZAI_CODING_PLAN_QUOTA_SOURCE
            or window_evidence.get("environment") != configured_environment
            or window_evidence.get("account_hash") != account_hash
            or window_evidence.get("customerId_sha256") != account_hash
            or window_evidence.get("account_identity_source") != _ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE
            or window_evidence.get("telemetry_status") != "valid"
            or window_evidence.get("fresh") is not True
            or window_evidence.get("complete") is not True
            or window_evidence.get("health_status") != "healthy"
            or window.get("status") != "fresh"
            or window.get("exhausted") is not False
            or isinstance(remaining_pct, bool)
            or not isinstance(remaining_pct, (int, float))
            or not math.isfinite(float(remaining_pct))
            or float(remaining_pct) <= 0.0
            or observed_at is None
            or now < observed_at
            or now - observed_at > _ZAI_CODING_PLAN_QUOTA_MAX_AGE_SECONDS
        ):
            return False
        if reset_at is None:
            if not (period == "5h" and quota_type == "credits"):
                return False
        elif (
            isinstance(reset_at, bool)
            or not isinstance(reset_at, (int, float))
            or not math.isfinite(float(reset_at))
            or float(reset_at) <= now
        ):
            return False
        seen_windows.add(period)
    if seen_windows != _ZAI_CODING_PLAN_QUOTA_WINDOWS:
        return False
    observed_at = evidence.get("observed_at")
    if observed_at is None:
        observed_at = max(
            alias_routing_state._quota_observation_timestamp(window.get("observed_at")) or 0.0
            for window in windows
            if isinstance(window, Mapping)
        )
    generation = {
        "generation_id": generation_id,
        "generation_complete": True,
        "recovery_bearing": True,
        "account_hash": account_hash,
        "observed_at": observed_at,
        "windows": {
            str(window.get("quota_period") or "").strip(): window
            for window in windows
            if isinstance(window, Mapping)
        },
    }
    if not zai_generation_can_clear_cooldown(
        generation,
        active_generation_id=active_generation_id,
        active_observed_at=active_observed_at,
    ):
        return False
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state import (
        clear_alias_family_cooldown_state,
    )

    result = await clear_alias_family_cooldown_state(
        alias_family="codex",
        canonical_aliases=[_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_LANE_KEY],
        cooldown_keys=[_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY],
        delete_durable=delete_durable,
    )
    return bool(result)


# ---------------------------------------------------------------------------
# Candidate lookup
# ---------------------------------------------------------------------------


def _find_codex_auto_agent_candidate(
    provider: Any,
    model: Any,
    *,
    alias_model: str,
    client_product_label: Optional[str] = None,
    request: Request,
) -> Optional[dict[str, Any]]:
    candidates: Sequence[dict[str, Any]] = _resolve_aawm_alias_selection_enumeration(
        request,
        alias_model,
        ingress="codex",
        client_product_label=client_product_label,
    ).candidates
    for candidate in candidates:
        if candidate["provider"] == provider and candidate["model"] == model:
            return dict(candidate)
    return None


_MANAGED_DIRECT_OPENAI_AFFINITY_ROUTE_FAMILIES = frozenset(
    {
        "codex_responses",
        "codex_oauth",
        "openai_responses",
    }
)


def _hosted_provider_from_candidate_or_affinity(payload: Mapping[str, Any]) -> str:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as _sa,
    )

    explicit = payload.get("hosted_provider")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    return _sa._hosted_provider_from_attributes(payload)


def _route_families_compatible_for_affinity(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> bool:
    left_rf = left.get("route_family")
    right_rf = right.get("route_family")
    if left_rf in (None, "") or right_rf in (None, ""):
        return True
    if left_rf == right_rf:
        return True
    left_norm = str(left_rf).strip().lower()
    right_norm = str(right_rf).strip().lower()
    if left_norm == right_norm:
        return True
    if (
        left_norm in _MANAGED_DIRECT_OPENAI_AFFINITY_ROUTE_FAMILIES
        and right_norm in _MANAGED_DIRECT_OPENAI_AFFINITY_ROUTE_FAMILIES
    ):
        return True
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as _sa,
    )

    return bool(_sa._managed_direct_openai_owner_shapes_are_equivalent(left, right))


def _find_codex_auto_agent_affinity_candidate(
    affinity: dict[str, Any],
    *,
    alias_model: str,
    client_product_label: Optional[str],
    request: Request,
) -> Optional[dict[str, Any]]:
    """Resolve a pinned candidate without applying new-request eligibility gates.

    Snapshot-established affinity is checked against the captured snapshot's
    full alias membership so schedule-only changes do not evict an in-flight
    continuation. OPENAI-020: same hosted_provider is enough; model and OpenAI
    account are mutable last-used attributes.
    """
    affinity_host = _hosted_provider_from_candidate_or_affinity(affinity)
    same_host: list[dict[str, Any]] = []
    same_host_compatible_route: list[dict[str, Any]] = []
    for candidate in _select_snapshot_candidates(
        alias_model,
        ingress="codex",
        client_product_label=client_product_label,
        request=request,
        include_out_of_schedule=True,
    ):
        if _hosted_provider_from_candidate_or_affinity(candidate) != affinity_host:
            continue
        copied = dict(candidate)
        same_host.append(copied)
        if _route_families_compatible_for_affinity(candidate, affinity):
            same_host_compatible_route.append(copied)
    if affinity.get("affinity_state_source") == "issued_reasoning_proof":
        return next(
            (
                candidate
                for candidate in same_host
                if _aawm_selection._candidate_matches_issued_reasoning_producer(
                    candidate, affinity
                )
            ),
            None,
        )
    pool = same_host_compatible_route or same_host
    if not pool:
        return None
    affinity_model = affinity.get("model")
    for candidate in pool:
        if candidate.get("model") == affinity_model:
            return dict(candidate)
    if _codex_oauth_affinity_is_authenticated_token(affinity):
        return None
    return dict(pool[0])


def _find_anthropic_auto_agent_candidate(
    provider: Any,
    model: Any,
    *,
    alias_model: str,
    client_product_label: Optional[str] = None,
    request: Request,
) -> Optional[dict[str, Any]]:
    candidates = _resolve_aawm_alias_selection_enumeration(
        request,
        alias_model,
        ingress="anthropic",
        client_product_label=client_product_label,
    ).candidates
    for candidate in candidates:
        if candidate["provider"] == provider and candidate["model"] == model:
            return dict(candidate)
    return None


def _find_anthropic_auto_agent_affinity_candidate(
    affinity: dict[str, Any],
    *,
    alias_model: str,
    client_product_label: Optional[str],
    request: Request,
) -> Optional[dict[str, Any]]:
    """Resolve a pinned Anthropic candidate without applying new-request eligibility gates.

    Mirrors _find_codex_auto_agent_affinity_candidate: snapshot-established
    affinity is checked against the active snapshot's full alias membership so
    schedule/TUI-only changes do not evict an in-flight continuation.
    """
    for candidate in _select_snapshot_candidates(
        alias_model,
        ingress="anthropic",
        client_product_label=client_product_label,
        request=request,
        include_out_of_schedule=True,
    ):
        if (
            candidate["provider"] == affinity.get("provider")
            and candidate["model"] == affinity.get("model")
            and candidate.get("route_family") == affinity.get("route_family")
        ):
            return dict(candidate)
    return None


def _candidate_uses_codex_oauth(
    candidate: Optional[dict[str, Any]],
) -> bool:
    return bool(
        isinstance(candidate, dict)
        and candidate.get("provider") == _CODEX_AUTO_AGENT_NATIVE_PROVIDER
        and candidate.get("route_family")
        in {
            "codex_responses",
            "anthropic_openai_responses_adapter",
        }
    )


def _candidate_uses_xai_oauth(
    candidate: Optional[dict[str, Any]],
) -> bool:
    return bool(
        isinstance(candidate, dict)
        and candidate.get("provider") == _CODEX_AUTO_AGENT_XAI_PROVIDER
        and candidate.get("route_family")
        in {
            "codex_xai_oauth_responses_adapter",
            "anthropic_xai_oauth_responses_adapter",
            "codex_auto_agent_xai_oauth_responses",
        }
    )


def _is_codex_oauth_account_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    return bool(
        _candidate_uses_codex_oauth(candidate)
        and isinstance(candidate, dict)
        and candidate.get("codex_oauth_account_label")
        and candidate.get("codex_oauth_account_hash")
        and candidate.get("codex_oauth_lane_key")
    )


def _is_xai_oauth_account_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    return bool(
        _candidate_uses_xai_oauth(candidate)
        and isinstance(candidate, dict)
        and candidate.get("xai_oauth_account_label")
        and candidate.get("xai_oauth_account_hash")
        and candidate.get("xai_oauth_scope_identity")
        and candidate.get("xai_oauth_lane_key")
    )


def _affinity_pins_account_identity(
    affinity: Optional[Mapping[str, Any]],
) -> bool:
    if not isinstance(affinity, Mapping):
        return False
    return any(
        str(affinity.get(field) or "").strip()
        for field in (
            "codex_oauth_account_label",
            "codex_oauth_account_hash",
            "codex_oauth_lane_key",
            "xai_oauth_account_label",
            "xai_oauth_account_hash",
            "xai_oauth_scope_identity",
            "xai_oauth_lane_key",
        )
    )


def _owned_session_owner_record_pins_account_identity(
    session_owner_record: Any,
    affinity: Optional[Mapping[str, Any]],
) -> bool:
    sa = _session_affinity_mod()
    return bool(
        isinstance(session_owner_record, Mapping)
        and sa._record_state(session_owner_record) == "owned"
        and isinstance(affinity, Mapping)
        and affinity.get("affinity_state_source") == "session_owner"
        and _affinity_pins_account_identity(affinity)
    )


def _affinity_pins_xai_oauth_account_identity(
    affinity: Optional[Mapping[str, Any]],
) -> bool:
    if not isinstance(affinity, Mapping):
        return False
    return any(
        str(affinity.get(field) or "").strip()
        for field in (
            "xai_oauth_account_label",
            "xai_oauth_account_hash",
            "xai_oauth_scope_identity",
            "xai_oauth_lane_key",
        )
    )


def _affinity_account_lane(
    affinity: Optional[Mapping[str, Any]],
) -> Optional[str]:
    if not isinstance(affinity, Mapping):
        return None
    for field in ("xai_oauth_lane_key", "codex_oauth_lane_key"):
        value = affinity.get(field)
        if isinstance(value, str) and value:
            return value
    return None


def _attach_account_bound_selection_metadata(
    selection: dict[str, Any],
    *,
    has_account_bound_state: bool,
    affinity: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    selection["has_account_bound_state"] = bool(has_account_bound_state)
    selection["account_bound_classification"] = "account_bound" if has_account_bound_state else "unbound"
    if not has_account_bound_state:
        return selection
    candidate = selection.get("candidate")
    lane = None
    if isinstance(affinity, Mapping):
        lane = _affinity_account_lane(affinity)
    if not lane and isinstance(candidate, Mapping):
        lane = candidate.get("xai_oauth_lane_key") or candidate.get("codex_oauth_lane_key")
    if lane:
        selection["account_bound_owner_lane"] = lane
    return selection


def _candidate_matches_affinity(
    candidate: dict[str, Any],
    affinity: dict[str, Any],
) -> bool:
    if (
        affinity.get("affinity_state_source") == "issued_reasoning_proof"
        and not _aawm_selection._candidate_matches_issued_reasoning_producer(
            candidate, affinity
        )
    ):
        return False
    candidate_host = _hosted_provider_from_candidate_or_affinity(candidate)
    affinity_host = _hosted_provider_from_candidate_or_affinity(affinity)
    if not candidate_host or candidate_host != affinity_host:
        return False
    if not _route_families_compatible_for_affinity(candidate, affinity):
        return False
    if _candidate_uses_xai_oauth(candidate) or (
        affinity.get("provider") == _CODEX_AUTO_AGENT_XAI_PROVIDER
        and affinity.get("route_family")
        in {
            "codex_xai_oauth_responses_adapter",
            "anthropic_xai_oauth_responses_adapter",
            "codex_auto_agent_xai_oauth_responses",
        }
    ):
        for field in (
            "xai_oauth_account_label",
            "xai_oauth_account_hash",
            "xai_oauth_scope_identity",
            "xai_oauth_lane_key",
        ):
            expected = str(affinity.get(field) or "").strip()
            if not expected or candidate.get(field) != expected:
                return False
        if _codex_oauth_affinity_is_authenticated_token(affinity):
            return candidate.get("model") == affinity.get("model")
        return True
    if _codex_oauth_affinity_is_authenticated_token(affinity):
        return candidate.get("model") == affinity.get("model")
    # OPENAI-020: model and OpenAI account are mutable on the same hosted
    # provider. Do not require candidate.model or account_label/hash/lane.
    return True


def _candidate_matches_issued_reasoning_producer(
    candidate: Mapping[str, Any], affinity: Mapping[str, Any]
) -> bool:
    return all(
        candidate.get(field) == affinity.get(field)
        for field in ("provider", "model", "route_family")
    )


def _codex_oauth_affinity_is_authenticated_token(
    affinity: Mapping[str, Any],
) -> bool:
    return affinity.get("affinity_state_source") == "authenticated_continuation_token"


def _apply_codex_oauth_inventory_affinity_policy(
    affinity: Optional[dict[str, Any]],
    *,
    account_bound: bool = False,
    inventory: Optional[CodexOAuthInventory] = None,
) -> Optional[dict[str, Any]]:
    if not isinstance(affinity, dict):
        return affinity
    if affinity.get("provider") != _CODEX_AUTO_AGENT_NATIVE_PROVIDER:
        return affinity
    if affinity.get("route_family") not in {
        "codex_responses",
        "anthropic_openai_responses_adapter",
    }:
        return affinity
    if inventory is None:
        return affinity
    routing = inventory.routing
    if not routing.accounts_are_interchangeable:
        return affinity
    adjusted = dict(affinity)
    if not (account_bound and _affinity_pins_account_identity(adjusted)):
        for field in (
            "codex_oauth_account_label",
            "codex_oauth_account_hash",
            "codex_oauth_lane_key",
        ):
            adjusted.pop(field, None)
    adjusted["codex_oauth_credential_affinity"] = "interchangeable"
    return adjusted


def _codex_oauth_quota_json_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        return {}
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return dict(decoded) if isinstance(decoded, Mapping) else {}


def _codex_oauth_quota_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if str(parsed) == str(value).strip() else None


def _codex_oauth_quota_observation_from_row(
    row: Any,
    *,
    expected_environment: Optional[str] = None,
) -> dict[str, Any]:
    try:
        values = dict(row)
    except Exception:
        return {}
    environment = str(values.get("environment") or "").strip()
    raw_provider_fields = _codex_oauth_quota_json_mapping(values.get("raw_provider_fields"))
    evidence = _codex_oauth_quota_json_mapping(values.get("evidence"))
    freshness = str(raw_provider_fields.get("freshness_state") or evidence.get("freshness_state") or "").strip().lower()
    remaining_pct = values.get("remaining_pct")
    try:
        exhausted = freshness == "fresh" and float(remaining_pct) <= 0
    except (TypeError, ValueError):
        exhausted = False
    return {
        "provider": values.get("provider"),
        "model": values.get("model"),
        "account_hash": values.get("account_hash"),
        "environment": environment,
        "quota_key": values.get("quota_key"),
        "quota_period": values.get("quota_period"),
        "quota_type": values.get("quota_type"),
        "limit_scope": (evidence.get("upstream_limit_scope") or raw_provider_fields.get("limit_scope")),
        # Preserve malformed duration evidence instead of treating it as absent.
        "window_minutes": raw_provider_fields.get("window_minutes"),
        "remaining_pct": remaining_pct,
        "observed_at": values.get("observed_at"),
        "expected_reset_at": values.get("expected_reset_at"),
        "status": freshness or None,
        "exhausted": exhausted,
        "source": values.get("source"),
        "evidence": evidence,
    }


async def _hydrate_codex_oauth_quota_observations(
    contexts: Sequence[dict[str, Any]], *, request: Request
) -> None:
    await _refresh_codex_oauth_quota_observations(contexts)
    _capture_codex_oauth_quota_evidence(contexts)
    if os.getenv("AAWM_LITELLM_ENVIRONMENT") != "litellm-alpha":
        return
    observations = await asyncio.gather(
        *(_refresh_alpha_codex_paid_credit_evidence(request, context) for context in contexts)
    )
    live_observations = [row for row in observations if row is not None]
    if live_observations:
        _capture_codex_oauth_quota_evidence(contexts, live_observations=live_observations)


async def _refresh_alpha_codex_paid_credit_evidence(
    request: Request, context: dict[str, Any]
) -> Optional[dict[str, Any]]:
    from .codex_oauth import (
        codex_oauth_pre_dispatch_auth_failure_phase,
        poll_alpha_codex_weekly_paid_credits,
    )

    weekly = context["quota_evidence"]["weekly"]
    if (
        context.get("auth_status") != "healthy"
        or not weekly
        or weekly.get("quota_family") != "overall"
        or weekly.get("remaining_pct") != 0
        or weekly.get("paid_credits")
    ):
        return None
    candidate = context["candidate"]
    try:
        return await poll_alpha_codex_weekly_paid_credits(
            request,
            account_label=candidate["codex_oauth_account_label"],
            account_hash=candidate["codex_oauth_account_hash"],
        )
    except HTTPException as exc:
        context.update(
            auth_status="degraded",
            skip_reason="auth_degraded",
            failure_phase=codex_oauth_pre_dispatch_auth_failure_phase(exc),
            attempted_provider_call=False,
        )
        return None


def _capture_codex_oauth_quota_evidence(
    contexts: Sequence[dict[str, Any]],
    *,
    live_observations: Sequence[dict[str, Any]] = (),
) -> None:
    now = time.time()
    environment = _codex_oauth_expected_quota_environment()
    try:
        runtime_environment = (
            _get_codex_quota_observation_environment() if _get_codex_quota_observation_environment is not None else None
        )
    except Exception:
        runtime_environment = None
    account_hashes = {context["candidate"].get("codex_oauth_account_hash") for context in contexts}
    with alias_routing_state._normalized_quota_observations_lock:
        observations = [
            {
                **observation,
                "quota_family": _codex_oauth_quota_observation_family(observation),
            }
            for key, observation in (alias_routing_state._normalized_quota_observations.items())
            if key[0] == _CODEX_AUTO_AGENT_NATIVE_PROVIDER and key[2] in account_hashes
        ]
    observations.extend(live_observations)
    horizon = _codex_oauth_quota_validity_horizon_seconds()
    for context in contexts:
        candidate = context["candidate"]
        context["quota_evidence"] = _codex_quota_balance.account_evidence(
            [row for row in observations if row.get("account_hash") == candidate.get("codex_oauth_account_hash")],
            family=(_codex_oauth_quota_family_for_model(candidate["model"]) if candidate.get("model") else None),
            environment=environment,
            runtime_environment=runtime_environment,
            now=now,
            horizon=horizon,
        )


async def _refresh_codex_oauth_quota_observations(
    contexts: Sequence[dict[str, Any]],
) -> None:
    if _get_codex_quota_observation_pool is None:
        return
    environment = _CODEX_OAUTH_QUOTA_SHARED_SCOPE
    account_hashes = tuple(
        dict.fromkeys(
            str(context.get("candidate", {}).get("codex_oauth_account_hash") or "").strip()
            for context in contexts
            if str(context.get("candidate", {}).get("codex_oauth_account_hash") or "").strip()
        )
    )
    due_account_hashes = alias_routing_state.codex_quota_hydration_due_account_hashes(
        account_hashes,
        environment=environment,
    )
    if not due_account_hashes:
        return

    async with alias_routing_state.codex_quota_hydration_lock:
        due_account_hashes = alias_routing_state.codex_quota_hydration_due_account_hashes(
            account_hashes,
            environment=environment,
        )
        if not due_account_hashes:
            return
        try:

            async def _fetch_rows() -> Any:
                pool = await _get_codex_quota_observation_pool()
                return await pool.fetch(
                    _CODEX_OAUTH_QUOTA_CURRENT_ROWS_SQL,
                    _CODEX_AUTO_AGENT_NATIVE_PROVIDER,
                    _CODEX_OAUTH_QUOTA_CLIENT,
                    _CODEX_OAUTH_QUOTA_SOURCE,
                    list(account_hashes),
                )

            rows = await asyncio.wait_for(
                _fetch_rows(),
                timeout=_CODEX_OAUTH_QUOTA_LOOKUP_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            alias_routing_state.defer_codex_quota_hydration(
                due_account_hashes,
                environment=environment,
                ttl_seconds=_CODEX_OAUTH_QUOTA_FAILURE_RETRY_SECONDS,
            )
            verbose_proxy_logger.debug(
                "Codex OAuth durable quota hydration failed open " "(error_class=%s)",
                exc.__class__.__name__,
            )
            return

        observations = [
            observation
            for row in rows
            if (
                observation := _codex_oauth_quota_observation_from_row(
                    row,
                    expected_environment=environment,
                )
            )
        ]
        alias_routing_state.replace_normalized_quota_observations(
            observations,
            provider=_CODEX_AUTO_AGENT_NATIVE_PROVIDER,
            source=_CODEX_OAUTH_QUOTA_SOURCE,
            account_hashes=account_hashes,
        )
        alias_routing_state.defer_codex_quota_hydration(
            account_hashes,
            environment=environment,
            ttl_seconds=_CODEX_OAUTH_QUOTA_CACHE_TTL_SECONDS,
        )


async def _resolve_codex_oauth_account_candidate_contexts(
    request: Request,
    *,
    candidate_template: dict[str, Any],
    affinity: Optional[dict[str, Any]] = None,
    inventory: Optional[CodexOAuthInventory] = None,
) -> list[dict[str, Any]]:
    """Resolve ordered, auth-checked account contexts without carrying secrets."""
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        codex_oauth as _codex_oauth_mod,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_oauth import (
        _remove_proxy_owned_account_display_fields,
        _validated_codex_account_display,
        _codex_oauth_account_lane_key,
        _load_codex_oauth_headers_for_record,
        codex_oauth_pre_dispatch_auth_failure_phase,
    )
    from litellm.secret_managers.codex_oauth_inventory import (
        CodexOAuthInventoryError,
        codex_oauth_inventory_generation_digest,
    )

    _remove_proxy_owned_account_display_fields(candidate_template)
    model = str(candidate_template.get("model") or "")
    pinned_label: Optional[str] = None
    pinned_hash: Optional[str] = None
    pinned_lane: Optional[str] = None
    interchangeable_affinity = bool(
        affinity is not None and affinity.get("codex_oauth_credential_affinity") == "interchangeable"
    )
    pin_interchangeable_account = bool(interchangeable_affinity and _affinity_pins_account_identity(affinity))
    if affinity is not None:
        pinned_label = str(affinity.get("codex_oauth_account_label") or "").strip() or None
        pinned_hash = str(affinity.get("codex_oauth_account_hash") or "").strip() or None
        pinned_lane = str(affinity.get("codex_oauth_lane_key") or "").strip() or None
        if not interchangeable_affinity and not all((pinned_label, pinned_hash, pinned_lane)):
            return [
                {
                    "candidate": {
                        **candidate_template,
                        "codex_oauth_inventory_generation": None,
                        **({"codex_oauth_account_label": pinned_label} if pinned_label else {}),
                        **({"codex_oauth_account_hash": pinned_hash} if pinned_hash else {}),
                        **({"codex_oauth_lane_key": pinned_lane} if pinned_lane else {}),
                    },
                    "lane_key": pinned_lane or "codex-oauth:unavailable",
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": "affinity_account_context_missing",
                    "codex_oauth_inventory_generation": None,
                    "attempted_provider_call": False,
                }
            ]

    try:
        if inventory is None:
            inventory = await _codex_oauth_mod._load_request_codex_oauth_inventory(request)
        routing_fields = {
            "codex_oauth_credential_affinity": (inventory.routing.credential_affinity),
            "codex_oauth_selection_strategy": inventory.routing.strategy,
            "codex_oauth_inventory_generation": (codex_oauth_inventory_generation_digest(inventory)),
        }
        if pinned_label is not None and (not interchangeable_affinity or pin_interchangeable_account):
            records = (inventory.select_record(label=pinned_label, model=model),)
        else:
            records = inventory.ordered_records(
                enabled_only=True,
                model=model,
            )
    except CodexOAuthInventoryError:
        records = ()
        routing_fields = {"codex_oauth_inventory_generation": None}
        inventory = None

    if not records:
        unavailable_candidate = dict(candidate_template)
        for field, value in (
            ("codex_oauth_account_label", pinned_label),
            ("codex_oauth_account_hash", pinned_hash),
            ("codex_oauth_lane_key", pinned_lane),
        ):
            if value is not None:
                unavailable_candidate[field] = value
        return [
            {
                "candidate": unavailable_candidate,
                "lane_key": pinned_lane or "codex-oauth:unavailable",
                "auth_status": "degraded",
                "skip_reason": "auth_degraded",
                "codex_oauth_inventory_generation": routing_fields.get("codex_oauth_inventory_generation"),
                "failure_phase": (
                    "affinity_account_unavailable" if affinity is not None else "account_inventory_unavailable"
                ),
                "attempted_provider_call": False,
            }
        ]

    contexts: list[dict[str, Any]] = []
    for record in records:
        lane_key = _codex_oauth_account_lane_key(
            account_label=record.label,
            account_hash=record.expected_account_hash,
        )
        account_candidate = {
            **candidate_template,
            "codex_oauth_account_label": record.label,
            "codex_oauth_account_hash": record.expected_account_hash,
            "codex_oauth_lane_key": lane_key,
            "codex_oauth_account_priority": record.priority,
            "codex_oauth_account_weight": record.weight,
            **routing_fields,
        }
        context: dict[str, Any] = {
            "candidate": account_candidate,
            "lane_key": lane_key,
            "auth_status": "healthy",
            "codex_oauth_inventory_generation": routing_fields.get("codex_oauth_inventory_generation"),
        }
        if pinned_hash is not None and (record.expected_account_hash != pinned_hash or pinned_lane != lane_key):
            context.update(
                {
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": "affinity_account_identity_mismatch",
                    "attempted_provider_call": False,
                }
            )
            contexts.append(context)
            continue
        try:
            loaded = await _load_codex_oauth_headers_for_record(
                request,
                record,
            )
        except HTTPException as exc:
            context.update(
                {
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": codex_oauth_pre_dispatch_auth_failure_phase(exc),
                    "attempted_provider_call": False,
                }
            )
        else:
            if loaded.account_hash != record.expected_account_hash or loaded.lane_key != lane_key:
                context.update(
                    {
                        "auth_status": "degraded",
                        "skip_reason": "auth_degraded",
                        "failure_phase": "account_identity_mismatch",
                        "attempted_provider_call": False,
                    }
                )
            else:
                account_candidate["codex_oauth_account_display"] = _validated_codex_account_display(
                    candidate=account_candidate,
                    loaded=loaded,
                )
        contexts.append(context)
    return contexts


async def _resolve_xai_oauth_account_candidate_contexts(
    request: Request,
    *,
    candidate_template: dict[str, Any],
    affinity: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Expand managed xAI candidates from server inventory and validate pins."""

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.xai_oauth import (
        build_xai_oauth_selected_account,
        configured_xai_oauth_records,
        get_xai_oauth_snapshot_for_selected_account,
        preserve_xai_oauth_candidate_context,
        resolve_xai_oauth_selected_account_identity,
    )

    for field in (
        "xai_oauth_account_label",
        "xai_oauth_account_hash",
        "xai_oauth_scope_identity",
        "xai_oauth_lane_key",
        "xai_oauth_account_priority",
        "xai_oauth_credential_affinity",
    ):
        candidate_template.pop(field, None)

    pinned_values: dict[str, Optional[str]] = {
        field: None
        for field in (
            "xai_oauth_account_label",
            "xai_oauth_account_hash",
            "xai_oauth_scope_identity",
            "xai_oauth_lane_key",
        )
    }
    if affinity is not None:
        for field in pinned_values:
            value = affinity.get(field)
            if isinstance(value, str) and value.strip():
                pinned_values[field] = value.strip()
        if any(pinned_values.values()) and not all(pinned_values.values()):
            unavailable_candidate = dict(candidate_template)
            unavailable_candidate.update({field: value for field, value in pinned_values.items() if value is not None})
            return [
                {
                    "candidate": unavailable_candidate,
                    "lane_key": (pinned_values["xai_oauth_lane_key"] or "xai-oauth:unavailable"),
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": "affinity_account_context_missing",
                    "attempted_provider_call": False,
                }
            ]

    try:
        records = configured_xai_oauth_records()
    except Exception:  # noqa: BLE001
        records = ()
    pinned_label = pinned_values["xai_oauth_account_label"]
    if pinned_label is not None:
        records = tuple(record for record in records if record.label == pinned_label)
    if not records:
        unavailable_candidate = dict(candidate_template)
        unavailable_candidate.update({field: value for field, value in pinned_values.items() if value is not None})
        return [
            {
                "candidate": unavailable_candidate,
                "lane_key": (pinned_values["xai_oauth_lane_key"] or "xai-oauth:unavailable"),
                "auth_status": "degraded",
                "skip_reason": "auth_degraded",
                "failure_phase": (
                    "affinity_account_unavailable" if affinity is not None else "account_inventory_unavailable"
                ),
                "attempted_provider_call": False,
            }
        ]

    contexts: list[dict[str, Any]] = []
    for record in records:
        selected = build_xai_oauth_selected_account(record)
        legacy_identity_error: Optional[Exception] = None
        snapshot_error: Optional[Exception] = None
        snapshot: Any = None
        try:
            snapshot = await get_xai_oauth_snapshot_for_selected_account(selected)
            if record.expected_account_identity is None:
                selected = await resolve_xai_oauth_selected_account_identity(
                    selected,
                    snapshot=snapshot,
                )
        except Exception as exc:  # noqa: BLE001
            if record.expected_account_identity is None:
                legacy_identity_error = exc
            else:
                snapshot_error = exc
        if legacy_identity_error is not None:
            contexts.append(
                {
                    "candidate": dict(candidate_template),
                    "lane_key": "xai-oauth:unavailable",
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": "account_identity_unavailable",
                    "attempted_provider_call": False,
                }
            )
            continue
        account_candidate = {
            **candidate_template,
            "xai_oauth_account_label": selected.label,
            "xai_oauth_account_hash": selected.account_hash,
            "xai_oauth_scope_identity": selected.scope_identity,
            "xai_oauth_lane_key": selected.lane_key,
            "xai_oauth_account_priority": record.priority,
            "xai_oauth_credential_affinity": "pinned",
        }
        context: dict[str, Any] = {
            "candidate": account_candidate,
            "lane_key": selected.lane_key,
            "auth_status": "healthy",
        }
        if legacy_identity_error is None and any(
            value is not None and account_candidate[field] != value for field, value in pinned_values.items()
        ):
            context.update(
                {
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": "affinity_account_identity_mismatch",
                    "attempted_provider_call": False,
                }
            )
            contexts.append(context)
            continue
        if snapshot_error is not None:
            context.update(
                {
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": "pre_dispatch_auth",
                    "attempted_provider_call": False,
                }
            )
        else:
            preserve_xai_oauth_candidate_context(
                request,
                account_candidate,
                selected,
                snapshot,
            )
        contexts.append(context)
    return contexts


# ---------------------------------------------------------------------------
# Candidate state construction
# ---------------------------------------------------------------------------


async def _get_anthropic_auto_agent_candidate_cooldown_state(
    *,
    provider: str,
    cooldown_key: str,
) -> tuple[float, str]:
    """Dual-ingress candidates merge Anthropic + Codex cooldown; others use Anthropic-only."""
    assert _get_anthropic_merged_codex_openai_cooldown_state is not None
    assert _get_anthropic_active_cooldown_state is not None
    if provider in {
        _CODEX_AUTO_AGENT_NATIVE_PROVIDER,
        _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER,
        _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
    }:
        return await _get_anthropic_merged_codex_openai_cooldown_state(cooldown_key)
    return await _get_anthropic_active_cooldown_state(cooldown_key)


async def _build_codex_auto_agent_candidate_state(  # noqa: PLR0915
    request: Request,
    *,
    candidate_template: dict[str, Any],
    openai_lane_key: Optional[str] = None,
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
    include_candidate_semantic_ineligibility: bool = False,
) -> dict[str, Any]:
    assert _get_codex_active_cooldown_state is not None
    active_cooldown_state = _get_codex_active_cooldown_state
    candidate = dict(candidate_template)
    account_lane_key = candidate.get("codex_oauth_lane_key") or candidate.get("xai_oauth_lane_key")
    if isinstance(account_lane_key, str) and account_lane_key:
        openai_lane_key = account_lane_key
    elif openai_lane_key is None:
        openai_lane_key = _resolve_codex_auto_agent_openai_cooldown_lane_key(request)
    forced_cooldown_seconds: Optional[float] = None
    skip_reason: Optional[str] = None
    cooldown_state_source_override: Optional[str] = None
    failure_phase: Optional[str] = None
    attempted_provider_call: Optional[bool] = None
    kimi_request_gate_key: Optional[str] = None
    if candidate["provider"] == _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER:
        lane_key = resolve_openrouter_credential_lane_key()
    elif candidate["provider"] == _CODEX_AUTO_AGENT_XAI_PROVIDER:
        lane_key = _resolve_codex_auto_agent_xai_lane_key(candidate)
    elif candidate["provider"] == _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_COHERE_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_COHERE_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_NOUS_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_NOUS_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_NVIDIA_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_NVIDIA_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_OPENCODE_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_OPENCODE_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_OPENCODE_GO_LANE_KEY
    else:
        lane_key = openai_lane_key
    # Config hash remains snapshot/affinity metadata. Cooldown keys use only
    # the stable candidate semantic identity, with no old-config-hash fallback.
    _config_epoch_tag = candidate.get("config_epoch_tag")
    _cooldown_identity_tag = candidate.get("cooldown_identity_tag")
    cooldown_key = _codex_auto_agent_candidate_key(
        candidate,
        lane_key,
        cooldown_identity_tag=_cooldown_identity_tag,
    )
    candidate_semantic_ineligibility = None
    if include_candidate_semantic_ineligibility:
        candidate_semantic_ineligibility = await alias_routing_state.get_candidate_semantic_ineligibility(
            alias_family="codex",
            candidate_key=cooldown_key,
        )
    excluded_candidate = excluded_candidate_keys is not None and cooldown_key in excluded_candidate_keys
    (
        cooldown_seconds,
        initial_cooldown_state_source,
    ) = await active_cooldown_state(cooldown_key)
    cooldown_state_source: Optional[str] = initial_cooldown_state_source
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_codex_auto_agent_grok_account_lane_cooldown(
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=active_cooldown_state,
    )
    cooldown_seconds, cooldown_state_source, skip_reason = await _apply_openrouter_credit_lane_cooldown(
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        openrouter_account_cooldown_scope,
    ) = await _apply_openrouter_account_lane_cooldown(
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        cohere_credential_cooldown_scope,
    ) = await _apply_cohere_credential_lane_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        zen_account_cooldown_scope,
    ) = await _apply_zen_account_lane_cooldown(
        request=request,
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_codex_auto_agent_alibaba_token_plan_account_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_codex_auto_agent_zai_coding_plan_account_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        managed_account_cooldown_scope,
    ) = await _apply_kimi_code_managed_account_lane_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        kimi_request_gate_key,
    ) = _apply_kimi_code_request_gates(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = _apply_codex_auto_agent_request_local_candidate_state(
        request,
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_codex_auto_agent_adapter_local_candidate_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_openrouter_durable_quota_candidate_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    quota_state = _apply_cohere_local_quota_state(
        {
            "candidate": candidate,
            "lane_key": lane_key,
            "skip_reason": skip_reason,
            "cooldown_state_source": cooldown_state_source,
        }
    )
    skip_reason = quota_state.get("skip_reason")
    cooldown_state_source = quota_state.get("cooldown_state_source")
    if forced_cooldown_seconds is not None and forced_cooldown_seconds > cooldown_seconds:
        await _apply_codex_auto_agent_forced_candidate_cooldown(
            cooldown_key=cooldown_key,
            cooldown_seconds=forced_cooldown_seconds,
        )
        cooldown_seconds = forced_cooldown_seconds
        cooldown_state_source = cooldown_state_source_override or "forced_candidate_cooldown"
    if (
        candidate_semantic_ineligibility is not None
        and (cooldown_seconds <= 0 or _candidate_uses_codex_oauth(candidate))
        and skip_reason is None
    ):
        skip_reason = "candidate_ineligible"
    if excluded_candidate and skip_reason is None:
        skip_reason = "candidate_ineligible"
    state: dict[str, Any] = {
        "candidate": candidate,
        "lane_key": lane_key,
        "cooldown_key": cooldown_key,
        "cooldown_seconds": cooldown_seconds,
        "cooldown_state_source": cooldown_state_source,
    }
    if candidate_semantic_ineligibility is not None:
        state["candidate_semantic_ineligibility_reason"] = candidate_semantic_ineligibility.get("reason")
        state["candidate_semantic_ineligibility_state_source"] = (
            candidate_semantic_ineligibility.get("state_source") or "memory"
        )
        state["candidate_semantic_ineligibility_remaining_seconds"] = candidate_semantic_ineligibility.get(
            "remaining_seconds"
        )
    if _config_epoch_tag is not None:
        state["config_epoch_tag"] = _config_epoch_tag
    if skip_reason is not None:
        state["skip_reason"] = skip_reason
    if failure_phase is not None:
        state["failure_phase"] = failure_phase
    if attempted_provider_call is not None:
        state["attempted_provider_call"] = attempted_provider_call
    if managed_account_cooldown_scope is not None:
        state["cooldown_scope"] = managed_account_cooldown_scope
    if openrouter_account_cooldown_scope is not None:
        state["cooldown_scope"] = openrouter_account_cooldown_scope
    if cohere_credential_cooldown_scope is not None:
        state["cooldown_scope"] = cohere_credential_cooldown_scope
    if zen_account_cooldown_scope is not None:
        state["cooldown_scope"] = zen_account_cooldown_scope
    if kimi_request_gate_key is not None:
        state["kimi_quota_cooldown_key"] = kimi_request_gate_key
    if quota_state.get("cohere_quota_observations"):
        state["cohere_quota_observations"] = quota_state["cohere_quota_observations"]
    return state


def _is_codex_oauth_spark_model(model: Any) -> bool:
    """Return True when the request/upstream model is Spark-scoped."""
    text = str(model or "").strip().lower()
    return "spark" in text


def _codex_oauth_quota_family_for_model(model: Any) -> str:
    """Map a request model onto the independent overall/Spark quota family."""
    if _is_codex_oauth_spark_model(model):
        return "spark"
    return "overall"


def _codex_oauth_quota_observation_family(observation: Mapping[str, Any]) -> str:
    """Classify one quota row/window using the durable model/quota_key schema.

    The observation schema discriminates families primarily via ``model`` (for
    example ``gpt-5.3-codex-spark`` vs overall Codex models or blank poll model
    rows) and secondarily via ``quota_key`` text. Families are never collapsed.
    """
    model = str(observation.get("model") or "").strip().lower()
    quota_key = str(observation.get("quota_key") or "").strip().lower()
    if "spark" in model or "spark" in quota_key:
        return "spark"
    return "overall"


def _filter_codex_oauth_quota_windows_for_family(
    windows: Sequence[Any],
    *,
    family: str,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for window in windows:
        if not isinstance(window, dict):
            continue
        if _codex_oauth_quota_observation_family(window) == family:
            filtered.append(window)
    return filtered


def _codex_oauth_window_remaining_pct(window: Mapping[str, Any]) -> Optional[float]:
    try:
        remaining = float(window.get("remaining_pct"))
    except (TypeError, ValueError):
        return None
    if remaining != remaining or remaining in {float("inf"), float("-inf")}:
        return None
    return remaining


def _codex_oauth_quota_validity_horizon_seconds() -> float:
    configured = os.getenv(_CODEX_OAUTH_QUOTA_VALIDITY_ENV)
    if configured is None:
        return _CODEX_OAUTH_QUOTA_VALIDITY_DEFAULT_SECONDS
    try:
        parsed = float(configured)
    except (TypeError, ValueError):
        return _CODEX_OAUTH_QUOTA_VALIDITY_DEFAULT_SECONDS
    if not math.isfinite(parsed) or parsed <= 0:
        return _CODEX_OAUTH_QUOTA_VALIDITY_DEFAULT_SECONDS
    return parsed


def _codex_oauth_expected_quota_environment(*, use_shared_scope: bool = True) -> Optional[str]:
    if use_shared_scope:
        shared_scope = os.getenv("AAWM_CODEX_OAUTH_QUOTA_OBSERVATION_ENVIRONMENT")
        if shared_scope is not None:
            return shared_scope.strip() or None
    if _get_codex_quota_observation_environment is None:
        return None
    try:
        environment = str(_get_codex_quota_observation_environment() or "").strip()
    except Exception:
        return None
    return environment or None


def _codex_oauth_window_matches_environment(
    window: Mapping[str, Any],
    *,
    expected_environment: Optional[str],
) -> bool:
    if expected_environment is None:
        return True
    return str(window.get("environment") or "").strip() == expected_environment


def _codex_oauth_window_is_weekly(window: Mapping[str, Any]) -> bool:
    period = str(window.get("quota_period") or window.get("window") or "").strip().lower()
    try:
        window_minutes = int(window.get("window_minutes"))
    except (TypeError, ValueError):
        window_minutes = 0
    return period == "seven_day" or window_minutes == 10080


def _codex_oauth_dual_family_remaining(
    state: Mapping[str, Any],
) -> tuple[dict[str, Optional[float]], dict[str, Optional[float]]]:
    remaining_by_family: dict[str, Optional[float]] = {
        _CODEX_OAUTH_QUOTA_FAMILY_OVERALL: None,
        _CODEX_OAUTH_QUOTA_FAMILY_SPARK: None,
    }
    remaining_ages_by_family: dict[str, Optional[float]] = {
        _CODEX_OAUTH_QUOTA_FAMILY_OVERALL: None,
        _CODEX_OAUTH_QUOTA_FAMILY_SPARK: None,
    }
    evidence = state.get("codex_oauth_quota_evidence") or {}
    weekly = evidence.get("weekly")
    family = evidence.get("quota_family")
    if family in remaining_by_family and isinstance(weekly, dict) and evidence.get("unusable_reason") is None:
        remaining_by_family[family] = weekly["remaining_pct"]
        remaining_ages_by_family[family] = weekly["observation_age_seconds"]
    return remaining_by_family, remaining_ages_by_family


def _select_first_available_codex_oauth_account_state(
    states: Sequence[dict[str, Any]],
    *,
    allow_cooled_down: bool = False,
    bypass_reason: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Balance fresh account variants without changing their template or pins."""
    available = [
        state
        for state in states
        if (state.get("skip_reason") is None and (allow_cooled_down or _is_auto_agent_candidate_state_available(state)))
    ]
    if not available:
        return None

    available_ids = {id(state) for state in available}
    observations = [
        _codex_quota_balance.decision_account(state, eligible=id(state) in available_ids) for state in states
    ]
    eligible_observations = [observation for observation in observations if observation["eligible"]]
    comparable = (
        all(
            observation["unusable_reason"] is None and observation["weekly"] is not None
            for observation in eligible_observations
        )
        and len(
            {
                (observation["quota_family"], observation["environment"], observation["evaluated_at"])
                for observation in eligible_observations
            }
        )
        == 1
    )
    threshold = _codex_oauth_weekly_balance_threshold_pct()
    quota_selection: dict[str, Any] = {
        "strategy": "weekly_quota_balance",
        "window": "weekly",
        "threshold_pct": threshold,
        "comparable_observations": comparable,
        "observations": observations,
        "eligible_account_count": len(available),
        "account_count": len(states),
        "balancing_applied": False,
        "bypass_reason": bypass_reason,
    }
    selected_index = 0
    if bypass_reason is not None:
        quota_selection["selection_reason"] = "weekly_quota_bypassed"
    elif comparable:
        remaining_values = [observation["weekly"]["remaining_pct"] for observation in eligible_observations]
        highest = max(remaining_values)
        gap = highest - min(remaining_values)
        quota_selection["observed_gap_pct"] = gap
        quota_selection["max_observation_age_seconds"] = max(
            observation["weekly"]["observation_age_seconds"] for observation in eligible_observations
        )
        if len(available) > 1 and gap >= threshold:
            selected_index = remaining_values.index(highest)
            quota_selection["selection_reason"] = "weekly_quota_balanced"
            quota_selection["balancing_applied"] = True
        else:
            quota_selection["selection_reason"] = "weekly_quota_priority_tie"
    else:
        quota_selection["selection_reason"] = "weekly_quota_observation_fallback"

    selected = available[selected_index]
    quota_selection["selected_account"] = {
        "account_label": selected["candidate"].get("codex_oauth_account_label"),
        "account_hash": selected["candidate"].get("codex_oauth_account_hash"),
    }
    quota_selection["outer_candidate"] = {
        field: selected["candidate"].get(field)
        for field in (
            "provider",
            "model",
            "route_family",
            "selection_group",
            "selection_strategy",
            "selection_choice",
            "codex_oauth_account_selection_identity",
        )
    }
    quota_selection["cooldown_bypassed"] = bool(allow_cooled_down and float(selected.get("cooldown_seconds") or 0) > 0)
    selected["quota_selection"] = quota_selection
    selected["quota_balancing"] = quota_selection
    quota_selection["quota_family"] = eligible_observations[selected_index]["quota_family"]
    return selected


def _codex_oauth_weekly_balance_threshold_pct() -> float:
    configured = os.getenv(_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_ENV)
    if configured is None:
        return _CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_DEFAULT_PCT
    try:
        parsed = float(configured)
    except (TypeError, ValueError):
        return _CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_DEFAULT_PCT
    if not math.isfinite(parsed) or not 0.0 < parsed <= 100.0:
        return _CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_DEFAULT_PCT
    return parsed


def _select_codex_oauth_account_within_identity(
    tier: Sequence[dict[str, Any]],
    selected_state: dict[str, Any],
    *,
    last_resort: bool,
    bypass_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Balance managed accounts only within the outer selected identity."""
    candidate = selected_state["candidate"]
    identity = candidate.get("codex_oauth_account_selection_identity")
    if candidate.get("codex_oauth_account_selection_strategy") != "weekly_quota_balance" or identity is None:
        return selected_state
    identity_states = [
        state
        for state in tier
        if state["candidate"].get("codex_oauth_account_selection_identity") == identity
        and state["candidate"].get("selection_choice") == candidate.get("selection_choice")
    ]
    return (
        _select_first_available_codex_oauth_account_state(
            identity_states,
            allow_cooled_down=bypass_reason is not None,
            bypass_reason=bypass_reason,
        )
        or selected_state
    )


def _format_codex_oauth_quota_reset_at(value: Any) -> Optional[str]:
    if not isinstance(value, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (OSError, OverflowError, ValueError):
        return None


def _codex_oauth_quota_window_public_shape(
    observation: dict[str, Any],
) -> dict[str, Any]:
    shaped: dict[str, Any] = {
        "remaining_pct": observation.get("remaining_pct"),
        "scope": observation.get("limit_scope"),
        "window": observation.get("quota_period"),
        "window_minutes": observation.get("window_minutes"),
        "quota_type": observation.get("quota_type"),
        "status": observation.get("status"),
        "exhausted": observation.get("exhausted"),
        "reset_at": _format_codex_oauth_quota_reset_at(observation.get("expected_reset_at")),
        "snapshot_age_seconds": round(
            float(observation.get("observation_age_seconds") or 0.0),
            3,
        ),
    }
    return {key: value for key, value in shaped.items() if value is not None}


def _codex_oauth_quota_window_is_confirmed_exhausted(
    observation: dict[str, Any],
) -> bool:
    quota_period = str(observation.get("quota_period") or "").strip().lower()
    try:
        window_minutes = int(observation.get("window_minutes"))
    except (TypeError, ValueError):
        window_minutes = 0
    try:
        remaining_pct = float(observation.get("remaining_pct"))
    except (TypeError, ValueError):
        return False
    return (
        (quota_period in {"five_hour", "seven_day"} or window_minutes in {300, 10080})
        and str(observation.get("status") or "").strip().lower() == "fresh"
        and observation.get("exhausted") is True
        and remaining_pct <= 0
    )


def _build_codex_oauth_terminal_reset_information(
    states: Sequence[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    accounts: list[dict[str, Any]] = []
    reset_values: list[str] = []
    for state in states:
        if state.get("skip_reason") != "quota_exhausted":
            continue
        candidate = state.get("candidate")
        if not isinstance(candidate, dict):
            continue
        windows = state.get("quota_exhausted_windows")
        if not isinstance(windows, list) or not windows:
            continue
        account = {
            "account_label": candidate.get("codex_oauth_account_label"),
            "account_hash": candidate.get("codex_oauth_account_hash"),
            "account_lane": candidate.get("codex_oauth_lane_key"),
            "exhausted_windows": windows,
        }
        accounts.append({key: value for key, value in account.items() if value is not None})
        for window in windows:
            if isinstance(window, dict) and isinstance(window.get("reset_at"), str):
                reset_values.append(window["reset_at"])
    if not accounts:
        return None
    terminal: dict[str, Any] = {
        "reason": "codex_oauth_quota_exhausted",
        "accounts": accounts,
    }
    if reset_values:
        terminal["next_reset_at"] = min(reset_values)
    return terminal


def _codex_oauth_public_quota_windows(
    windows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Shape quota windows while retaining inspectable family identity fields."""
    shaped_windows: list[dict[str, Any]] = []
    for window in windows:
        shaped = _codex_oauth_quota_window_public_shape(window)
        model_value = window.get("model")
        if model_value is not None and "model" not in shaped:
            shaped["model"] = model_value
        quota_key = window.get("quota_key")
        if quota_key is not None and "quota_key" not in shaped:
            shaped["quota_key"] = quota_key
        shaped_windows.append(shaped)
    return shaped_windows


def _build_family_quota_observation(
    observation: Mapping[str, Any],
    *,
    family_windows: Sequence[dict[str, Any]],
    quota_family: str,
) -> Optional[dict[str, Any]]:
    remaining_values = [
        remaining for window in family_windows if (remaining := _codex_oauth_window_remaining_pct(window)) is not None
    ]
    if not remaining_values:
        return None

    family_observation = dict(observation)
    family_observation["windows"] = list(family_windows)
    family_observation["window_count"] = len(family_windows)
    family_observation["remaining_pct"] = min(remaining_values)
    family_observation["quota_family"] = quota_family
    selected_window = min(
        family_windows,
        key=lambda window: (
            _codex_oauth_window_remaining_pct(window)
            if _codex_oauth_window_remaining_pct(window) is not None
            else float("inf")
        ),
    )
    for field in (
        "quota_key",
        "quota_type",
        "limit_scope",
        "quota_period",
        "window_minutes",
        "status",
        "exhausted",
        "expected_reset_at",
        "observed_at",
        "model",
        "source",
    ):
        if field in selected_window:
            family_observation[field] = selected_window.get(field)
    try:
        age_source = (
            selected_window.get("observation_age_seconds")
            if selected_window.get("observation_age_seconds") is not None
            else observation.get("observation_age_seconds") or 0.0
        )
        family_observation["observation_age_seconds"] = max(0.0, float(age_source))
    except (TypeError, ValueError):
        family_observation["observation_age_seconds"] = observation.get("observation_age_seconds")
    return family_observation


def _attach_normalized_quota_state(
    state: dict[str, Any],
    *,
    account_hash: Optional[str] = None,
) -> dict[str, Any]:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
        alias_routing_state as _alias_routing_state,
    )

    candidate = state["candidate"]
    selected_account_hash = account_hash or candidate.get("codex_oauth_account_hash") or None
    request_model = str(candidate.get("model") or "")
    quota_family = _codex_oauth_quota_family_for_model(request_model)
    evidence = state.get("codex_oauth_quota_evidence")
    if isinstance(evidence, dict):
        family_windows = evidence["valid_windows"]
        if not family_windows:
            return state
        return _attach_codex_oauth_quota_windows(
            state,
            observation=family_windows[0],
            family_windows=family_windows,
            quota_family=evidence.get("quota_family") or quota_family,
        )
    observation = _alias_routing_state.resolve_normalized_quota_observation(
        provider=str(candidate.get("provider") or ""),
        model=request_model,
        account_hash=(str(selected_account_hash) if selected_account_hash is not None else None),
        max_age_seconds=_codex_oauth_quota_validity_horizon_seconds(),
    )
    if observation is None:
        return state

    raw_windows = observation.get("windows")
    family_windows = (
        _filter_codex_oauth_quota_windows_for_family(
            raw_windows,
            family=quota_family,
        )
        if isinstance(raw_windows, list)
        else []
    )
    family_windows = [window for window in family_windows if isinstance(window, dict)]
    if not family_windows:
        # Do not let the other quota family hide or invent exhaustion/remaining.
        return state

    return _attach_codex_oauth_quota_windows(
        state,
        observation=observation,
        family_windows=family_windows,
        quota_family=quota_family,
    )


def _attach_codex_oauth_quota_windows(
    state: dict[str, Any],
    *,
    observation: Mapping[str, Any],
    family_windows: Sequence[dict[str, Any]],
    quota_family: str,
) -> dict[str, Any]:
    if state.get("ordinary_quota_applicable") is False:
        family_windows = [window for window in family_windows if not _codex_oauth_window_is_weekly(window)]
    family_observation = _build_family_quota_observation(
        observation,
        family_windows=family_windows,
        quota_family=quota_family,
    )
    if family_observation is None:
        return state

    state["quota_observation"] = family_observation
    state["quota_family"] = quota_family
    state["quota_remaining_pct"] = family_observation["remaining_pct"]
    state["quota_snapshot_age_seconds"] = round(
        float(family_observation.get("observation_age_seconds") or 0.0),
        3,
    )
    state["quota_windows"] = _codex_oauth_public_quota_windows(family_windows)
    exhausted_source = [window for window in family_windows if _codex_oauth_quota_window_is_confirmed_exhausted(window)]
    if exhausted_source:
        state["quota_exhausted_windows"] = _codex_oauth_public_quota_windows(exhausted_source)
    if state.get("quota_exhausted_windows") and state.get("skip_reason") is None:
        state["skip_reason"] = "quota_exhausted"
        state["cooldown_state_source"] = "normalized_quota_observation"
        state["terminal_reset"] = _build_codex_oauth_terminal_reset_information([state])
    return state


async def _build_anthropic_auto_agent_candidate_state(  # noqa: PLR0915
    request: Request,
    *,
    candidate_template: dict[str, Any],
    openai_lane_key: Optional[str] = None,
    anthropic_lane_key: Optional[str] = None,
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
    include_candidate_semantic_ineligibility: bool = False,
) -> dict[str, Any]:
    assert _get_anthropic_active_cooldown_state is not None
    candidate = dict(candidate_template)
    account_lane_key = candidate.get("codex_oauth_lane_key") or candidate.get("xai_oauth_lane_key")
    if isinstance(account_lane_key, str) and account_lane_key:
        openai_lane_key = account_lane_key
    elif openai_lane_key is None:
        openai_lane_key = _resolve_codex_auto_agent_openai_cooldown_lane_key(request)
    if anthropic_lane_key is None:
        anthropic_lane_key = _resolve_anthropic_auto_agent_native_cooldown_lane_key(request)
    forced_cooldown_seconds: Optional[float] = None
    skip_reason: Optional[str] = None
    cooldown_state_source_override: Optional[str] = None
    failure_phase: Optional[str] = None
    attempted_provider_call: Optional[bool] = None
    kimi_request_gate_key: Optional[str] = None
    if candidate["provider"] == _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER:
        lane_key = resolve_openrouter_credential_lane_key()
    elif candidate["provider"] == _CODEX_AUTO_AGENT_XAI_PROVIDER:
        lane_key = _resolve_codex_auto_agent_xai_lane_key(candidate)
    elif candidate["provider"] == _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_OPENCODE_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_OPENCODE_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_OPENCODE_GO_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_NOUS_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_NOUS_LANE_KEY
    elif candidate["provider"] == _CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER:
        lane_key = _CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY
    elif candidate["provider"] == _ANTHROPIC_AUTO_AGENT_NATIVE_PROVIDER:
        lane_key = anthropic_lane_key
    else:
        lane_key = openai_lane_key
    _config_epoch_tag = candidate.get("config_epoch_tag")
    _cooldown_identity_tag = candidate.get("cooldown_identity_tag")
    cooldown_key = _codex_auto_agent_candidate_key(
        candidate,
        lane_key,
        cooldown_identity_tag=_cooldown_identity_tag,
    )
    candidate_semantic_ineligibility = None
    if include_candidate_semantic_ineligibility:
        candidate_semantic_ineligibility = await alias_routing_state.get_candidate_semantic_ineligibility(
            alias_family="anthropic",
            candidate_key=cooldown_key,
        )
    excluded_candidate = excluded_candidate_keys is not None and cooldown_key in excluded_candidate_keys
    (
        cooldown_seconds,
        initial_cooldown_state_source,
    ) = await _get_anthropic_auto_agent_candidate_cooldown_state(
        provider=candidate["provider"],
        cooldown_key=cooldown_key,
    )
    cooldown_state_source: Optional[str] = initial_cooldown_state_source
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_codex_auto_agent_grok_account_lane_cooldown(
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=_get_anthropic_active_cooldown_state,
    )
    cooldown_seconds, cooldown_state_source, skip_reason = await _apply_openrouter_credit_lane_cooldown(
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=_get_anthropic_active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        openrouter_account_cooldown_scope,
    ) = await _apply_openrouter_account_lane_cooldown(
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        zen_account_cooldown_scope,
    ) = await _apply_zen_account_lane_cooldown(
        request=request,
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=_get_anthropic_active_cooldown_state,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        managed_account_cooldown_scope,
    ) = await _apply_kimi_code_managed_account_lane_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
        get_active_cooldown_state=lambda cooldown_key: (
            _get_anthropic_auto_agent_candidate_cooldown_state(
                provider=_CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER,
                cooldown_key=cooldown_key,
            )
        ),
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
        kimi_request_gate_key,
    ) = _apply_kimi_code_request_gates(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = _apply_codex_auto_agent_request_local_candidate_state(
        request,
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_codex_auto_agent_adapter_local_candidate_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    (
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ) = await _apply_openrouter_durable_quota_candidate_cooldown(
        candidate=candidate,
        cooldown_seconds=cooldown_seconds,
        cooldown_state_source=cooldown_state_source,
        skip_reason=skip_reason,
    )
    if forced_cooldown_seconds is not None and forced_cooldown_seconds > cooldown_seconds:
        await _apply_anthropic_auto_agent_forced_candidate_cooldown(
            cooldown_key=cooldown_key,
            cooldown_seconds=forced_cooldown_seconds,
        )
        cooldown_seconds = forced_cooldown_seconds
        cooldown_state_source = cooldown_state_source_override or "forced_candidate_cooldown"
    if (
        candidate_semantic_ineligibility is not None
        and (cooldown_seconds <= 0 or _candidate_uses_codex_oauth(candidate))
        and skip_reason is None
    ):
        skip_reason = "candidate_ineligible"
    if excluded_candidate and (cooldown_seconds <= 0 or _candidate_uses_codex_oauth(candidate)) and skip_reason is None:
        skip_reason = "candidate_ineligible"
    state: dict[str, Any] = {
        "candidate": candidate,
        "lane_key": lane_key,
        "cooldown_key": cooldown_key,
        "cooldown_seconds": cooldown_seconds,
        "cooldown_state_source": cooldown_state_source,
    }
    if candidate_semantic_ineligibility is not None:
        state["candidate_semantic_ineligibility_reason"] = candidate_semantic_ineligibility.get("reason")
        state["candidate_semantic_ineligibility_state_source"] = (
            candidate_semantic_ineligibility.get("state_source") or "memory"
        )
        state["candidate_semantic_ineligibility_remaining_seconds"] = candidate_semantic_ineligibility.get(
            "remaining_seconds"
        )
    if _config_epoch_tag is not None:
        state["config_epoch_tag"] = _config_epoch_tag
    if skip_reason is not None:
        state["skip_reason"] = skip_reason
    if failure_phase is not None:
        state["failure_phase"] = failure_phase
    if attempted_provider_call is not None:
        state["attempted_provider_call"] = attempted_provider_call
    if managed_account_cooldown_scope is not None:
        state["cooldown_scope"] = managed_account_cooldown_scope
    if openrouter_account_cooldown_scope is not None:
        state["cooldown_scope"] = openrouter_account_cooldown_scope
    if zen_account_cooldown_scope is not None:
        state["cooldown_scope"] = zen_account_cooldown_scope
    if kimi_request_gate_key is not None:
        state["kimi_quota_cooldown_key"] = kimi_request_gate_key
    return state


def _apply_codex_oauth_account_context_to_state(
    request: Request,
    state: dict[str, Any],
    *,
    context: dict[str, Any],
    ordinary_quota_exempt: bool = False,
) -> dict[str, Any]:
    state["auth_status"] = context.get("auth_status") or "degraded"
    for field in (
        "skip_reason",
        "failure_phase",
        "attempted_provider_call",
    ):
        if field in context:
            state[field] = context[field]
    account_hash = state["candidate"].get("codex_oauth_account_hash")
    if ordinary_quota_exempt:
        # Native review is exempt from ordinary quota charging, but admission
        # still honors durable account-exhaustion evidence. Selection bypasses
        # weekly balancing, so ordinary remaining values do not choose a lane.
        state["ordinary_quota_applicable"] = False
        if isinstance(context.get("quota_evidence"), dict):
            state["codex_oauth_quota_evidence"] = context["quota_evidence"]
        state = _attach_normalized_quota_state(state)
    elif isinstance(account_hash, str) and account_hash:
        if isinstance(context.get("quota_evidence"), dict):
            state["codex_oauth_quota_evidence"] = context["quota_evidence"]
        state = _attach_normalized_quota_state(
            state,
            account_hash=account_hash,
        )
        if state.get("skip_reason") == "candidate_ineligible" and state.get("quota_exhausted_windows"):
            state["skip_reason"] = "quota_exhausted"
            state["cooldown_state_source"] = "normalized_quota_observation"
            state["terminal_reset"] = _build_codex_oauth_terminal_reset_information([state])
        candidate = state["candidate"]
        if _is_codex_oauth_account_candidate(candidate):
            candidate["codex_oauth_account_selection_strategy"] = "weekly_quota_balance"
            candidate["codex_oauth_account_selection_choice"] = str(candidate.get("codex_oauth_account_label"))
    return _apply_codex_oauth_failover_context_to_state(request, state)


def _apply_xai_oauth_account_context_to_state(
    request: Request,
    state: dict[str, Any],
    *,
    context: dict[str, Any],
) -> dict[str, Any]:
    state["auth_status"] = context.get("auth_status") or "degraded"
    for field in (
        "skip_reason",
        "failure_phase",
        "attempted_provider_call",
    ):
        if field in context:
            state[field] = context[field]
    return _apply_xai_oauth_failover_context_to_state(request, state)


async def _build_codex_auto_agent_affinity_candidate_state(
    request: Request,
    *,
    candidate_template: dict[str, Any],
    affinity: dict[str, Any],
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
) -> dict[str, Any]:
    if _candidate_uses_xai_oauth(candidate_template):
        contexts = await _resolve_xai_oauth_account_candidate_contexts(
            request,
            candidate_template=candidate_template,
            affinity=affinity,
        )
        context = contexts[0]
        state = await _build_codex_auto_agent_candidate_state(
            request,
            candidate_template=context["candidate"],
            openai_lane_key=context["lane_key"],
            excluded_candidate_keys=excluded_candidate_keys,
        )
        return _apply_xai_oauth_account_context_to_state(
            request,
            state,
            context=context,
        )
    if not _candidate_uses_codex_oauth(candidate_template):
        candidate_state = await _build_codex_auto_agent_candidate_state(
            request,
            candidate_template=candidate_template,
            excluded_candidate_keys=excluded_candidate_keys,
        )
        if candidate_template.get("provider") == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER:
            await _hydrate_alibaba_token_plan_quota_observations()
            return _attach_alibaba_token_plan_quota_state(candidate_state)
        if candidate_template.get("provider") == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER:
            await _hydrate_zai_coding_plan_quota_observations()
            return _attach_zai_coding_plan_quota_state(candidate_state)
        return _attach_normalized_quota_state(candidate_state)
    contexts = await _resolve_codex_oauth_account_candidate_contexts(
        request,
        candidate_template=candidate_template,
        affinity=affinity,
    )
    await _aawm_selection._hydrate_codex_oauth_quota_observations(contexts, request=request)
    states: list[dict[str, Any]] = []
    for context in contexts:
        state = await _build_codex_auto_agent_candidate_state(
            request,
            candidate_template=context["candidate"],
            openai_lane_key=context["lane_key"],
            excluded_candidate_keys=excluded_candidate_keys,
        )
        states.append(
            _apply_codex_oauth_account_context_to_state(
                request,
                state,
                context=context,
            )
        )
    if affinity.get("codex_oauth_credential_affinity") == "interchangeable" and not _affinity_pins_account_identity(
        affinity
    ):
        return (
            next(
                (state for state in states if _is_auto_agent_candidate_state_available(state)),
                None,
            )
            or states[0]
        )
    return states[0]


async def _build_anthropic_auto_agent_affinity_candidate_state(
    request: Request,
    *,
    candidate_template: dict[str, Any],
    affinity: dict[str, Any],
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
) -> dict[str, Any]:
    if _candidate_uses_xai_oauth(candidate_template):
        contexts = await _resolve_xai_oauth_account_candidate_contexts(
            request,
            candidate_template=candidate_template,
            affinity=affinity,
        )
        context = contexts[0]
        state = await _build_anthropic_auto_agent_candidate_state(
            request,
            candidate_template=context["candidate"],
            openai_lane_key=context["lane_key"],
            excluded_candidate_keys=excluded_candidate_keys,
        )
        return _apply_xai_oauth_account_context_to_state(
            request,
            state,
            context=context,
        )
    if not _candidate_uses_codex_oauth(candidate_template):
        return _attach_normalized_quota_state(
            await _build_anthropic_auto_agent_candidate_state(
                request,
                candidate_template=candidate_template,
                excluded_candidate_keys=excluded_candidate_keys,
            )
        )
    contexts = await _resolve_codex_oauth_account_candidate_contexts(
        request,
        candidate_template=candidate_template,
        affinity=affinity,
    )
    await _aawm_selection._hydrate_codex_oauth_quota_observations(contexts, request=request)
    context = contexts[0]
    state = await _build_anthropic_auto_agent_candidate_state(
        request,
        candidate_template=context["candidate"],
        openai_lane_key=context["lane_key"],
        excluded_candidate_keys=excluded_candidate_keys,
    )
    return _apply_codex_oauth_account_context_to_state(
        request,
        state,
        context=context,
    )


def _candidate_state_semantic_marker_kwargs(
    builder: Any,
    *,
    enabled: bool,
) -> dict[str, bool]:
    if not enabled:
        return {}
    try:
        signature = inspect.signature(builder)
    except (TypeError, ValueError):
        return {}
    if "include_candidate_semantic_ineligibility" in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()
    ):
        return {"include_candidate_semantic_ineligibility": True}
    return {}


def _candidate_semantic_marker_consult_eligible(
    *,
    request_mode: str,
    has_continuation_state: bool,
    has_previous_response_id: bool,
    has_account_bound_state: bool,
    in_flight_session: bool,
) -> bool:
    return (
        request_mode in {"fresh", "fresh_redispatch"}
        and not has_continuation_state
        and not has_previous_response_id
        and not has_account_bound_state
        and not in_flight_session
    )


async def _build_codex_auto_agent_candidate_states(
    request: Request,
    *,
    alias_model: str,
    client_product_label: Optional[str] = None,
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
    candidates: Optional[Sequence[dict[str, Any]]] = None,
    include_candidate_semantic_ineligibility: bool = False,
) -> list[dict[str, Any]]:
    openai_lane_key = _resolve_codex_auto_agent_openai_cooldown_lane_key(request)
    states: list[dict[str, Any]] = []
    if candidates is None:
        candidates = _resolve_aawm_alias_selection_enumeration(
            request,
            alias_model,
            ingress="codex",
            client_product_label=client_product_label,
        ).candidates
    if any(candidate.get("provider") == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER for candidate in candidates):
        await _hydrate_alibaba_token_plan_quota_observations()
    if any(candidate.get("provider") == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER for candidate in candidates):
        await _hydrate_zai_coding_plan_quota_observations()
    for template_index, candidate_template in enumerate(candidates):
        if _candidate_uses_xai_oauth(candidate_template):
            contexts = await _resolve_xai_oauth_account_candidate_contexts(
                request,
                candidate_template=candidate_template,
            )
            for context in contexts:
                candidate_state_kwargs: dict[str, Any] = {
                    "candidate_template": context["candidate"],
                    "openai_lane_key": context["lane_key"],
                    "excluded_candidate_keys": excluded_candidate_keys,
                }
                candidate_state_kwargs.update(
                    _candidate_state_semantic_marker_kwargs(
                        _build_codex_auto_agent_candidate_state,
                        enabled=include_candidate_semantic_ineligibility,
                    )
                )
                state = await _build_codex_auto_agent_candidate_state(
                    request,
                    **candidate_state_kwargs,
                )
                states.append(
                    _apply_xai_oauth_account_context_to_state(
                        request,
                        state,
                        context=context,
                    )
                )
            continue
        if _candidate_uses_codex_oauth(candidate_template):
            candidate_template = {
                **candidate_template,
                "codex_oauth_account_selection_identity": ("codex", alias_model, template_index),
            }
            contexts = await _resolve_codex_oauth_account_candidate_contexts(
                request,
                candidate_template=candidate_template,
            )
            await _aawm_selection._hydrate_codex_oauth_quota_observations(contexts, request=request)
            for context in contexts:
                candidate_state_kwargs: dict[str, Any] = {
                    "candidate_template": context["candidate"],
                    "openai_lane_key": context["lane_key"],
                    "excluded_candidate_keys": excluded_candidate_keys,
                }
                candidate_state_kwargs.update(
                    _candidate_state_semantic_marker_kwargs(
                        _build_codex_auto_agent_candidate_state,
                        enabled=include_candidate_semantic_ineligibility,
                    )
                )
                state = await _build_codex_auto_agent_candidate_state(
                    request,
                    **candidate_state_kwargs,
                )
                states.append(
                    _apply_codex_oauth_account_context_to_state(
                        request,
                        state,
                        context=context,
                    )
                )
            continue
        candidate_state_kwargs = {
            "candidate_template": candidate_template,
            "openai_lane_key": openai_lane_key,
            "excluded_candidate_keys": excluded_candidate_keys,
        }
        candidate_state_kwargs.update(
            _candidate_state_semantic_marker_kwargs(
                _build_codex_auto_agent_candidate_state,
                enabled=include_candidate_semantic_ineligibility,
            )
        )
        candidate_state = await _build_codex_auto_agent_candidate_state(
            request,
            **candidate_state_kwargs,
        )
        if candidate_template.get("provider") == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER:
            candidate_state = _attach_alibaba_token_plan_quota_state(candidate_state)
        elif candidate_template.get("provider") == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER:
            candidate_state = _attach_zai_coding_plan_quota_state(candidate_state)
        else:
            candidate_state = _attach_normalized_quota_state(candidate_state)
        states.append(candidate_state)
    return states


async def _build_anthropic_auto_agent_candidate_states(
    request: Request,
    *,
    alias_model: str,
    client_product_label: Optional[str] = None,
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
    include_candidate_semantic_ineligibility: bool = False,
) -> list[dict[str, Any]]:
    openai_lane_key = _resolve_codex_auto_agent_openai_cooldown_lane_key(request)
    anthropic_lane_key = _resolve_anthropic_auto_agent_native_cooldown_lane_key(request)
    states: list[dict[str, Any]] = []
    candidates = _resolve_aawm_alias_selection_enumeration(
        request,
        alias_model,
        ingress="anthropic",
        client_product_label=client_product_label,
    ).candidates
    for template_index, candidate_template in enumerate(candidates):
        if _candidate_uses_xai_oauth(candidate_template):
            contexts = await _resolve_xai_oauth_account_candidate_contexts(
                request,
                candidate_template=candidate_template,
            )
            for context in contexts:
                candidate_state_kwargs: dict[str, Any] = {
                    "candidate_template": context["candidate"],
                    "openai_lane_key": context["lane_key"],
                    "anthropic_lane_key": anthropic_lane_key,
                    "excluded_candidate_keys": excluded_candidate_keys,
                }
                candidate_state_kwargs.update(
                    _candidate_state_semantic_marker_kwargs(
                        _build_anthropic_auto_agent_candidate_state,
                        enabled=include_candidate_semantic_ineligibility,
                    )
                )
                state = await _build_anthropic_auto_agent_candidate_state(
                    request,
                    **candidate_state_kwargs,
                )
                states.append(
                    _apply_xai_oauth_account_context_to_state(
                        request,
                        state,
                        context=context,
                    )
                )
            continue
        if _candidate_uses_codex_oauth(candidate_template):
            candidate_template = {
                **candidate_template,
                "codex_oauth_account_selection_identity": ("anthropic", alias_model, template_index),
            }
            contexts = await _resolve_codex_oauth_account_candidate_contexts(
                request,
                candidate_template=candidate_template,
            )
            await _aawm_selection._hydrate_codex_oauth_quota_observations(contexts, request=request)
            for context in contexts:
                candidate_state_kwargs: dict[str, Any] = {
                    "candidate_template": context["candidate"],
                    "openai_lane_key": context["lane_key"],
                    "anthropic_lane_key": anthropic_lane_key,
                    "excluded_candidate_keys": excluded_candidate_keys,
                }
                candidate_state_kwargs.update(
                    _candidate_state_semantic_marker_kwargs(
                        _build_anthropic_auto_agent_candidate_state,
                        enabled=include_candidate_semantic_ineligibility,
                    )
                )
                state = await _build_anthropic_auto_agent_candidate_state(
                    request,
                    **candidate_state_kwargs,
                )
                states.append(
                    _apply_codex_oauth_account_context_to_state(
                        request,
                        state,
                        context=context,
                    )
                )
            continue
        candidate_state_kwargs = {
            "candidate_template": candidate_template,
            "openai_lane_key": openai_lane_key,
            "anthropic_lane_key": anthropic_lane_key,
            "excluded_candidate_keys": excluded_candidate_keys,
        }
        candidate_state_kwargs.update(
            _candidate_state_semantic_marker_kwargs(
                _build_anthropic_auto_agent_candidate_state,
                enabled=include_candidate_semantic_ineligibility,
            )
        )
        states.append(
            _attach_normalized_quota_state(
                await _build_anthropic_auto_agent_candidate_state(
                    request,
                    **candidate_state_kwargs,
                )
            )
        )
    return states


def _get_request_selection_choices(request: Request) -> dict[str, str]:
    choices = getattr(request.state, "aawm_alias_selected_choices", None)
    if isinstance(choices, dict):
        return choices
    choices = {}
    setattr(request.state, "aawm_alias_selected_choices", choices)
    return choices


def _get_request_reselection_counts(request: Request) -> dict[str, int]:
    counts = getattr(request.state, "aawm_alias_reselection_counts", None)
    if isinstance(counts, dict):
        return counts
    counts = {}
    setattr(request.state, "aawm_alias_reselection_counts", counts)
    return counts


def _weighted_choice(
    choices: Sequence[str],
    weights: dict[str, float],
) -> str:
    total = sum(max(0.0, weights.get(choice, 0.0)) for choice in choices)
    if total <= 0:
        return choices[0]
    pick = random.random() * total
    cumulative = 0.0
    for choice in choices:
        cumulative += max(0.0, weights.get(choice, 0.0))
        if pick <= cumulative:
            return choice
    return choices[-1]


def _select_round_robin_available_state(
    request: Request,
    tier: Sequence[dict[str, Any]],
    *,
    group: str,
    ingress: str,
) -> dict[str, Any]:
    token = _resolve_aawm_alias_selection_enumeration(
        request,
        group,
        ingress=ingress,
    ).commit_token
    if token is None:
        return tier[0]

    cursor = alias_routing_state.round_robin_cursor.get(
        (token.epoch_tag, token.alias_name),
        token.start_index,
    )
    available_by_identity = {
        _build_snapshot_selection_receipt(state["candidate"]): state
        for state in tier
    }
    selected = tier[0]
    for offset in range(len(token.tied_candidate_receipts)):
        candidate_receipt = token.tied_candidate_receipts[
            (cursor + offset) % len(token.tied_candidate_receipts)
        ]
        if candidate_receipt in available_by_identity:
            selected = available_by_identity[candidate_receipt]
            break
    _commit_round_robin_selection(
        token,
        selected_candidate=selected["candidate"],
    )
    return selected


def _select_available_state(
    request: Request,
    states: Sequence[dict[str, Any]],
    *,
    ingress: str,
    last_resort: bool,
    request_mode: str = "fresh",
) -> Optional[dict[str, Any]]:
    available = [
        state
        for state in states
        if bool(state["candidate"].get("last_resort")) is last_resort
        and _is_auto_agent_candidate_state_available(state)
    ]
    if not available:
        return None
    highest_priority = max(int(state["candidate"].get("selection_priority", 0)) for state in available)
    tier = [state for state in available if int(state["candidate"].get("selection_priority", 0)) == highest_priority]
    group = tier[0]["candidate"].get("selection_group")
    strategy = tier[0]["candidate"].get("selection_strategy")
    bypass_reason = None if request_mode in {"fresh", "fresh_redispatch"} else "ordinary_continuation"
    if not group or not strategy:
        return _select_codex_oauth_account_within_identity(
            states, tier[0], last_resort=last_resort, bypass_reason=bypass_reason
        )

    states_by_choice: dict[str, list[dict[str, Any]]] = {}
    weights: dict[str, float] = {}
    for state in tier:
        candidate = state["candidate"]
        choice = str(candidate.get("selection_choice") or "")
        if not choice:
            return _select_codex_oauth_account_within_identity(
                states,
                tier[0],
                last_resort=last_resort,
                bypass_reason=bypass_reason,
            )
        states_by_choice.setdefault(choice, []).append(state)
        weights.setdefault(
            choice,
            float(candidate.get("selection_weight", 1.0)),
        )
    choices = list(states_by_choice)
    selected_by_group = _get_request_selection_choices(request)
    selected_choice = selected_by_group.get(str(group))
    selected_state: Optional[dict[str, Any]] = None
    if selected_choice not in states_by_choice:
        if selected_choice is not None:
            counts = _get_request_reselection_counts(request)
            counts[str(group)] = counts.get(str(group), 0) + 1
        if strategy == "proportional":
            selected_choice = _weighted_choice(choices, weights)
        elif strategy == "round_robin":
            selected_state = _select_round_robin_available_state(
                request,
                tier,
                group=str(group),
                ingress=ingress,
            )
            selected_choice = str(selected_state["candidate"].get("selection_choice") or "")
        elif strategy in {
            "highest_quota_available",
            "lowest_quota_available",
        }:
            quota_by_choice: dict[str, float] = {}
            for choice, choice_states in states_by_choice.items():
                values = [
                    float(state["quota_remaining_pct"])
                    for state in choice_states
                    if state.get("quota_remaining_pct") is not None
                ]
                if values:
                    quota_by_choice[choice] = min(values)
            if not quota_by_choice:
                return None
            target = (
                max(quota_by_choice.values())
                if strategy == "highest_quota_available"
                else min(quota_by_choice.values())
            )
            tied = [
                choice
                for choice in choices
                if choice in quota_by_choice and abs(quota_by_choice[choice] - target) <= 0.001
            ]
            selected_choice = random.choice(tied)
        else:
            selected_choice = choices[0]
        selected_by_group[str(group)] = selected_choice

    selected = selected_state or states_by_choice[selected_choice][0]
    selected = _select_codex_oauth_account_within_identity(
        states,
        selected,
        last_resort=last_resort,
        bypass_reason=bypass_reason,
    )
    quota_balancing = selected.get("quota_selection")
    total_weight = sum(max(0.0, weights[choice]) for choice in choices)
    selected["selection_diagnostics"] = {
        "strategy": strategy,
        "group": group,
        "available_choices": choices,
        "normalized_available_weights": {
            choice: (max(0.0, weights[choice]) / total_weight if total_weight > 0 else 1.0 / len(choices))
            for choice in choices
        },
        "selected_choice": selected_choice,
        "reselection_count": _get_request_reselection_counts(request).get(str(group), 0),
    }
    if isinstance(quota_balancing, dict):
        selected["selection_diagnostics"]["quota_balancing"] = quota_balancing
        selected["quota_balancing"] = quota_balancing
    return selected


# ---------------------------------------------------------------------------
# Selection errors: in-flight cooldown + redispatch
# ---------------------------------------------------------------------------


def _raise_codex_auto_agent_in_flight_cooldown(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
) -> None:
    shaped_candidate = _codex_auto_agent_candidate_public_shape(
        candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        reason="in_flight_session_affinity_cooldown",
        include_account_identity=False,
    )
    raise HTTPException(
        status_code=429,
        detail={
            "error": {
                "message": (
                    "Codex auto-agent alias target is cooling down for an in-flight "
                    "session; provider switching is disabled for stateful agent "
                    "continuations. Redispatch a fresh agent attempt to re-run the "
                    "auto selector."
                ),
                "type": "invalid_request_error",
                "code": "aawm_codex_auto_agent_in_flight_provider_cooling_down",
            },
            "candidate": shaped_candidate,
        },
        headers={"Retry-After": str(int(max(1.0, cooldown_seconds)))},
    )


def _raise_anthropic_auto_agent_in_flight_cooldown(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
) -> None:
    shaped_candidate = _codex_auto_agent_candidate_public_shape(
        candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        reason="in_flight_session_affinity_cooldown",
    )
    raise HTTPException(
        status_code=429,
        detail={
            "error": {
                "message": (
                    "Anthropic auto-agent alias target is cooling down for an "
                    "in-flight session; provider switching is disabled for "
                    "stateful Claude continuations. Redispatch a fresh agent "
                    "attempt to re-run the auto selector."
                ),
                "type": "rate_limit_error",
                "code": "aawm_anthropic_auto_agent_in_flight_provider_cooling_down",
            },
            "candidate": shaped_candidate,
        },
        headers={"Retry-After": str(int(max(1.0, cooldown_seconds)))},
    )


def _build_auto_agent_redispatch_http_exception_detail(
    *,
    alias_family: str,
    alias_model: str,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
    error_tokens: set[str],
    error_class: Optional[str] = None,
    cooldown_scope: Optional[str] = None,
    error_status_code: Optional[Any] = None,
    error_type: Optional[str] = None,
    error_code: Optional[Any] = None,
    retry_after_seconds: Optional[Any] = None,
    failure_phase: Optional[str] = None,
    attempted_provider_call: Optional[bool] = None,
    audit_events: Optional[list[dict[str, Any]]] = None,
    attempts: Optional[list[dict[str, Any]]] = None,
    skipped_candidates: Optional[list[dict[str, Any]]] = None,
    terminal_reset: Optional[dict[str, Any]] = None,
    account_failover_rejection_reason: Optional[str] = None,
    redispatch_required: bool = True,
    continuation_portable: Optional[bool] = None,
    alternate_accounts_considered: Optional[bool] = None,
    code: str,
    message: str,
) -> dict[str, Any]:
    retry_after = int(
        max(
            1.0,
            float(retry_after_seconds) if retry_after_seconds is not None else cooldown_seconds,
        )
    )
    shaped_candidate = _codex_auto_agent_candidate_public_shape(
        candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        reason="in_flight_retryable_provider_exhaustion",
        include_account_identity=alias_family != "codex_auto_agent",
    )
    detail: dict[str, Any] = {
        "error": {
            "message": message,
            "type": "rate_limit_error",
            "code": code,
        },
        "alias_family": alias_family,
        "alias_model": alias_model,
        "selected_provider": candidate.get("provider"),
        "selected_model": candidate.get("model"),
        "selected_route_family": candidate.get("route_family"),
        "cooldown_seconds": round(float(cooldown_seconds), 3),
        "cooldown_scope": cooldown_scope,
        "retry_after_seconds": retry_after,
        "error_tokens": sorted(error_tokens),
        "candidate": shaped_candidate,
    }
    if redispatch_required:
        detail.update(
            {
                "redispatch_model": alias_model,
                "redispatch_reason": "in_flight_retryable_provider_exhaustion",
                "redispatch_required": True,
            }
        )
    else:
        detail["redispatch_required"] = False
    if continuation_portable is not None:
        detail["continuation_portable"] = continuation_portable
    if alternate_accounts_considered is not None:
        detail["alternate_accounts_considered"] = alternate_accounts_considered
    if error_class is not None:
        detail["failure_class"] = error_class
    if error_status_code is not None:
        detail["error_status_code"] = error_status_code
    if error_type is not None:
        detail["error_type"] = error_type
    if error_code is not None:
        detail["error_code"] = str(error_code)
    if failure_phase is not None:
        detail["failure_phase"] = failure_phase
    if attempted_provider_call is not None:
        detail["attempted_provider_call"] = attempted_provider_call
    if account_failover_rejection_reason is not None:
        detail["account_failover_rejection_reason"] = account_failover_rejection_reason
    redact_account_identity = alias_family == "codex_auto_agent"
    if isinstance(audit_events, list):
        detail["aawm_alias_routing_audit_events"] = (
            _redact_auto_agent_account_identity(
                audit_events,
                redact_cooldown_keys=redact_account_identity,
            )
            if redact_account_identity
            else audit_events
        )
    if isinstance(attempts, list):
        detail["attempts"] = (
            _redact_auto_agent_account_identity(
                attempts,
                redact_cooldown_keys=True,
            )
            if redact_account_identity
            else attempts
        )
    if isinstance(skipped_candidates, list):
        detail["skipped_candidates"] = (
            _redact_auto_agent_account_identity(
                skipped_candidates,
                redact_cooldown_keys=True,
            )
            if redact_account_identity
            else skipped_candidates
        )
    if isinstance(terminal_reset, dict):
        detail["terminal_reset"] = (
            _redact_auto_agent_account_identity(
                terminal_reset,
                redact_cooldown_keys=True,
            )
            if redact_account_identity
            else terminal_reset
        )
    return detail


def _raise_codex_auto_agent_authenticated_continuation_unavailable(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
    alias_model: str,
    failure_phase: Optional[str],
    error_class: Optional[str] = None,
    cooldown_scope: Optional[str] = "account",
    retry_after_seconds: Optional[Any] = None,
    error_tokens: Optional[set[str]] = None,
    error_status_code: Optional[Any] = None,
    error_type: Optional[str] = None,
    error_code: Optional[Any] = None,
    attempted_provider_call: Optional[bool] = None,
    audit_events: Optional[list[dict[str, Any]]] = None,
    attempts: Optional[list[dict[str, Any]]] = None,
    skipped_candidates: Optional[list[dict[str, Any]]] = None,
    terminal_reset: Optional[dict[str, Any]] = None,
    account_failover_rejection_reason: Optional[str] = None,
) -> None:
    """Fail closed when a valid token-pinned account cannot serve."""
    detail = _build_auto_agent_redispatch_http_exception_detail(
        alias_family="codex_auto_agent",
        alias_model=alias_model,
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        error_tokens=error_tokens if error_tokens is not None else set(),
        error_class=error_class,
        cooldown_scope=cooldown_scope,
        error_status_code=error_status_code,
        error_type=error_type,
        error_code=error_code,
        retry_after_seconds=retry_after_seconds,
        failure_phase=failure_phase,
        attempted_provider_call=attempted_provider_call,
        audit_events=audit_events,
        attempts=attempts,
        skipped_candidates=skipped_candidates,
        terminal_reset=terminal_reset,
        account_failover_rejection_reason=account_failover_rejection_reason,
        redispatch_required=False,
        continuation_portable=False,
        alternate_accounts_considered=False,
        code="aawm_codex_auto_agent_affinity_unavailable",
        message=(
            "The required continuation-token-pinned Codex OAuth account is "
            "currently exhausted or unavailable. Alternate accounts were "
            "intentionally not considered because this continuation is pinned "
            "and non-portable."
        ),
    )
    detail["selection_reason"] = "authenticated_continuation_token_pin"
    raise HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": str(detail["retry_after_seconds"])},
    )


def _raise_codex_auto_agent_redispatch_required(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
    error_tokens: set[str],
    alias_model: str,
    error_class: Optional[str] = None,
    cooldown_scope: Optional[str] = None,
    error_status_code: Optional[Any] = None,
    error_type: Optional[str] = None,
    error_code: Optional[Any] = None,
    retry_after_seconds: Optional[Any] = None,
    failure_phase: Optional[str] = None,
    attempted_provider_call: Optional[bool] = None,
    audit_events: Optional[list[dict[str, Any]]] = None,
    attempts: Optional[list[dict[str, Any]]] = None,
    skipped_candidates: Optional[list[dict[str, Any]]] = None,
) -> None:
    terminal_reset = candidate.get("_codex_oauth_terminal_reset")
    detail = _build_auto_agent_redispatch_http_exception_detail(
        alias_family="codex_auto_agent",
        alias_model=alias_model,
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        error_tokens=error_tokens,
        error_class=error_class,
        cooldown_scope=cooldown_scope,
        error_status_code=error_status_code,
        error_type=error_type,
        error_code=error_code,
        retry_after_seconds=retry_after_seconds,
        failure_phase=failure_phase,
        attempted_provider_call=attempted_provider_call,
        audit_events=audit_events,
        attempts=attempts,
        skipped_candidates=skipped_candidates,
        terminal_reset=terminal_reset,
        code="aawm_codex_auto_agent_redispatch_required",
        message=(
            "Codex auto-agent alias target hit retryable provider exhaustion "
            "for an in-flight session. Do not continue this child agent. "
            f"Redispatch a fresh subagent using model {alias_model} "
            "so the auto selector can choose the next available candidate."
        ),
    )
    raise HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": str(detail["retry_after_seconds"])},
    )


def _raise_anthropic_auto_agent_redispatch_required(
    *,
    candidate: dict[str, Any],
    lane_key: Optional[str],
    cooldown_seconds: float,
    error_tokens: set[str],
    alias_model: str,
    error_class: Optional[str] = None,
    cooldown_scope: Optional[str] = None,
    error_status_code: Optional[Any] = None,
    error_type: Optional[str] = None,
    error_code: Optional[Any] = None,
    retry_after_seconds: Optional[Any] = None,
    failure_phase: Optional[str] = None,
    attempted_provider_call: Optional[bool] = None,
    audit_events: Optional[list[dict[str, Any]]] = None,
    attempts: Optional[list[dict[str, Any]]] = None,
    skipped_candidates: Optional[list[dict[str, Any]]] = None,
) -> None:
    terminal_reset = candidate.get("_codex_oauth_terminal_reset")
    detail = _build_auto_agent_redispatch_http_exception_detail(
        alias_family="anthropic_auto_agent",
        alias_model=alias_model,
        candidate=candidate,
        lane_key=lane_key,
        cooldown_seconds=cooldown_seconds,
        error_tokens=error_tokens,
        error_class=error_class,
        cooldown_scope=cooldown_scope,
        error_status_code=error_status_code,
        error_type=error_type,
        error_code=error_code,
        retry_after_seconds=retry_after_seconds,
        failure_phase=failure_phase,
        attempted_provider_call=attempted_provider_call,
        audit_events=audit_events,
        attempts=attempts,
        skipped_candidates=skipped_candidates,
        terminal_reset=terminal_reset,
        code="aawm_anthropic_auto_agent_redispatch_required",
        message=(
            "Anthropic auto-agent alias target hit retryable provider "
            "exhaustion for an in-flight session. Do not continue this "
            f"child agent. Redispatch a fresh subagent using model {alias_model} "
            "so the auto selector can choose the next available candidate."
        ),
    )
    raise HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": str(detail["retry_after_seconds"])},
    )


def _session_affinity_mod():
    """Lazy load session_affinity (safe under module rebinding)."""
    import sys

    mod = sys.modules.get("litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity")
    if mod is not None:
        return mod
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as mod,
    )

    return mod


def _attach_session_owner_selection_fields(
    selection: dict[str, Any],
    *,
    canonical_session_identity: Optional[str],
    session_owner_guard: Any,
    session_owner_identity: Optional[str] = None,
) -> dict[str, Any]:
    sa = _session_affinity_mod()
    effective_owner_identity = canonical_session_identity if session_owner_identity is None else session_owner_identity
    provenance = getattr(session_owner_guard, "provenance", None) or sa.build_session_owner_provenance(
        session_identity=effective_owner_identity,
        decision=getattr(
            getattr(session_owner_guard, "decision", None),
            "value",
            str(getattr(session_owner_guard, "decision", "")),
        ),
        owner_record=getattr(session_owner_guard, "owner_record", None),
        owner_id=getattr(session_owner_guard, "owner_id", None),
        mismatch_reason=getattr(session_owner_guard, "mismatch_reason", None),
        cache_key=getattr(session_owner_guard, "cache_key", None),
        reservation_token=getattr(session_owner_guard, "reservation_token", None),
    )
    selection["canonical_session_identity"] = canonical_session_identity
    selection["session_owner_identity"] = effective_owner_identity
    selection["session_owner_decision"] = provenance.get("session_owner_decision")
    selection["session_owner_id"] = provenance.get("session_owner_id")
    selection["session_owner_mismatch_reason"] = provenance.get("session_owner_mismatch_reason")
    selection["session_owner_provenance"] = provenance
    selection["session_owner_reservation_token"] = getattr(session_owner_guard, "reservation_token", None)
    selection["session_owner_held_reservation"] = bool(getattr(session_owner_guard, "held_reservation", False))
    return selection


# ---------------------------------------------------------------------------
# Codex selector
# ---------------------------------------------------------------------------


async def _select_codex_auto_agent_candidate(  # noqa: PLR0915
    *,
    request: Request,
    request_body: dict[str, Any],
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
    _replay_safety: Any = None,
) -> dict[str, Any]:
    assert _extract_client_product_label is not None
    assert _resolve_codex_session_key is not None
    assert _has_continuation_state is not None
    assert _has_account_bound_state is not None
    assert _get_codex_session_affinity is not None
    requested_alias_model = request_body.get("model")
    alias_lookup_model = (
        "codex-auto-review"
        if (
            isinstance(requested_alias_model, str)
            and requested_alias_model.strip().casefold() == "chatgpt/codex-auto-review"
        )
        else requested_alias_model
    )
    alias_model = _lookup_active_snapshot_canonical_alias(
        alias_lookup_model,
        request=request,
    )
    if alias_model is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": "The requested model is not an active configured AAWM alias.",
                    "type": "invalid_request_error",
                    "code": "aawm_alias_unknown_or_config_unavailable",
                }
            },
        )
    sa = _session_affinity_mod()
    is_auto_review = alias_model in {"codex-auto-review", "auto-review"}
    resolved_session_identity = sa.resolve_canonical_session_identity(
        request,
        request_body,
    )
    canonical_session_identity = resolved_session_identity
    session_owner_identity = resolved_session_identity
    if is_auto_review:
        parent_session_identity = (
            sa.get_request_codex_auto_review_parent_session_identity(request) or resolved_session_identity
        )
        sa.activate_codex_auto_review_session_identity(
            request=request,
            parent_session_identity=parent_session_identity,
        )
        canonical_session_identity = (
            sa.get_request_codex_auto_review_parent_session_identity(request) or parent_session_identity
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.attempt_records import (
            _bind_auto_agent_alias_request_identity,
        )

        session_owner_identity = sa.get_request_effective_session_identity(
            request
        ) or sa.activate_codex_auto_review_session_owner_identity(
            request=request,
            parent_session_identity=canonical_session_identity,
            request_call_identity=_bind_auto_agent_alias_request_identity(request),
        )

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        codex_oauth as _codex_oauth_mod,
    )

    codex_oauth_inventory: Optional[CodexOAuthInventory] = None
    try:
        codex_oauth_inventory = await _codex_oauth_mod._load_request_codex_oauth_inventory(request)
    except _codex_oauth_mod.CodexOAuthInventoryError:
        codex_oauth_inventory = None
    codex_oauth_continuation = _codex_oauth_mod._get_codex_oauth_affinity_continuation_state(
        request,
        body=request_body,
        # Alias names are not the token's model scope. The authenticated
        # continuation freezes its signed concrete model before affinity
        # membership and owner compatibility are evaluated below.
        model=None,
        session_identity=canonical_session_identity,
        inventory=codex_oauth_inventory,
    )
    if codex_oauth_continuation.invalid:
        raise _codex_oauth_mod._codex_oauth_affinity_token_invalid_exception()
    token_affinity = codex_oauth_continuation.as_affinity()

    replay_safety = (
        _replay_safety if _replay_safety is not None else sa.classify_session_owner_replay_safety_body(request_body)
    )
    replay_safe = replay_safety.safe
    if is_auto_review and not replay_safe:
        sa.raise_session_owner_redispatch_required(
            session_identity=resolved_session_identity,
            alias_model=alias_model,
            failure_phase="session_owner_replay_unsafe_auto_review",
            message=(
                "Codex auto-review cannot own provider response state. Send a "
                "self-contained replay-safe body without previous_response_id "
                "or unsafe opaque rs_* provider state."
            ),
            request=request,
            replay_safety=replay_safety,
        )

    client_product_label = _extract_client_product_label(request, request_body)
    session_key = _resolve_codex_session_key(
        request,
        request_body,
        alias_model=alias_model,
    )
    has_continuation_state = _has_continuation_state(request_body) or codex_oauth_continuation.declared
    has_previous_response_id = bool(request_body.get("previous_response_id"))
    has_account_bound_state = _has_account_bound_state(request_body) or token_affinity is not None
    server_validated_replay = sa.validate_cursor_replay_matches_body(
        request,
        body=request_body,
    )
    # Read-path ownership check before free selection. A nested Codex dispatch
    # may already have consulted this exact canonical identity; reuse only an
    # owned record from that consult, and reread durable storage for every
    # mismatch, missing record, reservation, auto-review, or effective identity.
    request_state = getattr(request, "state", None)
    consult_identity = getattr(
        request_state,
        "_aawm_session_owner_consult_identity",
        None,
    )
    consult_cache_key = getattr(
        request_state,
        "_aawm_session_owner_consult_cache_key",
        None,
    )
    consult_record = getattr(
        request_state,
        "_aawm_session_owner_consult_record",
        None,
    )
    computed_cache_key = (
        sa.build_aawm_alias_routing_session_owner_cache_key(session_identity=session_owner_identity)
        if session_owner_identity is not None
        else None
    )
    consult_reuse_eligible = (
        not has_continuation_state
        and not has_previous_response_id
        and not has_account_bound_state
        and not codex_oauth_continuation.declared
        and token_affinity is None
        and not server_validated_replay
        and not is_auto_review
        and not sa.request_has_effective_session_identity(request)
    )
    reuse_consult_record = (
        consult_reuse_eligible
        and session_owner_identity is not None
        and consult_identity == session_owner_identity
        and consult_cache_key == computed_cache_key
        and isinstance(consult_record, dict)
        and sa._record_state(consult_record) == "owned"
    )
    if reuse_consult_record:
        session_owner_record = consult_record
        _cache_key = computed_cache_key
        session_owner_error = None
    else:
        session_owner_record, _cache_key, session_owner_error = await sa.get_session_owner_record(
            session_identity=session_owner_identity,
            request=request,
            wait_for_foreign_reservation=True,
        )
    if session_owner_error is not None:
        sa.raise_session_owner_redispatch_required(
            session_identity=session_owner_identity,
            alias_model=alias_model,
            failure_phase="session_owner_redis_unavailable",
            message=(
                "Session ownership could not be verified against durable storage. "
                "Fail closed before provider selection; redispatch with a new "
                "session identity after Redis recovers."
            ),
            guard=sa.SessionOwnerGuardResult(
                decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                session_identity=session_owner_identity,
                cache_key=_cache_key,
                mismatch_reason=session_owner_error,
                provenance=sa.build_session_owner_provenance(
                    session_identity=session_owner_identity,
                    decision="redispatch_required",
                    mismatch_reason=session_owner_error,
                    cache_key=_cache_key,
                ),
            ),
            request=request,
        )

    stock_fork_affinity_checked = False
    stock_fork_affinity = None
    stock_fork_body_fingerprint = None
    stock_fork_opaque_reasoning_indexes: tuple[int, ...] = ()
    stock_fork_goal_output_indexes: tuple[int, ...] = ()
    # ``None`` means the fingerprint covers the whole body (a fresh fork).
    # An owned continuation fingerprints only the inherited prefix, which
    # ends at the child's assignment, because the stock client replays the
    # whole thread and appends the child's own items after it.
    stock_fork_prefix_end: int | None = None
    client_metadata = request_body.get("client_metadata")
    stock_fork_identity_guards = (
        isinstance(client_metadata, dict)
        and client_metadata.get("thread_id") == session_owner_identity
        and isinstance(client_metadata.get("x-codex-parent-thread-id"), str)
        and client_metadata["x-codex-parent-thread-id"]
        not in ("", session_owner_identity)
        and not is_auto_review
        and not server_validated_replay
        and not codex_oauth_continuation.declared
        and token_affinity is None
        and _cache_key is not None
        and session_key is not None
        and not sa.request_has_effective_session_identity(request)
        and not sa.request_session_owner_already_guarded(request)
        and sa.get_request_session_owner_lease(request) is None
        and _extract_codex_request_redispatch_ordinal(request_body) is None
        and replay_safe
        and (
            _normalize_tui_family(client_product_label) == "codex"
            or (client_product_label or "").partition("/")[0].casefold() == "codex_exec"
        )
    )
    if (
        has_continuation_state
        and stock_fork_identity_guards
        and session_owner_record is None
    ):
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
            portable_stock_fork_context,
        )

        # Consult legacy affinity before classifying the exact carried body.
        # The normal candidate loop still claims the durable owner before send
        # and keeps the conservative raw history classification for retries.
        stock_fork_affinity = await _get_codex_session_affinity(session_key)
        stock_fork_affinity_checked = True
        if stock_fork_affinity is None:
            fork_context = portable_stock_fork_context(request_body)
            if (
                fork_context is not None
                and not _has_continuation_state(fork_context.body)
                and not _has_account_bound_state(fork_context.body)
            ):
                stock_fork_body_fingerprint = sa.session_owner_body_fingerprint(
                    request_body
                )
                if stock_fork_body_fingerprint is not None:
                    has_continuation_state = False
                    has_account_bound_state = False
                    stock_fork_opaque_reasoning_indexes = (
                        fork_context.opaque_reasoning_indexes
                    )
                    stock_fork_goal_output_indexes = fork_context.goal_output_indexes
    if (
        has_continuation_state
        and stock_fork_identity_guards
        and session_owner_record is not None
        and sa._record_state(session_owner_record) == "owned"
        and request_body.get("previous_response_id") is None
    ):
        # The child's second and later requests carry its own owner record,
        # so the fresh-fork classification above does not run and the
        # parent-only opaque reasoning would reach the route. Validate only
        # the inherited prefix through the assignment and leave the child's
        # own reasoning, tool calls, and results in place. The request keeps
        # its continuation classification.
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
            stock_fork_continuation_context,
        )

        fork_context = stock_fork_continuation_context(request_body)
        if fork_context is not None and (
            fork_context.opaque_reasoning_indexes
            or fork_context.goal_output_indexes
        ):
            original_items = request_body["input"]
            prefix_end = fork_context.prefix_end
            assert prefix_end is not None
            prefix_body = {**request_body, "input": original_items[:prefix_end]}
            prefix_fingerprint = sa.session_owner_body_fingerprint(prefix_body)
            if prefix_fingerprint is not None:
                stock_fork_body_fingerprint = prefix_fingerprint
                stock_fork_prefix_end = prefix_end
                stock_fork_opaque_reasoning_indexes = (
                    fork_context.opaque_reasoning_indexes
                )
                stock_fork_goal_output_indexes = fork_context.goal_output_indexes

    request_mode, redispatch_ordinal = _resolve_codex_request_mode_and_ordinal(
        has_continuation_state=has_continuation_state,
        request_body=request_body,
        server_validated_replay=server_validated_replay,
    )
    provider_owned_continuation = has_continuation_state and not server_validated_replay

    affinity = None
    affinity_bypassed = False
    session_owner_guard_meta = {
        "decision": "unowned",
        "owner_record": session_owner_record,
        "owner_id": (session_owner_record.get("owner") if isinstance(session_owner_record, dict) else None),
        "mismatch_reason": None,
        "provenance": sa.build_session_owner_provenance(
            session_identity=session_owner_identity,
            decision="unowned",
            owner_record=session_owner_record,
            cache_key=_cache_key,
        ),
        "reservation_token": None,
        "held_reservation": False,
        "cache_key": _cache_key,
    }

    async def _cross_provider_derived_owner() -> Optional[tuple[str, dict[str, Any], Optional[str]]]:
        """Return a derived owner already serving this alias on another host.

        Luna can own the canonical session while an earlier turn of a spawned
        sota-zai or basic Z.AI agent promoted ``aawm-session-owner-redispatch-v1``
        onto Z.AI. Later turns of that agent must follow the derived owner.
        A missing or same-host derived record leaves the canonical owner in
        place. A durable-cache error also leaves it in place so this extra
        read cannot fail a request the canonical path could still serve.
        """

        if is_auto_review or session_owner_identity is None:
            return None
        if sa.is_session_owner_redispatch_effective_identity(session_owner_identity):
            return None
        if sa.request_has_effective_session_identity(request):
            return None
        if not isinstance(session_owner_record, dict):
            return None
        derived_identity = sa.derive_session_owner_effective_identity(session_owner_identity)
        if derived_identity is None:
            return None
        derived_record, derived_cache_key, derived_error = await sa.get_session_owner_record(
            session_identity=derived_identity,
            request=request,
            wait_for_foreign_reservation=True,
        )
        if derived_error is not None or not isinstance(derived_record, dict):
            return None
        if sa._record_state(derived_record) != "owned":
            return None
        canonical_host = sa._hosted_provider_from_attributes(sa._owner_attributes(session_owner_record))
        derived_host = sa._hosted_provider_from_attributes(sa._owner_attributes(derived_record))
        if not derived_host or derived_host == canonical_host:
            return None
        derived_affinity = sa.owner_record_as_affinity_hint(derived_record)
        if derived_affinity is None:
            return None
        if (
            _find_codex_auto_agent_affinity_candidate(
                derived_affinity,
                alias_model=alias_model,
                client_product_label=client_product_label,
                request=request,
            )
            is None
        ):
            return None
        return derived_identity, derived_record, derived_cache_key

    async def _reselect_owned_affinity_with_effective_identity(
        *,
        candidate: Optional[dict[str, Any]],
        failure_phase: str,
        mismatch_reason: str,
    ) -> dict[str, Any]:
        if not replay_safe:
            replay_safety_detail = {"replay_safety": replay_safety}
            sa.raise_session_owner_redispatch_required(
                session_identity=session_owner_identity,
                alias_model=alias_model,
                candidate=candidate,
                failure_phase="session_owner_redispatch_previous_response_id",
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=session_owner_identity,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason=mismatch_reason,
                ),
                request=request,
                **replay_safety_detail,
            )
        if session_owner_identity is None:
            sa.raise_session_owner_redispatch_required(
                session_identity=None,
                alias_model=alias_model,
                candidate=candidate,
                failure_phase="session_owner_redispatch_missing_identity",
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=None,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason="session_owner: missing canonical identity",
                ),
                request=request,
            )
        if sa.request_has_effective_session_identity(request) and not is_auto_review:
            sa.raise_session_owner_redispatch_required(
                session_identity=session_owner_identity,
                alias_model=alias_model,
                candidate=candidate,
                failure_phase="session_owner_effective_identity_conflict",
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=session_owner_identity,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason=mismatch_reason,
                ),
                request=request,
            )
        lease_cleared = sa.clear_expected_non_held_request_session_owner_lease(
            request,
            expected_session_identity=session_owner_identity,
        )
        if not lease_cleared:
            sa.raise_session_owner_redispatch_required(
                session_identity=session_owner_identity,
                alias_model=alias_model,
                candidate=candidate,
                failure_phase="session_owner_held_lease_on_identity_transition",
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=session_owner_identity,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner") if isinstance(session_owner_record, dict) else None,
                    mismatch_reason=("session_owner: held lease cannot transition to derived identity"),
                ),
                request=request,
            )
        effective_identity = sa.activate_session_owner_redispatch_effective_identity(
            request=request,
            base_session_identity=session_owner_identity,
            replace_existing_auto_review_owner=is_auto_review,
        )
        if effective_identity is None:
            effective_identity_conflict = sa.request_has_effective_session_identity(request)
            sa.raise_session_owner_redispatch_required(
                session_identity=session_owner_identity,
                alias_model=alias_model,
                candidate=candidate,
                failure_phase=(
                    "session_owner_effective_identity_conflict" if effective_identity_conflict else failure_phase
                ),
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=session_owner_identity,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason=mismatch_reason,
                ),
                request=request,
            )
        replay_safety_kwarg = {"_replay_safety": replay_safety} if replay_safety is not None else {}
        return await _select_codex_auto_agent_candidate(
            request=request,
            request_body=request_body,
            excluded_candidate_keys=excluded_candidate_keys,
            **replay_safety_kwarg,
        )

    if isinstance(session_owner_record, dict) and sa._record_state(session_owner_record) == "owned":
        cursor_effective_record: Optional[dict[str, Any]] = None
        cursor_effective_identity: Optional[str] = None
        cursor_effective_cache_key: Optional[str] = None
        if (
            not is_auto_review
            and sa._hosted_provider_from_attributes(sa._owner_attributes(session_owner_record)) == "cursor"
        ):
            cursor_effective_identity = (
                session_owner_identity
                if sa.is_session_owner_redispatch_effective_identity(session_owner_identity)
                else sa.derive_session_owner_effective_identity(session_owner_identity)
            )
            if cursor_effective_identity is None:
                sa.raise_session_owner_redispatch_required(
                    session_identity=session_owner_identity,
                    alias_model=alias_model,
                    failure_phase="session_owner_rediscovery_unavailable",
                    guard=sa.SessionOwnerGuardResult(
                        decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                        session_identity=session_owner_identity,
                        cache_key=_cache_key,
                        owner_record=session_owner_record,
                        owner_id=session_owner_record.get("owner"),
                        mismatch_reason="session_owner: Cursor rediscovery identity unavailable",
                    ),
                    request=request,
                )
            (
                cursor_effective_record,
                cursor_effective_cache_key,
                cursor_effective_error,
            ) = await sa.get_session_owner_record(
                session_identity=cursor_effective_identity,
                request=request,
                wait_for_foreign_reservation=True,
            )
            if cursor_effective_error is not None:
                sa.raise_session_owner_redispatch_required(
                    session_identity=cursor_effective_identity,
                    alias_model=alias_model,
                    failure_phase="session_owner_rediscovery_unavailable",
                    guard=sa.SessionOwnerGuardResult(
                        decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                        session_identity=cursor_effective_identity,
                        cache_key=cursor_effective_cache_key,
                        owner_record=cursor_effective_record,
                        owner_id=(
                            cursor_effective_record.get("owner") if isinstance(cursor_effective_record, dict) else None
                        ),
                        mismatch_reason=cursor_effective_error,
                    ),
                    request=request,
                )
            if cursor_effective_record is None:
                # The base Cursor owner remains authoritative for the initial
                # request. Do not activate an unproven derived identity.
                if sa.is_session_owner_redispatch_effective_identity(session_owner_identity):
                    sa.raise_session_owner_redispatch_required(
                        session_identity=session_owner_identity,
                        alias_model=alias_model,
                        failure_phase="session_owner_rediscovery_unavailable",
                        guard=sa.SessionOwnerGuardResult(
                            decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                            session_identity=session_owner_identity,
                            cache_key=_cache_key,
                            owner_record=session_owner_record,
                            owner_id=session_owner_record.get("owner"),
                            mismatch_reason=("session_owner: derived Cursor owner record unavailable"),
                        ),
                        request=request,
                    )
                affinity = sa.owner_record_as_strict_affinity_hint(
                    session_owner_record,
                    preserve_account_identity=True,
                )
            elif sa._record_state(cursor_effective_record) == "owned":
                if cursor_effective_identity != session_owner_identity:
                    activated_identity = sa.activate_session_owner_redispatch_effective_identity(
                        request=request,
                        base_session_identity=session_owner_identity,
                        replace_existing_auto_review_owner=is_auto_review,
                    )
                    if activated_identity != cursor_effective_identity:
                        sa.raise_session_owner_redispatch_required(
                            session_identity=session_owner_identity,
                            alias_model=alias_model,
                            failure_phase="session_owner_effective_identity_conflict",
                            guard=sa.SessionOwnerGuardResult(
                                decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                                session_identity=session_owner_identity,
                                cache_key=_cache_key,
                                owner_record=session_owner_record,
                                owner_id=session_owner_record.get("owner"),
                                mismatch_reason=("session_owner: Cursor derived identity could " "not be activated"),
                            ),
                            request=request,
                        )
                session_owner_identity = cursor_effective_identity
                session_owner_record = cursor_effective_record
                _cache_key = cursor_effective_cache_key
                affinity = sa.owner_record_as_strict_affinity_hint(
                    cursor_effective_record,
                    preserve_account_identity=True,
                )
            else:
                sa.raise_session_owner_redispatch_required(
                    session_identity=cursor_effective_identity,
                    alias_model=alias_model,
                    failure_phase="session_owner_rediscovery_unavailable",
                    guard=sa.SessionOwnerGuardResult(
                        decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                        session_identity=cursor_effective_identity,
                        cache_key=cursor_effective_cache_key,
                        owner_record=cursor_effective_record,
                        owner_id=(
                            cursor_effective_record.get("owner") if isinstance(cursor_effective_record, dict) else None
                        ),
                        mismatch_reason=("session_owner: Cursor derived owner is not owned"),
                    ),
                    request=request,
                )
        else:
            derived_owner = await _cross_provider_derived_owner()
            if derived_owner is not None:
                derived_identity, derived_record, derived_cache_key = derived_owner
                lease_cleared = sa.clear_expected_non_held_request_session_owner_lease(
                    request,
                    expected_session_identity=session_owner_identity,
                )
                activated_identity = (
                    sa.activate_session_owner_redispatch_effective_identity(
                        request=request,
                        base_session_identity=session_owner_identity,
                    )
                    if lease_cleared
                    else None
                )
                if activated_identity == derived_identity:
                    session_owner_identity = derived_identity
                    session_owner_record = derived_record
                    _cache_key = derived_cache_key
            affinity = sa.owner_record_as_affinity_hint(
                session_owner_record,
                preserve_account_identity=True,
            )
        session_owner_guard_meta.update(
            {
                "decision": "compatible_owner",
                "provenance": sa.build_session_owner_provenance(
                    session_identity=session_owner_identity,
                    decision="compatible_owner",
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    cache_key=_cache_key,
                ),
            }
        )
        if affinity is None:
            # Owned but unusable attributes => fail before free selection.
            sa.raise_session_owner_redispatch_required(
                session_identity=session_owner_identity,
                alias_model=alias_model,
                failure_phase="session_owner_owned_record_unusable",
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=session_owner_identity,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason="session_owner: owned record missing usable attributes",
                    provenance=sa.build_session_owner_provenance(
                        session_identity=session_owner_identity,
                        decision="redispatch_required",
                        owner_record=session_owner_record,
                        owner_id=session_owner_record.get("owner"),
                        mismatch_reason="session_owner: owned record missing usable attributes",
                        cache_key=_cache_key,
                    ),
                ),
                request=request,
            )
    elif isinstance(session_owner_record, dict) and sa._record_state(session_owner_record) == "reserved":
        sa.raise_session_owner_redispatch_required(
            session_identity=session_owner_identity,
            alias_model=alias_model,
            failure_phase="session_owner_competing_reservation",
            guard=sa.SessionOwnerGuardResult(
                decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                session_identity=session_owner_identity,
                cache_key=_cache_key,
                owner_record=session_owner_record,
                owner_id=session_owner_record.get("owner"),
                mismatch_reason="session_owner: concurrent reservation held by another request",
                provenance=sa.build_session_owner_provenance(
                    session_identity=session_owner_identity,
                    decision="redispatch_required",
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason="session_owner: concurrent reservation held by another request",
                    cache_key=_cache_key,
                ),
            ),
            request=request,
        )
    elif sa.request_has_effective_session_identity(request):
        affinity_bypassed = True
    elif request_mode == "ordinary_continuation":
        affinity = (
            stock_fork_affinity
            if stock_fork_affinity_checked
            else await _get_codex_session_affinity(session_key)
        )
    elif request_mode == "fresh_redispatch":
        existing_affinity = await _get_codex_session_affinity(session_key)
        if existing_affinity is not None:
            affinity_bypassed = True

    affinity = _codex_oauth_mod._codex_oauth_resolve_affinity(
        durable_affinity=affinity,
        token_affinity=token_affinity,
        conflict_message=("Codex OAuth continuation affinity state conflicts " "with durable session affinity."),
    )
    authenticated_token_affinity = token_affinity is not None

    account_failover_context = _get_codex_oauth_request_local_failover_context(
        request,
        candidate=affinity,
    )
    portable_account_failover = bool(
        account_failover_context is not None
        and account_failover_context.get("portable_replay")
    )
    owned_account_pin = _owned_session_owner_record_pins_account_identity(
        session_owner_record,
        affinity,
    )
    account_identity_pinned = (
        (has_account_bound_state or owned_account_pin)
        and not portable_account_failover
    )
    effective_account_bound_state = (
        has_account_bound_state or account_identity_pinned
    )
    if affinity is not None and portable_account_failover:
        affinity = dict(affinity)
        for field in (
            "codex_oauth_account_label",
            "codex_oauth_account_hash",
            "codex_oauth_lane_key",
        ):
            affinity.pop(field, None)

    affinity = _apply_codex_oauth_inventory_affinity_policy(
        affinity,
        account_bound=account_identity_pinned,
        inventory=codex_oauth_inventory,
    )
    affinity_selection_reason = (
        _codex_oauth_mod._codex_oauth_affinity_selection_reason(affinity) if affinity is not None else None
    )
    if (
        provider_owned_continuation
        and affinity is None
        and session_owner_record is None
        and session_key is not None
        and _has_continuation_state(request_body)
    ):
        encrypted_reasoning = _aawm_selection._extract_single_encrypted_reasoning_item(
            request_body
        )
        if encrypted_reasoning is not None:
            input_items = request_body.get("input")
            reasoning_removed = False
            remaining_items = []
            for item in (input_items if isinstance(input_items, list) else ()):
                if (
                    not reasoning_removed
                    and isinstance(item, Mapping)
                    and item.get("type") == "reasoning"
                    and item.get("encrypted_content") == encrypted_reasoning
                ):
                    reasoning_removed = True
                    continue
                remaining_items.append(item)
            request_without_issued_reasoning = dict(request_body)
            request_without_issued_reasoning["input"] = remaining_items
            assert _has_continuation_state is not None
            if _has_continuation_state(request_without_issued_reasoning):
                encrypted_reasoning = None
        if encrypted_reasoning is not None:
            producer = await sa.consume_issued_reasoning_proof(
                session_key=session_key,
                session_identity=session_owner_identity,
                encrypted_content=encrypted_reasoning,
            )
            if producer is not None:
                affinity = sa.owner_attributes_as_affinity_hint(
                    producer,
                    preserve_account_identity=True,
                    affinity_state_source="issued_reasoning_proof",
                )
                if affinity is not None:
                    affinity["affinity_state_source"] = "issued_reasoning_proof"
    ohmypi_client_history_without_owner = (
        _normalize_tui_family(client_product_label) == "ohmypi"
        and affinity is None
        and (sa._record_state(session_owner_record) if isinstance(session_owner_record, dict) else None) is None
        and not has_previous_response_id
    )
    if (
        provider_owned_continuation
        and affinity is None
        and not (is_auto_review and replay_safe)
        and not ohmypi_client_history_without_owner
    ):
        owner_state = sa._record_state(session_owner_record) if isinstance(session_owner_record, dict) else None
        owner_id = session_owner_record.get("owner") if isinstance(session_owner_record, dict) else None
        mismatch_reason = (
            "session_owner: provider-owned continuation requires an "
            "owned durable owner record or compatible affinity "
            f"(state={owner_state or 'missing'})"
        )
        sa.raise_session_owner_redispatch_required(
            session_identity=session_owner_identity,
            alias_model=alias_model,
            candidate=None,
            failure_phase="session_owner_continuation_no_owner_affinity",
            guard=sa.SessionOwnerGuardResult(
                decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                session_identity=session_owner_identity,
                cache_key=_cache_key,
                owner_record=session_owner_record,
                owner_id=owner_id,
                mismatch_reason=mismatch_reason,
                provenance=sa.build_session_owner_provenance(
                    session_identity=session_owner_identity,
                    decision="redispatch_required",
                    owner_record=session_owner_record,
                    owner_id=owner_id,
                    mismatch_reason=mismatch_reason,
                    cache_key=_cache_key,
                ),
            ),
            request=request,
        )
    if _affinity_pins_xai_oauth_account_identity(affinity):
        account_identity_pinned = True
        effective_account_bound_state = True
    if affinity is not None:
        affinity_candidate = _find_codex_auto_agent_affinity_candidate(
            affinity,
            alias_model=alias_model,
            client_product_label=client_product_label,
            request=request,
        )
        if affinity_candidate is None:
            if (
                isinstance(session_owner_record, dict)
                and sa._record_state(session_owner_record) == "owned"
                and not authenticated_token_affinity
                and (
                    # Preserve ordinary account-bound owner pinning while
                    # allowing portable auto-review history to move under its
                    # request-local redispatch identity.
                    (is_auto_review and replay_safe)
                    or not (account_identity_pinned and _affinity_pins_account_identity(affinity) and replay_safe)
                )
            ):
                return await _reselect_owned_affinity_with_effective_identity(
                    candidate={
                        "provider": affinity.get("provider"),
                        "model": affinity.get("model"),
                        "route_family": affinity.get("route_family"),
                        "last_resort": bool(affinity.get("last_resort")),
                    },
                    failure_phase="session_owner_owned_affinity_removed",
                    mismatch_reason=("session_owner: no compatible alias candidate for owned route"),
                )
            if account_identity_pinned and _affinity_pins_account_identity(affinity):
                pinned_candidate_shape = {
                    "provider": affinity.get("provider"),
                    "model": affinity.get("model"),
                    "route_family": affinity.get("route_family"),
                    "last_resort": bool(affinity.get("last_resort")),
                }
                for field in (
                    "codex_oauth_account_label",
                    "codex_oauth_account_hash",
                    "codex_oauth_lane_key",
                    "xai_oauth_account_label",
                    "xai_oauth_account_hash",
                    "xai_oauth_scope_identity",
                    "xai_oauth_lane_key",
                ):
                    if affinity.get(field) is not None:
                        pinned_candidate_shape[field] = affinity.get(field)
                if authenticated_token_affinity:
                    _raise_codex_auto_agent_authenticated_continuation_unavailable(
                        candidate=pinned_candidate_shape,
                        lane_key=affinity.get("codex_oauth_lane_key"),
                        cooldown_seconds=0.0,
                        alias_model=alias_model,
                        failure_phase="account_bound_owner_unavailable",
                    )
                _raise_codex_auto_agent_redispatch_required(
                    candidate=pinned_candidate_shape,
                    lane_key=_affinity_account_lane(affinity),
                    cooldown_seconds=0.0,
                    error_tokens=set(),
                    alias_model=alias_model,
                    error_class="candidate_unavailable",
                    cooldown_scope="account",
                    failure_phase="account_bound_owner_unavailable",
                    attempted_provider_call=False,
                )
            pinned_candidate_shape = {
                "provider": affinity.get("provider"),
                "model": affinity.get("model"),
                "route_family": affinity.get("route_family"),
                "last_resort": bool(affinity.get("last_resort")),
            }
            for field in (
                "codex_oauth_account_label",
                "codex_oauth_account_hash",
                "codex_oauth_lane_key",
                "xai_oauth_account_label",
                "xai_oauth_account_hash",
                "xai_oauth_scope_identity",
                "xai_oauth_lane_key",
            ):
                if affinity.get(field) is not None:
                    pinned_candidate_shape[field] = affinity.get(field)
            _raise_codex_auto_agent_redispatch_required(
                candidate=pinned_candidate_shape,
                lane_key=_affinity_account_lane(affinity),
                cooldown_seconds=0.0,
                error_tokens=set(),
                alias_model=alias_model,
                failure_phase="affinity_continuation_removed",
                attempted_provider_call=False,
            )
        assert affinity_candidate is not None
        affinity_state = await _build_codex_auto_agent_affinity_candidate_state(
            request,
            candidate_template=affinity_candidate,
            affinity=affinity,
            excluded_candidate_keys=excluded_candidate_keys,
        )
        if (
            request_mode == "ordinary_continuation"
            and isinstance(session_owner_record, dict)
            and sa._record_state(session_owner_record) == "owned"
            and _candidate_matches_affinity(
                affinity_state["candidate"],
                affinity,
            )
            and (
                not (account_identity_pinned and _affinity_pins_account_identity(affinity))
                or affinity_state.get("lane_key") == _affinity_account_lane(affinity)
            )
            and affinity_state.get("skip_reason") is None
            and 0 < affinity_state["cooldown_seconds"] <= 1.0
        ):
            await asyncio.sleep(min(affinity_state["cooldown_seconds"], 1.0))
            affinity_state = await _build_codex_auto_agent_affinity_candidate_state(
                request,
                candidate_template=affinity_candidate,
                affinity=affinity,
                excluded_candidate_keys=excluded_candidate_keys,
            )
            if affinity_state["cooldown_seconds"] > 0:
                if authenticated_token_affinity:
                    _raise_codex_auto_agent_authenticated_continuation_unavailable(
                        candidate=affinity_state["candidate"],
                        lane_key=affinity_state.get("lane_key"),
                        cooldown_seconds=affinity_state["cooldown_seconds"],
                        alias_model=alias_model,
                        failure_phase=affinity_state.get("failure_phase") or "affinity_account_cooldown",
                        skipped_candidates=_build_auto_agent_skipped_candidates_from_states([affinity_state]),
                        terminal_reset=affinity_state.get("terminal_reset"),
                    )
                _raise_codex_auto_agent_in_flight_cooldown(
                    candidate=affinity_state["candidate"],
                    lane_key=affinity_state.get("lane_key"),
                    cooldown_seconds=affinity_state["cooldown_seconds"],
                )
        if _candidate_matches_affinity(
            affinity_state["candidate"],
            affinity,
        ) and _is_auto_agent_candidate_state_available(affinity_state):
            return _attach_account_bound_selection_metadata(
                _attach_session_owner_selection_fields(
                    _attach_aawm_alias_routing_state_sources(
                        {
                            **affinity_state,
                            "alias_model": alias_model,
                            "session_key": session_key,
                            "selection_reason": (affinity_selection_reason or "session_affinity"),
                            "skipped": [],
                            "in_flight_session": True,
                            "request_mode": request_mode,
                            "redispatch_ordinal": redispatch_ordinal,
                            "affinity_bypassed": affinity_bypassed,
                            "_stock_fork_body_fingerprint": stock_fork_body_fingerprint,
                            "_stock_fork_prefix_end": stock_fork_prefix_end,
                            "_stock_fork_opaque_reasoning_indexes": (
                                stock_fork_opaque_reasoning_indexes
                            ),
                            "_stock_fork_goal_output_indexes": (
                                stock_fork_goal_output_indexes
                            ),
                        },
                        affinity=affinity,
                        selected_state=affinity_state,
                    ),
                    canonical_session_identity=canonical_session_identity,
                    session_owner_guard=type("G", (), session_owner_guard_meta)(),
                    session_owner_identity=session_owner_identity,
                ),
                has_account_bound_state=effective_account_bound_state,
                affinity=affinity,
            )
        if (
            isinstance(session_owner_record, dict)
            and sa._record_state(session_owner_record) == "owned"
            and not authenticated_token_affinity
        ):
            if (
                account_identity_pinned
                and _affinity_pins_account_identity(affinity)
                and _candidate_matches_affinity(
                    affinity_state["candidate"],
                    affinity,
                )
            ):
                _raise_codex_auto_agent_redispatch_required(
                    candidate=dict(affinity_state.get("candidate") or {}),
                    lane_key=affinity_state.get("lane_key") or _affinity_account_lane(affinity),
                    cooldown_seconds=0.0,
                    error_tokens=set(),
                    alias_model=alias_model,
                    error_class="candidate_unavailable",
                    cooldown_scope="account",
                    failure_phase="account_bound_owner_unavailable",
                    attempted_provider_call=False,
                    skipped_candidates=_build_auto_agent_skipped_candidates_from_states([affinity_state]),
                )
            return await _reselect_owned_affinity_with_effective_identity(
                candidate=affinity_state.get("candidate"),
                failure_phase="session_owner_owned_affinity_unavailable",
                mismatch_reason="session_owner: owner candidate unavailable",
            )
        if account_identity_pinned and _affinity_pins_account_identity(affinity):
            if authenticated_token_affinity:
                _raise_codex_auto_agent_authenticated_continuation_unavailable(
                    candidate=dict(affinity_state.get("candidate") or affinity),
                    lane_key=affinity_state.get("lane_key") or affinity.get("codex_oauth_lane_key"),
                    cooldown_seconds=0.0,
                    alias_model=alias_model,
                    error_class="candidate_unavailable",
                    failure_phase="account_bound_owner_unavailable",
                    skipped_candidates=_build_auto_agent_skipped_candidates_from_states([affinity_state]),
                    terminal_reset=affinity_state.get("terminal_reset"),
                )
            _raise_codex_auto_agent_redispatch_required(
                candidate=dict(affinity_state.get("candidate") or affinity),
                lane_key=affinity_state.get("lane_key") or _affinity_account_lane(affinity),
                cooldown_seconds=0.0,
                error_tokens=set(),
                alias_model=alias_model,
                error_class="candidate_unavailable",
                cooldown_scope="account",
                failure_phase="account_bound_owner_unavailable",
                attempted_provider_call=False,
                skipped_candidates=_build_auto_agent_skipped_candidates_from_states([affinity_state]),
            )
        if affinity_state["cooldown_seconds"] > 0:
            # Owned/cooldown owner is unavailable: fail before free selection.
            if (
                session_owner_record is not None
                and sa._record_state(session_owner_record) == "owned"
                and not authenticated_token_affinity
            ):
                return await _reselect_owned_affinity_with_effective_identity(
                    candidate=affinity_state.get("candidate"),
                    failure_phase="session_owner_owner_cooldown",
                    mismatch_reason="session_owner: owner unavailable (cooldown)",
                )
            if authenticated_token_affinity:
                _raise_codex_auto_agent_authenticated_continuation_unavailable(
                    candidate=affinity_state["candidate"],
                    lane_key=affinity_state.get("lane_key"),
                    cooldown_seconds=affinity_state["cooldown_seconds"],
                    alias_model=alias_model,
                    failure_phase=affinity_state.get("failure_phase") or "affinity_account_cooldown",
                    skipped_candidates=_build_auto_agent_skipped_candidates_from_states([affinity_state]),
                    terminal_reset=affinity_state.get("terminal_reset"),
                )
            _raise_codex_auto_agent_in_flight_cooldown(
                candidate=affinity_state["candidate"],
                lane_key=affinity_state.get("lane_key"),
                cooldown_seconds=affinity_state["cooldown_seconds"],
            )
        affinity_skipped = _build_auto_agent_skipped_candidates_from_states([affinity_state])
        terminal_reset = _build_codex_oauth_terminal_reset_information([affinity_state])
        redispatch_candidate = dict(affinity_state["candidate"])
        if terminal_reset is not None:
            redispatch_candidate["_codex_oauth_terminal_reset"] = terminal_reset
        if authenticated_token_affinity:
            _raise_codex_auto_agent_authenticated_continuation_unavailable(
                candidate=redispatch_candidate,
                lane_key=affinity_state.get("lane_key"),
                cooldown_seconds=0.0,
                alias_model=alias_model,
                error_class=(
                    "usage_limit_reached"
                    if affinity_state.get("skip_reason") == "quota_exhausted"
                    else "candidate_unavailable"
                ),
                failure_phase=affinity_state.get("failure_phase") or "affinity_account_unavailable",
                skipped_candidates=affinity_skipped,
                terminal_reset=terminal_reset,
            )
        _raise_codex_auto_agent_redispatch_required(
            candidate=redispatch_candidate,
            lane_key=affinity_state.get("lane_key"),
            cooldown_seconds=0.0,
            error_tokens=set(),
            alias_model=alias_model,
            error_class=(
                "usage_limit_reached"
                if affinity_state.get("skip_reason") == "quota_exhausted"
                else "candidate_unavailable"
            ),
            cooldown_scope="account",
            failure_phase=affinity_state.get("failure_phase") or "affinity_account_unavailable",
            attempted_provider_call=False,
            skipped_candidates=affinity_skipped,
        )

    in_flight_session = bool(
        provider_owned_continuation
        or affinity_bypassed
        or affinity is not None
        or (isinstance(session_owner_record, dict) and sa._record_state(session_owner_record) == "owned")
        or sa.request_has_effective_session_identity(request)
    )
    candidates = _resolve_aawm_alias_selection_enumeration(
        request,
        alias_model,
        ingress="codex",
        client_product_label=client_product_label,
    ).candidates
    if any(candidate.get("provider") == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER for candidate in candidates):
        await _hydrate_alibaba_token_plan_quota_observations()
    cleared_subscription_identities: set[str] = set()
    for candidate in candidates:
        if candidate.get("provider") != _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER:
            continue
        subscription_identity = subscription_identity_for_candidate(candidate)
        if not subscription_identity or subscription_identity in cleared_subscription_identities:
            continue
        cleared_subscription_identities.add(subscription_identity)
        alibaba_evidence, _alibaba_windows = _alibaba_token_plan_quota_evidence(
            subscription_identity=subscription_identity,
        )
        if alibaba_evidence is None:
            continue
        if _alibaba_token_plan_positive_windows_can_clear_account_cooldown(
            alibaba_evidence,
            now_epoch=time.time(),
        ):
            await _clear_alibaba_token_plan_account_quota_cooldown(
                alibaba_evidence
            )
    if any(
        candidate.get("provider")
        == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER
        for candidate in candidates
    ):
        await _hydrate_zai_coding_plan_quota_observations()
        zai_evidence, _zai_windows = _zai_coding_plan_quota_evidence()
        active_generation_id, active_observed_at = active_zai_account_quota_publication()
        if (
            isinstance(zai_evidence, dict)
            and zai_evidence.get("generation_id")
            and zai_evidence.get("generation_complete") is True
            and zai_evidence.get("recovery_bearing") is True
            and zai_generation_can_clear_cooldown(
                zai_evidence,
                active_generation_id=active_generation_id,
                active_observed_at=active_observed_at,
            )
        ):
            await _clear_zai_coding_plan_account_quota_cooldown(
                zai_evidence,
                active_generation_id=active_generation_id,
                active_observed_at=active_observed_at,
            )
    states = await _build_codex_auto_agent_candidate_states(
        request,
        alias_model=alias_model,
        client_product_label=client_product_label,
        excluded_candidate_keys=excluded_candidate_keys,
        candidates=candidates,
        include_candidate_semantic_ineligibility=(
            _candidate_semantic_marker_consult_eligible(
                request_mode=request_mode,
                has_continuation_state=provider_owned_continuation,
                has_previous_response_id=has_previous_response_id,
                has_account_bound_state=effective_account_bound_state,
                in_flight_session=in_flight_session,
            )
        ),
    )
    skipped = _build_auto_agent_skipped_candidates_from_states(states)
    request.state.aawm_alias_terminal_skipped_candidates = skipped

    state = _select_available_state(
        request,
        states,
        ingress="codex",
        last_resort=False,
        request_mode=request_mode,
    )
    if state is not None:
        if int(state.get("failover_ordinal") or 0) > 0:
            selection_reason = "codex_oauth_account_failover"
        else:
            quota_selection = state.get("quota_selection")
            selection_reason = (
                quota_selection.get("selection_reason")
                if isinstance(quota_selection, dict)
                and quota_selection.get("selection_reason")
                and quota_selection.get("balancing_applied") is True
                else "first_available"
            )
        return _attach_account_bound_selection_metadata(
            _attach_session_owner_selection_fields(
                _attach_aawm_alias_routing_state_sources(
                    {
                        **state,
                        "alias_model": alias_model,
                        "session_key": session_key,
                        "selection_reason": selection_reason,
                        "skipped": skipped,
                        "request_mode": request_mode,
                        "redispatch_ordinal": redispatch_ordinal,
                        "affinity_bypassed": affinity_bypassed,
                        "in_flight_session": in_flight_session,
                        "_stock_fork_body_fingerprint": stock_fork_body_fingerprint,
                        "_stock_fork_prefix_end": stock_fork_prefix_end,
                        "_stock_fork_opaque_reasoning_indexes": (
                            stock_fork_opaque_reasoning_indexes
                        ),
                        "_stock_fork_goal_output_indexes": (
                            stock_fork_goal_output_indexes
                        ),
                    },
                    selected_state=state,
                ),
                canonical_session_identity=canonical_session_identity,
                session_owner_guard=type("G", (), session_owner_guard_meta)(),
                session_owner_identity=session_owner_identity,
            ),
            has_account_bound_state=effective_account_bound_state,
            affinity=affinity,
        )

    state = _select_available_state(
        request,
        states,
        ingress="codex",
        last_resort=True,
        request_mode=request_mode,
    )
    if state is not None:
        if (
            in_flight_session
            and request_mode != "fresh_redispatch"
            and state["candidate"].get("provider") in {"cursor_agent", "xai"}
        ):
            mismatch_reason = (
                "session_owner: last-resort provider selection would reuse "
                "an in-flight session identity"
            )
            sa.raise_session_owner_redispatch_required(
                session_identity=session_owner_identity,
                alias_model=alias_model,
                candidate=state["candidate"],
                failure_phase="session_owner_last_resort_in_flight_session",
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=session_owner_identity,
                    cache_key=_cache_key,
                    owner_record=(
                        session_owner_record
                        if isinstance(session_owner_record, dict)
                        else None
                    ),
                    mismatch_reason=mismatch_reason,
                ),
                request=request,
                attempted_provider_call=False,
            )
        if _candidate_uses_codex_oauth(state["candidate"]):
            skipped[:] = [
                entry
                for entry in skipped
                if (entry.get("provider"), entry.get("model"), entry.get("lane_key"))
                != (
                    state["candidate"].get("provider"),
                    state["candidate"].get("model"),
                    state.get("lane_key"),
                )
            ]
        if int(state.get("failover_ordinal") or 0) > 0:
            selection_reason = "codex_oauth_account_failover"
        else:
            quota_selection = state.get("quota_selection")
            selection_reason = (
                quota_selection.get("selection_reason")
                if isinstance(quota_selection, dict) and quota_selection.get("selection_reason")
                else "last_resort"
            )
        return _attach_account_bound_selection_metadata(
            _attach_session_owner_selection_fields(
                _attach_aawm_alias_routing_state_sources(
                    {
                        **state,
                        "alias_model": alias_model,
                        "session_key": session_key,
                        "selection_reason": selection_reason,
                        "skipped": skipped,
                        "request_mode": request_mode,
                        "redispatch_ordinal": redispatch_ordinal,
                        "affinity_bypassed": affinity_bypassed,
                        "in_flight_session": in_flight_session,
                        "_stock_fork_body_fingerprint": stock_fork_body_fingerprint,
                        "_stock_fork_prefix_end": stock_fork_prefix_end,
                        "_stock_fork_opaque_reasoning_indexes": (
                            stock_fork_opaque_reasoning_indexes
                        ),
                        "_stock_fork_goal_output_indexes": (
                            stock_fork_goal_output_indexes
                        ),
                    },
                    selected_state=state,
                ),
                canonical_session_identity=canonical_session_identity,
                session_owner_guard=type("G", (), session_owner_guard_meta)(),
                session_owner_identity=session_owner_identity,
            ),
            has_account_bound_state=effective_account_bound_state,
            affinity=affinity,
        )

    detail: dict[str, Any] = {
        "error": {
            "message": ("All Codex auto-agent alias candidates are currently " "cooled down or unavailable."),
            "type": "rate_limit_error",
            "code": "aawm_codex_auto_agent_all_candidates_cooling_down",
        },
        "alias_model": alias_model,
        "route_family": "codex_responses",
        "failure_phase": "alias_selection_cooling_down",
        "attempted_provider_call": any(
            candidate.get("attempted_provider_call") is True for candidate in skipped if isinstance(candidate, dict)
        ),
        "provider_returned": any(
            candidate.get("provider_returned") is True for candidate in skipped if isinstance(candidate, dict)
        ),
        "status_code": 429,
        "candidates": _redact_auto_agent_account_identity(
            skipped,
            redact_cooldown_keys=True,
        ),
    }
    terminal_reset = _build_codex_oauth_terminal_reset_information(states)
    if terminal_reset is not None:
        detail["terminal_reset"] = _redact_auto_agent_account_identity(
            terminal_reset,
            redact_cooldown_keys=True,
        )
    raise HTTPException(
        status_code=429,
        detail=detail,
    )


# ---------------------------------------------------------------------------
# Anthropic selector
# ---------------------------------------------------------------------------


async def _select_anthropic_auto_agent_candidate(  # noqa: PLR0915
    *,
    request: Request,
    request_body: dict[str, Any],
    excluded_candidate_keys: Optional[AbstractSet[str]] = None,
) -> dict[str, Any]:
    assert _resolve_anthropic_session_key is not None
    assert _has_continuation_state is not None
    assert _has_account_bound_state is not None
    assert _get_anthropic_session_affinity is not None
    assert _extract_client_product_label is not None
    alias_model = _lookup_active_snapshot_canonical_alias(
        request_body.get("model"),
        request=request,
    )
    if alias_model is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": "The requested model is not an active configured AAWM alias.",
                    "type": "invalid_request_error",
                    "code": "aawm_alias_unknown_or_config_unavailable",
                }
            },
        )
    client_product_label = _extract_client_product_label(request, request_body)
    session_key = _resolve_anthropic_session_key(
        request,
        request_body,
        alias_model=alias_model,
    )
    has_continuation_state = _has_continuation_state(request_body)
    has_previous_response_id = bool(request_body.get("previous_response_id"))
    has_account_bound_state = _has_account_bound_state(request_body)
    request_mode, redispatch_ordinal = _resolve_codex_request_mode_and_ordinal(
        has_continuation_state=has_continuation_state,
        request_body=request_body,
    )

    sa = _session_affinity_mod()
    canonical_session_identity = sa.resolve_canonical_session_identity(
        request,
        request_body,
    )
    session_owner_record, _cache_key, session_owner_error = await sa.get_session_owner_record(
        session_identity=canonical_session_identity,
        request=request,
        wait_for_foreign_reservation=True,
    )
    if session_owner_error is not None:
        sa.raise_session_owner_redispatch_required(
            session_identity=canonical_session_identity,
            alias_model=alias_model,
            failure_phase="session_owner_redis_unavailable",
            message=(
                "Session ownership could not be verified against durable storage. "
                "Fail closed before provider selection; redispatch with a new "
                "session identity after Redis recovers."
            ),
            guard=sa.SessionOwnerGuardResult(
                decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                session_identity=canonical_session_identity,
                cache_key=_cache_key,
                mismatch_reason=session_owner_error,
                provenance=sa.build_session_owner_provenance(
                    session_identity=canonical_session_identity,
                    decision="redispatch_required",
                    mismatch_reason=session_owner_error,
                    cache_key=_cache_key,
                ),
            ),
            request=request,
        )

    affinity = None
    affinity_bypassed = False
    session_owner_guard_meta = {
        "decision": "unowned",
        "owner_record": session_owner_record,
        "owner_id": (session_owner_record.get("owner") if isinstance(session_owner_record, dict) else None),
        "mismatch_reason": None,
        "provenance": sa.build_session_owner_provenance(
            session_identity=canonical_session_identity,
            decision="unowned",
            owner_record=session_owner_record,
            cache_key=_cache_key,
        ),
        "reservation_token": None,
        "held_reservation": False,
        "cache_key": _cache_key,
    }

    if isinstance(session_owner_record, dict) and sa._record_state(session_owner_record) == "owned":
        if request_mode == "fresh_redispatch" and has_continuation_state:
            sa.raise_session_owner_redispatch_required(
                session_identity=canonical_session_identity,
                alias_model=alias_model,
                failure_phase="session_owner_redispatch_metadata_cannot_bypass",
                message=(
                    "Redispatch metadata cannot erase or bypass ownership for an "
                    "existing session with continuation state. Start a fresh "
                    "dispatch with a new session identity."
                ),
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=canonical_session_identity,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason="session_owner: redispatch metadata cannot bypass owner",
                    provenance=sa.build_session_owner_provenance(
                        session_identity=canonical_session_identity,
                        decision="redispatch_required",
                        owner_record=session_owner_record,
                        owner_id=session_owner_record.get("owner"),
                        mismatch_reason="session_owner: redispatch metadata cannot bypass owner",
                        cache_key=_cache_key,
                    ),
                ),
                request=request,
            )
        affinity = sa.owner_record_as_strict_affinity_hint(
            session_owner_record,
            preserve_account_identity=True,
        )
        session_owner_guard_meta.update(
            {
                "decision": "compatible_owner",
                "provenance": sa.build_session_owner_provenance(
                    session_identity=canonical_session_identity,
                    decision="compatible_owner",
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    cache_key=_cache_key,
                ),
            }
        )
        if affinity is None:
            sa.raise_session_owner_redispatch_required(
                session_identity=canonical_session_identity,
                alias_model=alias_model,
                failure_phase="session_owner_owned_record_unusable",
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=canonical_session_identity,
                    cache_key=_cache_key,
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason="session_owner: owned record missing usable attributes",
                    provenance=sa.build_session_owner_provenance(
                        session_identity=canonical_session_identity,
                        decision="redispatch_required",
                        owner_record=session_owner_record,
                        owner_id=session_owner_record.get("owner"),
                        mismatch_reason="session_owner: owned record missing usable attributes",
                        cache_key=_cache_key,
                    ),
                ),
                request=request,
            )
    elif isinstance(session_owner_record, dict) and sa._record_state(session_owner_record) == "reserved":
        sa.raise_session_owner_redispatch_required(
            session_identity=canonical_session_identity,
            alias_model=alias_model,
            failure_phase="session_owner_competing_reservation",
            guard=sa.SessionOwnerGuardResult(
                decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                session_identity=canonical_session_identity,
                cache_key=_cache_key,
                owner_record=session_owner_record,
                owner_id=session_owner_record.get("owner"),
                mismatch_reason="session_owner: concurrent reservation held by another request",
                provenance=sa.build_session_owner_provenance(
                    session_identity=canonical_session_identity,
                    decision="redispatch_required",
                    owner_record=session_owner_record,
                    owner_id=session_owner_record.get("owner"),
                    mismatch_reason="session_owner: concurrent reservation held by another request",
                    cache_key=_cache_key,
                ),
            ),
            request=request,
        )
    elif request_mode == "ordinary_continuation":
        affinity = await _get_anthropic_session_affinity(session_key)
    elif request_mode == "fresh_redispatch":
        existing_affinity = await _get_anthropic_session_affinity(session_key)
        if existing_affinity is not None:
            affinity_bypassed = True

    account_failover_context = _get_codex_oauth_request_local_failover_context(
        request,
        candidate=affinity,
    )
    portable_account_failover = bool(
        account_failover_context is not None
        and account_failover_context.get("portable_replay")
    )
    owned_account_pin = _owned_session_owner_record_pins_account_identity(
        session_owner_record,
        affinity,
    )
    account_identity_pinned = (
        (has_account_bound_state or owned_account_pin)
        and not portable_account_failover
    )
    if affinity is not None and portable_account_failover:
        affinity = dict(affinity)
        for field in (
            "codex_oauth_account_label",
            "codex_oauth_account_hash",
            "codex_oauth_lane_key",
        ):
            affinity.pop(field, None)

    affinity = _apply_codex_oauth_inventory_affinity_policy(
        affinity,
        account_bound=account_identity_pinned,
    )
    effective_account_bound_state = bool(
        has_account_bound_state or account_identity_pinned
        or _affinity_pins_xai_oauth_account_identity(affinity)
    )
    if affinity is not None:
        affinity_candidate = _find_anthropic_auto_agent_affinity_candidate(
            affinity,
            alias_model=alias_model,
            client_product_label=client_product_label,
            request=request,
        )
        if affinity_candidate is None:
            pinned_candidate_shape = {
                "provider": affinity.get("provider"),
                "model": affinity.get("model"),
                "route_family": affinity.get("route_family"),
                "last_resort": bool(affinity.get("last_resort")),
            }
            for field in (
                "codex_oauth_account_label",
                "codex_oauth_account_hash",
                "codex_oauth_lane_key",
                "xai_oauth_account_label",
                "xai_oauth_account_hash",
                "xai_oauth_scope_identity",
                "xai_oauth_lane_key",
            ):
                if affinity.get(field) is not None:
                    pinned_candidate_shape[field] = affinity.get(field)
            _raise_anthropic_auto_agent_redispatch_required(
                candidate=pinned_candidate_shape,
                lane_key=_affinity_account_lane(affinity),
                cooldown_seconds=0.0,
                error_tokens=set(),
                alias_model=alias_model,
                failure_phase="affinity_continuation_removed",
                attempted_provider_call=False,
            )
        assert affinity_candidate is not None
        affinity_state = await _build_anthropic_auto_agent_affinity_candidate_state(
            request,
            candidate_template=affinity_candidate,
            affinity=affinity,
            excluded_candidate_keys=excluded_candidate_keys,
        )
        if _candidate_matches_affinity(
            affinity_state["candidate"],
            affinity,
        ) and _is_auto_agent_candidate_state_available(affinity_state):
            return _attach_account_bound_selection_metadata(
                _attach_session_owner_selection_fields(
                    _attach_aawm_alias_routing_state_sources(
                        {
                            **affinity_state,
                            "alias_model": alias_model,
                            "session_key": session_key,
                            "selection_reason": "session_affinity",
                            "skipped": [],
                            "in_flight_session": True,
                            "request_mode": request_mode,
                            "redispatch_ordinal": redispatch_ordinal,
                            "affinity_bypassed": affinity_bypassed,
                        },
                        affinity=affinity,
                        selected_state=affinity_state,
                    ),
                    canonical_session_identity=canonical_session_identity,
                    session_owner_guard=type("G", (), session_owner_guard_meta)(),
                ),
                has_account_bound_state=effective_account_bound_state,
                affinity=affinity,
            )
        if affinity_state["cooldown_seconds"] > 0:
            if session_owner_record is not None and sa._record_state(session_owner_record) == "owned":
                sa.raise_session_owner_redispatch_required(
                    session_identity=canonical_session_identity,
                    alias_model=alias_model,
                    candidate=affinity_state.get("candidate"),
                    failure_phase="session_owner_owner_cooldown",
                    guard=sa.SessionOwnerGuardResult(
                        decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                        session_identity=canonical_session_identity,
                        cache_key=_cache_key,
                        owner_record=session_owner_record,
                        owner_id=session_owner_record.get("owner"),
                        mismatch_reason="session_owner: owner unavailable (cooldown)",
                        provenance=sa.build_session_owner_provenance(
                            session_identity=canonical_session_identity,
                            decision="redispatch_required",
                            owner_record=session_owner_record,
                            owner_id=session_owner_record.get("owner"),
                            mismatch_reason="session_owner: owner unavailable (cooldown)",
                            cache_key=_cache_key,
                        ),
                    ),
                    request=request,
                )
            _raise_anthropic_auto_agent_in_flight_cooldown(
                candidate=affinity_state["candidate"],
                lane_key=affinity_state.get("lane_key"),
                cooldown_seconds=affinity_state["cooldown_seconds"],
            )
        affinity_skipped = _build_auto_agent_skipped_candidates_from_states([affinity_state])
        terminal_reset = _build_codex_oauth_terminal_reset_information([affinity_state])
        redispatch_candidate = dict(affinity_state["candidate"])
        if terminal_reset is not None:
            redispatch_candidate["_codex_oauth_terminal_reset"] = terminal_reset
        _raise_anthropic_auto_agent_redispatch_required(
            candidate=redispatch_candidate,
            lane_key=affinity_state.get("lane_key"),
            cooldown_seconds=0.0,
            error_tokens=set(),
            alias_model=alias_model,
            error_class=(
                "usage_limit_reached"
                if affinity_state.get("skip_reason") == "quota_exhausted"
                else "candidate_unavailable"
            ),
            cooldown_scope="account",
            failure_phase=affinity_state.get("failure_phase") or "affinity_account_unavailable",
            attempted_provider_call=False,
            skipped_candidates=affinity_skipped,
        )

    in_flight_session = bool(
        has_continuation_state
        or affinity_bypassed
        or affinity is not None
        or (isinstance(session_owner_record, dict) and sa._record_state(session_owner_record) == "owned")
        or sa.request_has_effective_session_identity(request)
    )
    states = await _build_anthropic_auto_agent_candidate_states(
        request,
        alias_model=alias_model,
        client_product_label=client_product_label,
        excluded_candidate_keys=excluded_candidate_keys,
        include_candidate_semantic_ineligibility=(
            _candidate_semantic_marker_consult_eligible(
                request_mode=request_mode,
                has_continuation_state=has_continuation_state,
                has_previous_response_id=has_previous_response_id,
                has_account_bound_state=effective_account_bound_state,
                in_flight_session=in_flight_session,
            )
        ),
    )
    skipped = _build_auto_agent_skipped_candidates_from_states(states)
    request.state.aawm_alias_terminal_skipped_candidates = skipped

    state = _select_available_state(
        request,
        states,
        ingress="anthropic",
        last_resort=False,
        request_mode=request_mode,
    )
    if state is not None:
        if int(state.get("failover_ordinal") or 0) > 0:
            selection_reason = "codex_oauth_account_failover"
        else:
            quota_selection = state.get("quota_selection")
            selection_reason = (
                quota_selection.get("selection_reason")
                if isinstance(quota_selection, dict) and quota_selection.get("selection_reason")
                else "first_available"
            )
        return _attach_aawm_alias_routing_state_sources(
            {
                **state,
                "alias_model": alias_model,
                "session_key": session_key,
                "selection_reason": selection_reason,
                "skipped": skipped,
                "in_flight_session": in_flight_session,
                "has_account_bound_state": effective_account_bound_state,
                "request_mode": request_mode,
                "redispatch_ordinal": redispatch_ordinal,
                "affinity_bypassed": affinity_bypassed,
            },
            selected_state=state,
        )

    state = _select_available_state(
        request,
        states,
        ingress="anthropic",
        last_resort=True,
        request_mode=request_mode,
    )
    if state is not None:
        if _candidate_uses_codex_oauth(state["candidate"]):
            skipped[:] = [
                entry
                for entry in skipped
                if (entry.get("provider"), entry.get("model"), entry.get("lane_key"))
                != (
                    state["candidate"].get("provider"),
                    state["candidate"].get("model"),
                    state.get("lane_key"),
                )
            ]
        if int(state.get("failover_ordinal") or 0) > 0:
            selection_reason = "codex_oauth_account_failover"
        else:
            quota_selection = state.get("quota_selection")
            selection_reason = (
                quota_selection.get("selection_reason")
                if isinstance(quota_selection, dict) and quota_selection.get("selection_reason")
                else "last_resort"
            )
        return _attach_aawm_alias_routing_state_sources(
            {
                **state,
                "alias_model": alias_model,
                "session_key": session_key,
                "selection_reason": selection_reason,
                "skipped": skipped,
                "in_flight_session": in_flight_session,
                "has_account_bound_state": effective_account_bound_state,
                "request_mode": request_mode,
                "redispatch_ordinal": redispatch_ordinal,
                "affinity_bypassed": affinity_bypassed,
            },
            selected_state=state,
        )

    detail: dict[str, Any] = {
        "error": {
            "message": ("All Anthropic auto-agent alias candidates are currently " "cooled down or unavailable."),
            "type": "rate_limit_error",
            "code": "aawm_anthropic_auto_agent_all_candidates_cooling_down",
        },
        "candidates": skipped,
    }
    terminal_reset = _build_codex_oauth_terminal_reset_information(states)
    if terminal_reset is not None:
        detail["terminal_reset"] = terminal_reset
    raise HTTPException(
        status_code=429,
        detail=detail,
    )


# ---------------------------------------------------------------------------
# Host-globals rebinding (Wave 5B)
# ---------------------------------------------------------------------------

from types import FunctionType as _FunctionType

_HOST_FUNCTION_NAMES = (
    "_auto_agent_alias_float",
    "_extract_codex_request_redispatch_ordinal",
    "_resolve_codex_request_mode_and_ordinal",
    "_codex_auto_agent_candidate_public_shape",
    "_redact_auto_agent_account_identity",
    "_codex_oauth_routing_candidate_fields",
    "_is_auto_agent_candidate_state_available",
    "_build_auto_agent_skipped_candidates_from_states",
    "_get_codex_auto_agent_request_local_cooldown_key",
    "_get_codex_auto_agent_request_local_cooldown_state",
    "_get_codex_auto_agent_request_local_cooldown_seconds",
    "_peek_codex_auto_agent_request_local_cooldown_seconds",
    "_set_codex_auto_agent_request_local_cooldown",
    "_get_codex_auto_agent_request_local_excluded_keys",
    "_peek_codex_auto_agent_request_local_excluded_keys",
    "_codex_oauth_candidate_slot",
    "_codex_oauth_candidate_base_slot",
    "_get_codex_oauth_request_local_blocked_slots",
    "_peek_codex_oauth_request_local_blocked_slots",
    "_block_codex_oauth_request_local_candidate_slot",
    "_get_codex_oauth_request_local_failover_context",
    "_apply_codex_oauth_failover_context_to_state",
    "_get_xai_oauth_request_local_failover_context",
    "_apply_xai_oauth_failover_context_to_state",
    "_plan_xai_oauth_account_failover",
    "_codex_oauth_account_exhaustion_is_confirmed",
    "_plan_codex_oauth_account_failover",
    "_exclude_codex_auto_agent_request_local_candidate",
    "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
    "_apply_request_local_cooldown_from_plan",
    "_apply_codex_auto_agent_request_local_candidate_state",
    "_apply_codex_auto_agent_forced_candidate_cooldown",
    "_apply_anthropic_auto_agent_forced_candidate_cooldown",
    "_apply_codex_auto_agent_adapter_local_candidate_cooldown",
    "_apply_kimi_code_managed_account_lane_cooldown",
    "_apply_kimi_code_request_gates",
    "_apply_codex_auto_agent_grok_account_lane_cooldown",
    "_hydrate_shared_account_quota_observations",
    "_apply_codex_auto_agent_alibaba_token_plan_account_cooldown",
    "_apply_codex_auto_agent_zai_coding_plan_account_cooldown",
    "_alibaba_token_plan_quota_observation_from_row",
    "_hydrate_alibaba_token_plan_quota_observations",
    "_alibaba_token_plan_quota_evidence",
    "alibaba_token_plan_direct_route_admission",
    "_attach_alibaba_token_plan_quota_state",
    "_clear_alibaba_token_plan_account_quota_cooldown",
    "_zai_coding_plan_quota_observation_from_row",
    "_hydrate_zai_coding_plan_quota_observations",
    "_zai_coding_plan_quota_evidence",
    "_attach_zai_coding_plan_quota_state",
    "_clear_zai_coding_plan_account_quota_cooldown",
    "zai_generation_can_clear_cooldown",
    "active_zai_account_quota_publication",
    "causing_zai_account_quota_generation",
    "stamp_zai_account_quota_publication_for_plan",
    "record_zai_account_quota_publication",
    "publish_zai_account_cooldown_telemetry",
    "_find_codex_auto_agent_candidate",
    "_find_codex_auto_agent_affinity_candidate",
    "_find_anthropic_auto_agent_candidate",
    "_find_anthropic_auto_agent_affinity_candidate",
    "_candidate_uses_codex_oauth",
    "_candidate_uses_xai_oauth",
    "_is_codex_oauth_account_candidate",
    "_is_xai_oauth_account_candidate",
    "_affinity_pins_account_identity",
    "_owned_session_owner_record_pins_account_identity",
    "_affinity_pins_xai_oauth_account_identity",
    "_affinity_account_lane",
    "_attach_account_bound_selection_metadata",
    "_candidate_matches_affinity",
    "_codex_oauth_affinity_is_authenticated_token",
    "_apply_codex_oauth_inventory_affinity_policy",
    "_resolve_codex_oauth_account_candidate_contexts",
    "_resolve_xai_oauth_account_candidate_contexts",
    "_get_anthropic_auto_agent_candidate_cooldown_state",
    "_build_codex_auto_agent_candidate_state",
    "_build_anthropic_auto_agent_candidate_state",
    "_candidate_state_semantic_marker_kwargs",
    "_candidate_semantic_marker_consult_eligible",
    "_format_codex_oauth_quota_reset_at",
    "_codex_oauth_quota_window_public_shape",
    "_codex_oauth_quota_window_is_confirmed_exhausted",
    "_build_codex_oauth_terminal_reset_information",
    "_attach_normalized_quota_state",
    "_attach_codex_oauth_quota_windows",
    "_codex_oauth_public_quota_windows",
    "_build_family_quota_observation",
    "_is_codex_oauth_spark_model",
    "_codex_oauth_quota_family_for_model",
    "_codex_oauth_quota_observation_family",
    "_filter_codex_oauth_quota_windows_for_family",
    "_codex_oauth_window_remaining_pct",
    "_codex_oauth_window_is_weekly",
    "_codex_oauth_dual_family_remaining",
    "_select_first_available_codex_oauth_account_state",
    "_codex_oauth_weekly_balance_threshold_pct",
    "_select_codex_oauth_account_within_identity",
    "_apply_codex_oauth_account_context_to_state",
    "_apply_xai_oauth_account_context_to_state",
    "_build_codex_auto_agent_affinity_candidate_state",
    "_build_anthropic_auto_agent_affinity_candidate_state",
    "_build_codex_auto_agent_candidate_states",
    "_build_anthropic_auto_agent_candidate_states",
    "_get_request_selection_choices",
    "_get_request_reselection_counts",
    "_weighted_choice",
    "_select_round_robin_available_state",
    "_select_available_state",
    "_raise_codex_auto_agent_in_flight_cooldown",
    "_raise_anthropic_auto_agent_in_flight_cooldown",
    "_build_auto_agent_redispatch_http_exception_detail",
    "_raise_codex_auto_agent_authenticated_continuation_unavailable",
    "_raise_codex_auto_agent_redispatch_required",
    "_raise_anthropic_auto_agent_redispatch_required",
    "_select_codex_auto_agent_candidate",
    "_select_anthropic_auto_agent_candidate",
    "_session_affinity_mod",
    "_attach_session_owner_selection_fields",
)


def install(host_globals: dict) -> None:
    """Rebind moved functions to host_globals for live lookup.

    Each named function's __globals__ is replaced with the host module's
    live namespace dict, preserving monkeypatch compatibility.  The same
    rebound object is published to both this module and the host module.
    """
    _mod = globals()
    global _has_account_bound_state
    if _has_account_bound_state is None:
        # audit_build.install() publishes the distinct account-bound classifier
        # into the host module before selection install runs. Adopt it when the
        # host did not pass an explicit has_account_bound_state callback.
        _host_classifier = host_globals.get("_aawm_auto_agent_audit_request_has_account_bound_state")
        if callable(_host_classifier):
            _has_account_bound_state = _host_classifier
    for _name in _HOST_FUNCTION_NAMES:
        _obj = _mod[_name]
        _rebound = _FunctionType(
            _obj.__code__,
            host_globals,
            _obj.__name__,
            _obj.__defaults__,
            _obj.__closure__,
        )
        _rebound.__kwdefaults__ = _obj.__kwdefaults__
        _rebound.__annotations__ = _obj.__annotations__
        _rebound.__doc__ = _obj.__doc__
        _rebound.__module__ = _obj.__module__
        _rebound.__qualname__ = _obj.__qualname__
        if _obj.__dict__:
            _rebound.__dict__.update(_obj.__dict__)
        _mod[_name] = _rebound
        host_globals[_name] = _rebound
    _mod["_attach_aawm_alias_routing_state_sources"] = _cooldown_state._attach_aawm_alias_routing_state_sources
    host_globals["_attach_aawm_alias_routing_state_sources"] = _cooldown_state._attach_aawm_alias_routing_state_sources
    for _name in (
        "resolve_openrouter_credential_lane_key",
        "_get_openrouter_account_lane_cooldown_state",
        "_apply_openrouter_account_lane_cooldown",
        "_apply_cohere_credential_lane_cooldown",
        "_apply_zen_account_lane_cooldown",
        "_apply_openrouter_credit_lane_cooldown",
        "_is_finite_number",
        "_cohere_observation_exhausted",
        "_cohere_local_quota_exhausted",
        "_apply_cohere_local_quota_state",
    ):
        host_globals[_name] = _mod[_name]
    # Copy seam variables into host_globals so rebound functions resolve them.
    host_globals.update({
        "alias_routing_state": alias_routing_state,
        "_codex_quota_balance": _codex_quota_balance,
        "_admission": _admission,
        "_owned_session_owner_record_pins_account_identity": (
            _owned_session_owner_record_pins_account_identity
        ),
        "Mapping": Mapping,
        "Sequence": Sequence,
        "inspect": inspect,
        "math": math,
        "_AUTO_AGENT_ACCOUNT_IDENTITY_FIELDS": (
            _AUTO_AGENT_ACCOUNT_IDENTITY_FIELDS
        ),
        "_CODEX_OAUTH_QUOTA_FAMILY_OVERALL": _CODEX_OAUTH_QUOTA_FAMILY_OVERALL,
        "_CODEX_OAUTH_QUOTA_FAMILY_SPARK": _CODEX_OAUTH_QUOTA_FAMILY_SPARK,
        "_get_codex_active_cooldown_state": _get_codex_active_cooldown_state,
        "_get_anthropic_active_cooldown_state": _get_anthropic_active_cooldown_state,
        "_get_anthropic_merged_codex_openai_cooldown_state": _get_anthropic_merged_codex_openai_cooldown_state,
        "_set_codex_cooldown": _set_codex_cooldown,
        "_set_anthropic_cooldown": _set_anthropic_cooldown,
        "_get_codex_session_affinity": _get_codex_session_affinity,
        "_get_anthropic_session_affinity": _get_anthropic_session_affinity,
        "_extract_client_product_label": _extract_client_product_label,
        "_resolve_codex_session_key": _resolve_codex_session_key,
        "_resolve_anthropic_session_key": _resolve_anthropic_session_key,
        "_has_continuation_state": _has_continuation_state,
        "_has_account_bound_state": _has_account_bound_state,
        "_find_anthropic_auto_agent_affinity_candidate": _find_anthropic_auto_agent_affinity_candidate,
        "_lookup_active_snapshot_canonical_alias": _lookup_active_snapshot_canonical_alias,
        "_build_snapshot_selection_receipt": _build_snapshot_selection_receipt,
        "_resolve_aawm_alias_selection_enumeration": _resolve_aawm_alias_selection_enumeration,
        "_select_snapshot_candidates": _select_snapshot_candidates,
        # OPENAI-020: rebound affinity matchers LOAD_GLOBAL these helpers.
        "_hosted_provider_from_candidate_or_affinity": (
            _hosted_provider_from_candidate_or_affinity
        ),
        "_route_families_compatible_for_affinity": (
            _route_families_compatible_for_affinity
        ),
        "_MANAGED_DIRECT_OPENAI_AFFINITY_ROUTE_FAMILIES": (
            _MANAGED_DIRECT_OPENAI_AFFINITY_ROUTE_FAMILIES
        ),
        "_is_grok_account_quota_candidate": _is_grok_account_quota_candidate,
        "_get_grok_account_quota_lane_cooldown_key": _get_grok_account_quota_lane_cooldown_key,
        "_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER": (
            _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER
        ),
        "_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY": (
            _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        ),
        "_ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE": (
            _ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE
        ),
        "alibaba_token_plan_account_quota_cooldown_key": (
            alibaba_token_plan_account_quota_cooldown_key
        ),
        "subscription_identity_for_candidate": (
            subscription_identity_for_candidate
        ),
        "resolve_alibaba_token_plan_subscription_identity": (
            resolve_alibaba_token_plan_subscription_identity
        ),
        "_alibaba_direct_route_subscription_identity": (
            _alibaba_direct_route_subscription_identity
        ),
        "_alibaba_direct_route_decision": _alibaba_direct_route_decision,
        "_alibaba_direct_route_account_cooldown_seconds": (
            _alibaba_direct_route_account_cooldown_seconds
        ),
        "alibaba_token_plan_direct_route_admission": (
            alibaba_token_plan_direct_route_admission
        ),
        "_alibaba_observation_matches_subscription": (
            _alibaba_observation_matches_subscription
        ),
        "_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY": (
            _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY
        ),
        "_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER": (
            _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER
        ),
        "_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY": (
            _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        ),
        "_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_LANE_KEY": (
            _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_LANE_KEY
        ),
        "_SHARED_ACCOUNT_QUOTA_CACHE_TTL_SECONDS": (
            _SHARED_ACCOUNT_QUOTA_CACHE_TTL_SECONDS
        ),
        "_SHARED_ACCOUNT_QUOTA_FAILURE_RETRY_SECONDS": (
            _SHARED_ACCOUNT_QUOTA_FAILURE_RETRY_SECONDS
        ),
        "_SHARED_ACCOUNT_QUOTA_LOOKUP_TIMEOUT_SECONDS": (
            _SHARED_ACCOUNT_QUOTA_LOOKUP_TIMEOUT_SECONDS
        ),
        "_SHARED_ACCOUNT_QUOTA_CURRENT_ROWS_SQL": (
            _SHARED_ACCOUNT_QUOTA_CURRENT_ROWS_SQL
        ),
        "_ZAI_CODING_PLAN_NEWEST_COMPLETE_GENERATION_SQL": (
            _ZAI_CODING_PLAN_NEWEST_COMPLETE_GENERATION_SQL
        ),
        "_ALIBABA_TOKEN_PLAN_QUOTA_CACHE_TTL_SECONDS": (
            _ALIBABA_TOKEN_PLAN_QUOTA_CACHE_TTL_SECONDS
        ),
        "_ALIBABA_TOKEN_PLAN_QUOTA_FAILURE_RETRY_SECONDS": (
            _ALIBABA_TOKEN_PLAN_QUOTA_FAILURE_RETRY_SECONDS
        ),
        "_ALIBABA_TOKEN_PLAN_QUOTA_LOOKUP_TIMEOUT_SECONDS": (
            _ALIBABA_TOKEN_PLAN_QUOTA_LOOKUP_TIMEOUT_SECONDS
        ),
        "_ALIBABA_TOKEN_PLAN_QUOTA_CLIENT": _ALIBABA_TOKEN_PLAN_QUOTA_CLIENT,
        "_ALIBABA_TOKEN_PLAN_QUOTA_SOURCE": _ALIBABA_TOKEN_PLAN_QUOTA_SOURCE,
        "_ALIBABA_TOKEN_PLAN_QUOTA_PARSER_VERSION": (
            _ALIBABA_TOKEN_PLAN_QUOTA_PARSER_VERSION
        ),
        "_ALIBABA_TOKEN_PLAN_QUOTA_TYPE": _ALIBABA_TOKEN_PLAN_QUOTA_TYPE,
        "_ALIBABA_TOKEN_PLAN_QUOTA_UNIT": _ALIBABA_TOKEN_PLAN_QUOTA_UNIT,
        "alibaba_token_plan_quota_legacy_omission_allowed": (
            alibaba_token_plan_quota_legacy_omission_allowed
        ),
        "_alibaba_token_plan_quota_unit_matches_contract": (
            _alibaba_token_plan_quota_unit_matches_contract
        ),
        "_ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS": _ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS,
        "_ALIBABA_TOKEN_PLAN_QUOTA_CURRENT_ROWS_SQL": (
            _ALIBABA_TOKEN_PLAN_QUOTA_CURRENT_ROWS_SQL
        ),
        "_alibaba_token_plan_quota_row_account_hash": (
            _alibaba_token_plan_quota_row_account_hash
        ),
        "_shared_account_quota_row_account_hash": (
            _shared_account_quota_row_account_hash
        ),
        "_codex_oauth_quota_json_mapping": _codex_oauth_quota_json_mapping,
        "_get_codex_quota_observation_pool": _get_codex_quota_observation_pool,
        "_get_codex_quota_observation_environment": (
            _get_codex_quota_observation_environment
        ),
        "_codex_oauth_quota_validity_horizon_seconds": (
            _codex_oauth_quota_validity_horizon_seconds
        ),
        "_codex_oauth_expected_quota_environment": (
            _codex_oauth_expected_quota_environment
        ),
        "_codex_oauth_window_matches_environment": (
            _codex_oauth_window_matches_environment
        ),
        "_CODEX_OAUTH_QUOTA_VALIDITY_DEFAULT_SECONDS": (
            _CODEX_OAUTH_QUOTA_VALIDITY_DEFAULT_SECONDS
        ),
        "_CODEX_OAUTH_QUOTA_VALIDITY_ENV": _CODEX_OAUTH_QUOTA_VALIDITY_ENV,
        "_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_DEFAULT_PCT": (
            _CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_DEFAULT_PCT
        ),
        "_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_ENV": (
            _CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_ENV
        ),
        "os": os,
        "_hydrate_shared_account_quota_observations": (
            _hydrate_shared_account_quota_observations
        ),
        "_hydrate_alibaba_token_plan_quota_observations": (
            _hydrate_alibaba_token_plan_quota_observations
        ),
        "_alibaba_token_plan_quota_observation_from_row": (
            _alibaba_token_plan_quota_observation_from_row
        ),
        "_alibaba_token_plan_quota_evidence": _alibaba_token_plan_quota_evidence,
        "_attach_alibaba_token_plan_quota_state": (
            _attach_alibaba_token_plan_quota_state
        ),
        "_clear_alibaba_token_plan_account_quota_cooldown": (
            _clear_alibaba_token_plan_account_quota_cooldown
        ),
        "_alibaba_token_plan_positive_windows_can_clear_account_cooldown": (
            _alibaba_token_plan_positive_windows_can_clear_account_cooldown
        ),
        "_ZAI_CODING_PLAN_QUOTA_CLIENT": _ZAI_CODING_PLAN_QUOTA_CLIENT,
        "_ZAI_CODING_PLAN_QUOTA_SOURCE": _ZAI_CODING_PLAN_QUOTA_SOURCE,
        "_ZAI_CODING_PLAN_QUOTA_TYPES": _ZAI_CODING_PLAN_QUOTA_TYPES,
        "_ZAI_CODING_PLAN_QUOTA_WINDOWS": _ZAI_CODING_PLAN_QUOTA_WINDOWS,
        "_ZAI_CODING_PLAN_QUOTA_MAX_AGE_SECONDS": (
            _ZAI_CODING_PLAN_QUOTA_MAX_AGE_SECONDS
        ),
        "_ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE": (
            _ZAI_CODING_PLAN_QUOTA_ACCOUNT_IDENTITY_SOURCE
        ),
        "_zai_coding_plan_quota_number": _zai_coding_plan_quota_number,
        "_zai_coding_plan_control_remaining_pct": (
            _zai_coding_plan_control_remaining_pct
        ),
        "_zai_coding_plan_quota_exhausted": _zai_coding_plan_quota_exhausted,
        "_zai_generation_window_healthy": _zai_generation_window_healthy,
        "zai_generation_can_clear_cooldown": zai_generation_can_clear_cooldown,
        "active_zai_account_quota_publication": active_zai_account_quota_publication,
        "causing_zai_account_quota_generation": causing_zai_account_quota_generation,
        "stamp_zai_account_quota_publication_for_plan": (
            stamp_zai_account_quota_publication_for_plan
        ),
        "record_zai_account_quota_publication": record_zai_account_quota_publication,
        "publish_zai_account_cooldown_telemetry": (
            publish_zai_account_cooldown_telemetry
        ),
        "_aggregate_zai_coding_plan_window_components": (
            _aggregate_zai_coding_plan_window_components
        ),
        "_zai_coding_plan_quota_observation_from_row": (
            _zai_coding_plan_quota_observation_from_row
        ),
        "_hydrate_zai_coding_plan_quota_observations": (
            _hydrate_zai_coding_plan_quota_observations
        ),
        "_zai_coding_plan_quota_evidence": _zai_coding_plan_quota_evidence,
        "_attach_zai_coding_plan_quota_state": (
            _attach_zai_coding_plan_quota_state
        ),
        "_clear_zai_coding_plan_account_quota_cooldown": (
            _clear_zai_coding_plan_account_quota_cooldown
        ),
        "_is_kimi_code_candidate": _is_kimi_code_candidate,
        "_get_kimi_managed_account_cooldown_key": _get_kimi_managed_account_cooldown_key,
        "_CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER": (
            _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER
        ),
        "_CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY": (
            _CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY
        ),
        "_kimi_metadata_gate": _kimi_metadata_gate,
        "_kimi_quota_table": _kimi_quota_table,
        "kimi_metadata_skip_reason": kimi_metadata_skip_reason,
        "kimi_quota_skip": kimi_quota_skip,
        "time": time,
        "datetime": datetime,
        "timezone": timezone,
    })
    if all(existing is not host_globals for existing in _kimi_request_gate_hosts):
        _kimi_request_gate_hosts.append(host_globals)
