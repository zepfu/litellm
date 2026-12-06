"""Bounded recent Codex prompt-cache drop query (D1-802).

One parameterized ``SELECT`` owned by the session-history subsystem plus a
strict read-side projection of ``metadata.codex_prompt_cache_v1``. The
contract is frozen in ``.analysis/d1-802-worklog.md``:

- Attempts are keyed by the exact ``{litellm_call_id, ordinal}`` locator.
- The predecessor is the *recorded* reference frozen at logical ingress; it is
  never inferred from ``LAG``, nearest rows, ordinal adjacency, or chronology.
- The gap is ``followup_started_at_utc - predecessor.native_terminal_observed_at_utc``.
- Usage must be presence-bearing: ``absent``/``invalid`` never qualify, while a
  ``reported`` zero stays distinct from absence.
- Output is an explicit allowlist; raw content, fingerprints, credentials,
  turn-state values, promotion tickets, and arbitrary metadata never project.

The module performs no writes and issues no DDL.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from litellm.integrations.aawm_session_history.writer import (
    _get_aawm_session_history_pool,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    PROVIDER_DIAGNOSTIC_VALUES,
    ComparisonRelation,
    ComparisonValidationError,
    comparison_from_safe_dict,
)

CODEX_PROMPT_CACHE_METADATA_KEY = "codex_prompt_cache_v1"
CODEX_PROMPT_CACHE_SUPPORTED_VERSION = 1

# Exact conjunctive drop predicate (D1-802 revision 1). Integer arithmetic is
# used for the share comparisons so no float rounding can move a boundary.
DROP_MIN_CURRENT_INPUT_TOKENS_EXCLUSIVE = 100_000
DROP_MAX_GAP_SECONDS_INCLUSIVE = 10

USAGE_STATE_VALUES = frozenset({"absent", "reported", "invalid"})
TERMINAL_OUTCOME_VALUES = frozenset(
    {
        "completed",
        "failed",
        "incomplete",
        "cancelled",
        "disconnected",
        "pre_send_aborted",
        "synthetic",
        "dispatch_exception",
    }
)
ATTEMPT_STATE_VALUES = frozenset({"reserved_not_dispatched", "synthetic", "pre_send_aborted", "dispatched", "sealed"})

CLASSIFICATION_CHANGED = "changed"
CLASSIFICATION_UNCHANGED_UNEXPLAINED = "unchanged_unexplained"
CLASSIFICATION_UNAVAILABLE = "unavailable"
CLASSIFICATION_UNSUPPORTED_PRE_VERSION = "unsupported_pre_version"

_CACHE_AFFECTING_SETTING_DOMAINS = frozenset(
    {
        "model",
        "reasoning_effort",
        "service_tier",
        "tools",
        "tool_choice",
        "parallel_tools",
        "cache_settings",
    }
)

_RFC3339_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")
_ORDINAL_KEY_RE = re.compile(r"^[1-9]\d{0,9}$")

_MAX_LIMIT = 500
_MAX_TIMEOUT_MS = 60_000
DEFAULT_LIMIT = 50
DEFAULT_TIMEOUT_MS = 5_000


class CodexPromptCacheContractError(ValueError):
    """Raised when persisted diagnostics violate the frozen v1 contract."""


def _utc_timestamp(value: Any, *, field: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _RFC3339_UTC_RE.match(value):
        raise CodexPromptCacheContractError(f"{field}: expected RFC3339 UTC 'Z' timestamp")
    return datetime.fromisoformat(value).astimezone(UTC)


def _bounded_text(value: Any, *, field: str, max_length: int = 256) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise CodexPromptCacheContractError(f"{field}: expected non-empty text <= {max_length}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise CodexPromptCacheContractError(f"{field}: control characters are not allowed")
    return value


def _bounded_id(value: Any, *, field: str) -> str | None:
    text = _bounded_text(value, field=field, max_length=128)
    if text is not None and not _SAFE_ID_RE.match(text):
        raise CodexPromptCacheContractError(f"{field}: unexpected identifier shape")
    return text


def _ordinal_key(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise CodexPromptCacheContractError(f"{field}: boolean is not an ordinal")
    if isinstance(value, int):
        ordinal = value
    elif isinstance(value, str) and _ORDINAL_KEY_RE.match(value):
        ordinal = int(value)
    else:
        raise CodexPromptCacheContractError(f"{field}: expected positive integer ordinal")
    if not 1 <= ordinal <= 2_147_483_647:
        raise CodexPromptCacheContractError(f"{field}: ordinal out of range")
    return ordinal


def _exact_int(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise CodexPromptCacheContractError(f"{field}: boolean is not an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.match(r"^-?\d{1,30}$", value):
        return int(value)
    raise CodexPromptCacheContractError(f"{field}: expected exact integer")


def _non_negative_int(value: Any, *, field: str) -> int | None:
    parsed = _exact_int(value, field=field)
    if parsed is not None and parsed < 0:
        raise CodexPromptCacheContractError(f"{field}: expected non-negative integer")
    return parsed


def _closed_enum(value: Any, *, field: str, allowed: frozenset) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in allowed:
        raise CodexPromptCacheContractError(f"{field}: value outside closed enum")
    return value


def _bool(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise CodexPromptCacheContractError(f"{field}: expected boolean")
    return value


def _usage(value: Any, *, field: str) -> dict[str, Any] | None:
    """Project presence-bearing usage; ``None`` means it cannot be trusted."""
    if not isinstance(value, Mapping):
        raise CodexPromptCacheContractError(f"{field}: expected object")
    state = _closed_enum(value.get("state"), field=f"{field}.state", allowed=USAGE_STATE_VALUES)
    if state is None:
        raise CodexPromptCacheContractError(f"{field}.state: required")
    raw_value = value.get("value")
    if state == "reported":
        tokens = _non_negative_int(raw_value, field=f"{field}.value")
        if tokens is None:
            raise CodexPromptCacheContractError(f"{field}.value: reported usage requires a value")
        return {
            "state": "reported",
            "value": tokens,
            "source": _bounded_text(value.get("source"), field=f"{field}.source", max_length=128),
        }
    if raw_value is not None:
        raise CodexPromptCacheContractError(f"{field}.value: must be null when {state}")
    return {"state": state, "value": None, "source": None}


def _turn_state_stages(value: Any, *, field: str) -> dict[str, bool] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "received",
        "verified",
        "final_header_present",
        "forwarded",
    }:
        raise CodexPromptCacheContractError(f"{field}: unexpected stage shape")
    stages = {name: _bool(value[name], field=f"{field}.{name}") for name in value}
    if stages["verified"] and not stages["received"]:
        raise CodexPromptCacheContractError(f"{field}: verified requires receipt")
    if stages["final_header_present"] and not stages["verified"]:
        raise CodexPromptCacheContractError(f"{field}: final header requires verification")
    if stages["forwarded"] and not stages["final_header_present"]:
        raise CodexPromptCacheContractError(f"{field}: forwarding requires the final header")
    return stages


def _attempt_reference(value: Any, *, field: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CodexPromptCacheContractError(f"{field}: expected object or null")
    call_id = _bounded_id(value.get("litellm_call_id"), field=f"{field}.litellm_call_id")
    ordinal = _ordinal_key(value.get("ordinal"), field=f"{field}.ordinal")
    if call_id is None:
        raise CodexPromptCacheContractError(f"{field}.litellm_call_id: required")
    return {"litellm_call_id": call_id, "ordinal": ordinal}


def _comparison(value: Any) -> dict[str, Any] | None:
    """Validate persisted comparison via the frozen shared contract.

    The fingerprint package owns the closed vocabularies and the
    availability/relation/first-change coupling; re-declaring them here would
    let the two readers drift.
    """
    if value is None:
        return None
    try:
        return comparison_from_safe_dict(value).to_safe_dict()
    except ComparisonValidationError as exc:
        raise CodexPromptCacheContractError(f"comparison: {exc}") from exc


def _attempt(value: Any, *, ordinal: int, call_id: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise CodexPromptCacheContractError(f"attempts[{ordinal}]: expected object")
    attempt_call_id = _bounded_id(value.get("litellm_call_id"), field=f"attempts[{ordinal}].litellm_call_id")
    if attempt_call_id != call_id:
        raise CodexPromptCacheContractError(f"attempts[{ordinal}].litellm_call_id: does not match owning row")
    attempt_ordinal = _ordinal_key(value.get("ordinal"), field=f"attempts[{ordinal}].ordinal")
    if attempt_ordinal != ordinal:
        raise CodexPromptCacheContractError(f"attempts[{ordinal}].ordinal: does not match its map key")
    provider_diagnostic = value.get("provider_diagnostic")
    if provider_diagnostic is not None and provider_diagnostic not in PROVIDER_DIAGNOSTIC_VALUES:
        raise CodexPromptCacheContractError(f"attempts[{ordinal}].provider_diagnostic: outside closed enum")
    return {
        "ordinal": ordinal,
        "litellm_call_id": call_id,
        "retry_parent": _attempt_reference(value.get("retry_parent"), field=f"attempts[{ordinal}].retry_parent"),
        "state": _closed_enum(value.get("state"), field=f"attempts[{ordinal}].state", allowed=ATTEMPT_STATE_VALUES),
        "terminal_outcome": _closed_enum(
            value.get("terminal_outcome"),
            field=f"attempts[{ordinal}].terminal_outcome",
            allowed=TERMINAL_OUTCOME_VALUES,
        ),
        "followup_started_at_utc": _utc_timestamp(
            value.get("followup_started_at_utc"), field=f"attempts[{ordinal}].followup_started_at_utc"
        ),
        "dispatched_at_utc": _utc_timestamp(
            value.get("dispatched_at_utc"), field=f"attempts[{ordinal}].dispatched_at_utc"
        ),
        "account_label": _bounded_text(
            value.get("account_label"), field=f"attempts[{ordinal}].account_label", max_length=128
        ),
        "account_hash": _bounded_id(value.get("account_hash"), field=f"attempts[{ordinal}].account_hash"),
        "model": _bounded_text(value.get("model"), field=f"attempts[{ordinal}].model", max_length=128),
        "is_follow_up": _bool(value.get("is_follow_up"), field=f"attempts[{ordinal}].is_follow_up"),
        "turn_state_stages": _turn_state_stages(
            value.get("turn_state_stages"),
            field=f"attempts[{ordinal}].turn_state_stages",
        ),
        "upstream_request_id": _bounded_id(
            value.get("upstream_request_id"), field=f"attempts[{ordinal}].upstream_request_id"
        ),
        "upstream_request_id_source": _bounded_text(
            value.get("upstream_request_id_source"),
            field=f"attempts[{ordinal}].upstream_request_id_source",
            max_length=64,
        ),
        "provider_response_id": _bounded_id(
            value.get("provider_response_id"), field=f"attempts[{ordinal}].provider_response_id"
        ),
        "native_terminal_observed_at_utc": _utc_timestamp(
            value.get("native_terminal_observed_at_utc"),
            field=f"attempts[{ordinal}].native_terminal_observed_at_utc",
        ),
        "input_tokens": _usage(value.get("input_tokens"), field=f"attempts[{ordinal}].input_tokens"),
        "cached_tokens": _usage(value.get("cached_tokens"), field=f"attempts[{ordinal}].cached_tokens"),
        "provider_diagnostic": provider_diagnostic,
        "comparison": _comparison(value.get("comparison")),
    }


_FORBIDDEN_ATTEMPT_KEYS = frozenset(
    {
        "turn_state",
        "turn_state_value",
        "prompt_cache_key",
        "request_body",
        "response_body",
        "fingerprint",
        "fingerprints",
        "input_fingerprints",
        "promotion_ticket",
    }
)


def validate_codex_prompt_cache_v1(value: Any, *, call_id: str) -> dict[str, Any] | None:
    """Validate the persisted namespace and return the safe allowlisted projection.

    Returns ``None`` when the namespace is absent (legacy row). Raises
    :class:`CodexPromptCacheContractError` for malformed, unsupported, or
    privacy-violating payloads so the caller can classify them explicitly
    instead of silently projecting partial or sensitive data.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CodexPromptCacheContractError("codex_prompt_cache_v1: expected object")
    version = _exact_int(value.get("version"), field="codex_prompt_cache_v1.version")
    if version != CODEX_PROMPT_CACHE_SUPPORTED_VERSION:
        raise CodexPromptCacheContractError("codex_prompt_cache_v1.version: unsupported (expected 1)")
    logical_request_id = _bounded_id(value.get("logical_request_id"), field="codex_prompt_cache_v1.logical_request_id")
    if logical_request_id is None:
        raise CodexPromptCacheContractError("codex_prompt_cache_v1.logical_request_id: required")
    raw_attempts = value.get("attempts")
    if not isinstance(raw_attempts, Mapping) or not raw_attempts:
        raise CodexPromptCacheContractError("codex_prompt_cache_v1.attempts: expected non-empty object")
    attempts: dict[int, dict[str, Any]] = {}
    for raw_key, raw_attempt in raw_attempts.items():
        if not isinstance(raw_key, str) or not _ORDINAL_KEY_RE.match(raw_key):
            raise CodexPromptCacheContractError("attempts key: expected positive integer string")
        if isinstance(raw_attempt, Mapping):
            forbidden = _FORBIDDEN_ATTEMPT_KEYS.intersection(raw_attempt.keys())
            if forbidden:
                raise CodexPromptCacheContractError(f"attempts[{raw_key}]: forbidden keys present: {sorted(forbidden)}")
        ordinal = int(raw_key)
        attempts[ordinal] = _attempt(raw_attempt, ordinal=ordinal, call_id=call_id)
    raw_conflicts = value.get("conflicts")
    conflicts: dict[int, bool] = {}
    if raw_conflicts is not None:
        if not isinstance(raw_conflicts, Mapping):
            raise CodexPromptCacheContractError("codex_prompt_cache_v1.conflicts: expected object")
        for raw_key, raw_flag in raw_conflicts.items():
            if not isinstance(raw_key, str) or not _ORDINAL_KEY_RE.match(raw_key):
                raise CodexPromptCacheContractError("conflicts key: expected positive integer string")
            conflicts[int(raw_key)] = _bool(raw_flag, field=f"conflicts[{raw_key}]")
    environment = _bounded_text(value.get("environment"), field="codex_prompt_cache_v1.environment", max_length=64)
    canonical_session_id = _bounded_id(
        value.get("canonical_session_id"), field="codex_prompt_cache_v1.canonical_session_id"
    )
    return {
        "version": version,
        "logical_request_id": logical_request_id,
        "followup_started_at_utc": _utc_timestamp(
            value.get("followup_started_at_utc"),
            field="codex_prompt_cache_v1.followup_started_at_utc",
        ),
        "canonical_session_id": canonical_session_id,
        "environment": environment,
        "predecessor": _attempt_reference(value.get("predecessor"), field="codex_prompt_cache_v1.predecessor"),
        "attempts": attempts,
        "conflicts": conflicts,
    }


# ---------------------------------------------------------------------------
# The one bounded parameterized SELECT.
#
# Parameters (asyncpg positional):
#   $1 since (timestamptz, inclusive)      $2 until (timestamptz, exclusive)
#   $3 environment (text, required)       $4 account hash (text, optional)
#   $5 actual sent model (text, optional) $6 canonical session (text, optional)
#   $7 follow-up floor (int)              $8 max gap (interval)
#   $9 final limit (int)
#
# The statement is one SELECT. The statement timeout is applied by the caller
# through ``set_config(..., true)`` on the same read-only transaction, so it
# stays a single-statement bound without embedding a volatile call per row.
# Current attempts are filtered by their sealed native terminal observation
# time, never by ingestion ``created_at``; a delayed replay of an old event is
# therefore still visible in the window where the drop was actually observed.
#
# Predecessor resolution is an exact join on the recorded
# ``{litellm_call_id, ordinal}`` reference; the predecessor's native terminal
# observation is read from its own attempt entry. ``LAG``/nearest-row logic is
# intentionally absent.
CODEX_PROMPT_CACHE_RECENT_DROPS_SQL = """
WITH current_attempts AS (
    SELECT
        sh.id AS row_id,
        sh.litellm_call_id,
        sh.session_id,
        sh.model AS row_model,
        sh.provider_cache_status,
        sh.provider_cache_miss_reason,
        sh.litellm_environment,
        (sh.metadata -> 'codex_prompt_cache_v1' ->> 'version')::int AS namespace_version,
        sh.metadata -> 'codex_prompt_cache_v1' ->> 'logical_request_id' AS logical_request_id,
        sh.metadata -> 'codex_prompt_cache_v1' ->> 'canonical_session_id' AS canonical_session_id,
        sh.metadata -> 'codex_prompt_cache_v1' -> 'predecessor' AS predecessor_ref,
        (sh.metadata -> 'codex_prompt_cache_v1' -> 'predecessor' ->> 'litellm_call_id')::text
            AS predecessor_call_id,
        (sh.metadata -> 'codex_prompt_cache_v1' -> 'predecessor' ->> 'ordinal')::int
            AS predecessor_ordinal,
        (sh.metadata -> 'codex_prompt_cache_v1' -> 'conflicts' -> attempt_key)::boolean
            AS attempt_conflict,
        attempt_key,
        attempt_entry,
        (attempt_entry ->> 'ordinal')::int AS attempt_ordinal,
        attempt_entry ->> 'litellm_call_id' AS attempt_call_id,
        (attempt_entry ->> 'is_follow_up')::boolean AS is_follow_up,
        attempt_entry ->> 'state' AS attempt_state,
        attempt_entry ->> 'terminal_outcome' AS terminal_outcome,
        attempt_entry ->> 'followup_started_at_utc' AS followup_started_at_utc,
        attempt_entry ->> 'dispatched_at_utc' AS dispatched_at_utc,
        attempt_entry ->> 'account_label' AS account_label,
        attempt_entry ->> 'account_hash' AS account_hash,
        attempt_entry ->> 'model' AS sent_model,
        attempt_entry -> 'turn_state_stages' AS turn_state_stages,
        attempt_entry ->> 'upstream_request_id' AS upstream_request_id,
        attempt_entry ->> 'upstream_request_id_source' AS upstream_request_id_source,
        attempt_entry ->> 'provider_response_id' AS attempt_provider_response_id,
        attempt_entry ->> 'native_terminal_observed_at_utc' AS native_terminal_observed_at_utc,
        attempt_entry -> 'input_tokens' AS input_tokens,
        attempt_entry -> 'cached_tokens' AS cached_tokens,
        attempt_entry ->> 'provider_diagnostic' AS provider_diagnostic,
        attempt_entry -> 'comparison' AS comparison,
        attempt_entry -> 'retry_parent' AS retry_parent
    FROM public.session_history AS sh
    CROSS JOIN LATERAL jsonb_each(
        COALESCE(sh.metadata -> 'codex_prompt_cache_v1' -> 'attempts', '{}'::jsonb)
    ) AS attempts(attempt_key, attempt_entry)
    WHERE sh.metadata -> 'codex_prompt_cache_v1' IS NOT NULL
      AND (sh.metadata -> 'codex_prompt_cache_v1' ->> 'version') = '1'
      AND sh.litellm_environment = $3::text
      AND (attempt_entry ->> 'native_terminal_observed_at_utc') IS NOT NULL
      AND (attempt_entry ->> 'native_terminal_observed_at_utc')::timestamptz >= $1::timestamptz
      AND (attempt_entry ->> 'native_terminal_observed_at_utc')::timestamptz < $2::timestamptz
      AND ($4::text IS NULL OR attempt_entry ->> 'account_hash' = $4::text)
      AND ($5::text IS NULL OR attempt_entry ->> 'model' = $5::text)
      AND ($6::text IS NULL OR sh.metadata -> 'codex_prompt_cache_v1' ->> 'canonical_session_id' = $6::text)
),
predecessor_attempts AS (
    SELECT
        psh.litellm_call_id AS predecessor_call_id,
        (pentry ->> 'ordinal')::int AS predecessor_ordinal,
        pentry ->> 'native_terminal_observed_at_utc' AS native_terminal_observed_at_utc,
        pentry -> 'input_tokens' AS input_tokens,
        pentry -> 'cached_tokens' AS cached_tokens,
        pentry ->> 'upstream_request_id' AS upstream_request_id,
        pentry ->> 'provider_response_id' AS provider_response_id,
        pentry ->> 'terminal_outcome' AS terminal_outcome,
        pentry ->> 'provider_diagnostic' AS provider_diagnostic,
        (psh.metadata -> 'codex_prompt_cache_v1' -> 'conflicts' -> pkey)::boolean AS attempt_conflict
    FROM public.session_history AS psh
    CROSS JOIN LATERAL jsonb_each(
        COALESCE(psh.metadata -> 'codex_prompt_cache_v1' -> 'attempts', '{}'::jsonb)
    ) AS pattempts(pkey, pentry)
    WHERE psh.metadata -> 'codex_prompt_cache_v1' IS NOT NULL
      AND (psh.metadata -> 'codex_prompt_cache_v1' ->> 'version') = '1'
),
resolved AS (
    SELECT
        ca.*,
        pa.native_terminal_observed_at_utc AS predecessor_native_terminal_observed_at_utc,
        pa.input_tokens AS predecessor_input_tokens,
        pa.cached_tokens AS predecessor_cached_tokens,
        pa.upstream_request_id AS predecessor_upstream_request_id,
        pa.provider_response_id AS predecessor_provider_response_id,
        pa.terminal_outcome AS predecessor_terminal_outcome,
        pa.provider_diagnostic AS predecessor_provider_diagnostic,
        pa.attempt_conflict AS predecessor_attempt_conflict,
        (pa.native_terminal_observed_at_utc)::timestamptz AS predecessor_terminal_at
    FROM current_attempts AS ca
    LEFT JOIN predecessor_attempts AS pa
      ON pa.predecessor_call_id = ca.predecessor_call_id
     AND pa.predecessor_ordinal = ca.predecessor_ordinal
),
evaluated AS (
    SELECT
        r.*,
        (r.followup_started_at_utc)::timestamptz AS followup_started_at,
        CASE
            WHEN r.input_tokens ->> 'state' = 'reported'
             AND r.input_tokens ->> 'value' ~ '^-?[0-9]{1,30}$'
            THEN (r.input_tokens ->> 'value')::numeric END AS current_input,
        CASE
            WHEN r.cached_tokens ->> 'state' = 'reported'
             AND r.cached_tokens ->> 'value' ~ '^-?[0-9]{1,30}$'
            THEN (r.cached_tokens ->> 'value')::numeric END AS current_cached,
        CASE
            WHEN r.predecessor_input_tokens ->> 'state' = 'reported'
             AND r.predecessor_input_tokens ->> 'value' ~ '^-?[0-9]{1,30}$'
            THEN (r.predecessor_input_tokens ->> 'value')::numeric END AS prior_input,
        CASE
            WHEN r.predecessor_cached_tokens ->> 'state' = 'reported'
             AND r.predecessor_cached_tokens ->> 'value' ~ '^-?[0-9]{1,30}$'
            THEN (r.predecessor_cached_tokens ->> 'value')::numeric END AS prior_cached,
        CASE
            WHEN r.predecessor_terminal_at IS NOT NULL
            THEN EXTRACT(EPOCH FROM ((r.followup_started_at_utc)::timestamptz - r.predecessor_terminal_at))
        END AS gap_seconds
    FROM resolved AS r
)
SELECT
    row_id,
    litellm_call_id,
    session_id,
    row_model,
    litellm_environment,
    namespace_version,
    provider_cache_status,
    provider_cache_miss_reason,
    logical_request_id,
    canonical_session_id,
    attempt_key,
    attempt_ordinal,
    attempt_call_id,
    attempt_conflict,
    is_follow_up,
    attempt_state,
    terminal_outcome,
    followup_started_at_utc,
    dispatched_at_utc,
    account_label,
    account_hash,
    sent_model,
    turn_state_stages,
    upstream_request_id,
    upstream_request_id_source,
    attempt_provider_response_id,
    native_terminal_observed_at_utc,
    input_tokens,
    cached_tokens,
    provider_diagnostic,
    comparison,
    retry_parent,
    predecessor_ref,
    predecessor_call_id,
    predecessor_ordinal,
    predecessor_native_terminal_observed_at_utc,
    predecessor_input_tokens,
    predecessor_cached_tokens,
    predecessor_upstream_request_id,
    predecessor_provider_response_id,
    predecessor_terminal_outcome,
    predecessor_provider_diagnostic,
    predecessor_attempt_conflict,
    current_input,
    current_cached,
    prior_input,
    prior_cached,
    gap_seconds
FROM evaluated
WHERE is_follow_up IS TRUE
  AND current_input > $7::int
  AND gap_seconds >= 0
  AND gap_seconds <= EXTRACT(EPOCH FROM $8::interval)
  AND prior_input > 0
  AND 4 * prior_cached > 3 * prior_input
  AND 10 * current_cached < current_input
ORDER BY
    native_terminal_observed_at_utc::timestamptz DESC,
    litellm_call_id ASC,
    attempt_ordinal ASC
LIMIT $9::int
"""


def evaluate_drop_predicate(
    *,
    is_follow_up: bool,
    current_input: int | None,
    current_cached: int | None,
    prior_input: int | None,
    prior_cached: int | None,
    gap_seconds: float | None,
) -> tuple[bool, list[str]]:
    """Return ``(matches, failed_predicates)`` using exact integer arithmetic.

    Missing or invalid usage (``None``) never matches; a reported ``0`` is a
    valid value and is distinct from absence.
    """
    failures: list[str] = []
    if not is_follow_up:
        failures.append("not_native_codex_oauth_follow_up")
    if current_input is None or current_cached is None:
        failures.append("current_usage_missing_or_invalid")
    if prior_input is None or prior_cached is None:
        failures.append("predecessor_usage_missing_or_invalid")
    if gap_seconds is None:
        failures.append("predecessor_terminal_time_unavailable")
    if failures:
        return False, failures
    assert current_input is not None and current_cached is not None
    assert prior_input is not None and prior_cached is not None
    assert gap_seconds is not None
    if current_input <= DROP_MIN_CURRENT_INPUT_TOKENS_EXCLUSIVE:
        failures.append("current_input_tokens_at_or_below_100000")
    if gap_seconds < 0 or gap_seconds > DROP_MAX_GAP_SECONDS_INCLUSIVE:
        failures.append("gap_outside_0_to_10_seconds")
    if prior_input <= 0:
        failures.append("prior_input_tokens_not_positive")
    if 4 * prior_cached <= 3 * prior_input:
        failures.append("prior_cached_share_not_above_75_percent")
    if 10 * current_cached >= current_input:
        failures.append("current_cached_share_not_below_10_percent")
    return not failures, failures


def _exact_gap_seconds(
    *, followup_started_at_utc: datetime | None, predecessor_terminal_at_utc: datetime | None
) -> float | None:
    if followup_started_at_utc is None or predecessor_terminal_at_utc is None:
        return None
    # Microsecond precision is the persisted contract. Deriving the value from
    # the integer microsecond delta keeps 0 s and 10 s exactly representable.
    delta = followup_started_at_utc - predecessor_terminal_at_utc
    microseconds = delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds
    return microseconds / 1_000_000


def _share(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _format_utc(value: datetime | None) -> str | None:
    """Emit the persisted RFC3339 ``Z`` shape; never a ``+00:00`` offset."""
    if value is None:
        return None
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _reported_value(usage: dict[str, Any] | None) -> int | None:
    return usage["value"] if usage is not None and usage["state"] == "reported" else None


def classify_drop(
    *,
    comparison: dict[str, Any] | None,
    provider_diagnostic: str | None,
) -> str:
    """Map the recorded comparison/provider reason onto the view's closed classes.

    ``changed`` means the recorded evidence names a cause: a provider
    diagnostic, a non-append-only relation (changed or truncated), or a
    separately recorded cache-affecting settings change.
    ``settings_changed`` also reports the whole-body ``prepared_body`` and
    ``residual_envelope`` domains, which change on every append and are not
    causes, so those two domains are excluded explicitly.
    """
    if provider_diagnostic is not None:
        return CLASSIFICATION_CHANGED
    if comparison is None or comparison.get("availability") != "available":
        return CLASSIFICATION_UNAVAILABLE
    relation = comparison.get("relation")
    settings_changed = comparison.get("settings_changed")
    cache_affecting_setting_changed = isinstance(settings_changed, list) and any(
        domain in _CACHE_AFFECTING_SETTING_DOMAINS for domain in settings_changed
    )
    if (
        relation in (ComparisonRelation.CHANGED.value, ComparisonRelation.TRUNCATED.value)
        or cache_affecting_setting_changed
    ):
        return CLASSIFICATION_CHANGED
    return CLASSIFICATION_UNCHANGED_UNEXPLAINED


def _assert_row_consistent(record: Any) -> None:
    """Reject rows whose identity, conflict, or version fields contradict."""
    if record["attempt_call_id"] != record["litellm_call_id"]:
        raise CodexPromptCacheContractError("current.litellm_call_id: does not match owning row")
    if record["namespace_version"] != 1:
        raise CodexPromptCacheContractError("current.namespace_version: unsupported (expected 1)")
    if record["attempt_conflict"] is True:
        raise CodexPromptCacheContractError("current.attempt_conflict: conflicted attempts cannot match")
    if record["predecessor_attempt_conflict"] is True:
        raise CodexPromptCacheContractError("predecessor.attempt_conflict: conflicted attempts cannot match")


def _validated_scalars(record: Any) -> dict[str, Any]:
    """Validate every allowlisted scalar once; the projection reads only these."""
    return {
        "environment": _bounded_text(record["litellm_environment"], field="row.litellm_environment", max_length=64),
        "dispatched_at": _utc_timestamp(record["dispatched_at_utc"], field="current.dispatched_at_utc"),
        "native_terminal_observed_at": _utc_timestamp(
            record["native_terminal_observed_at_utc"],
            field="current.native_terminal_observed_at_utc",
        ),
        "state": _closed_enum(record["attempt_state"], field="current.state", allowed=ATTEMPT_STATE_VALUES),
        "terminal_outcome": _closed_enum(
            record["terminal_outcome"],
            field="current.terminal_outcome",
            allowed=TERMINAL_OUTCOME_VALUES,
        ),
        "predecessor_terminal_outcome": _closed_enum(
            record["predecessor_terminal_outcome"],
            field="predecessor.terminal_outcome",
            allowed=TERMINAL_OUTCOME_VALUES,
        ),
        "predecessor_provider_diagnostic": _closed_enum(
            record["predecessor_provider_diagnostic"],
            field="predecessor.provider_diagnostic",
            allowed=PROVIDER_DIAGNOSTIC_VALUES,
        ),
        "upstream_request_id_source": _bounded_text(
            record["upstream_request_id_source"],
            field="current.upstream_request_id_source",
            max_length=64,
        ),
        "account_label": _bounded_text(record["account_label"], field="current.account_label", max_length=128),
        "account_hash": _bounded_id(record["account_hash"], field="current.account_hash"),
        "model": _bounded_text(record["sent_model"], field="current.model", max_length=128),
        "session_id": _bounded_id(record["session_id"], field="row.session_id"),
        "canonical_session_id": _bounded_id(record["canonical_session_id"], field="current.canonical_session_id"),
        "logical_request_id": _bounded_id(record["logical_request_id"], field="current.logical_request_id"),
        "upstream_request_id": _bounded_id(record["upstream_request_id"], field="current.upstream_request_id"),
        "provider_response_id": _bounded_id(
            record["attempt_provider_response_id"], field="current.provider_response_id"
        ),
        "predecessor_upstream_request_id": _bounded_id(
            record["predecessor_upstream_request_id"], field="predecessor.upstream_request_id"
        ),
        "predecessor_provider_response_id": _bounded_id(
            record["predecessor_provider_response_id"], field="predecessor.provider_response_id"
        ),
        "provider_cache_status": _bounded_text(
            record["provider_cache_status"], field="row.provider_cache_status", max_length=64
        ),
        "provider_cache_miss_reason": _bounded_text(
            record["provider_cache_miss_reason"],
            field="row.provider_cache_miss_reason",
            max_length=128,
        ),
    }


def _project_row(record: Any) -> dict[str, Any] | None:
    """Validate one fetched row and build the allowlisted JSON projection.

    Returns ``None`` for rows that fail the exact predicate on re-validation or
    that carry conflicted attempts; both are reported as explicit exclusions by
    the caller rather than silently dropped from counts.
    """
    current_input = _usage(record["input_tokens"], field="current.input_tokens")
    current_cached = _usage(record["cached_tokens"], field="current.cached_tokens")
    predecessor_input = _usage(record["predecessor_input_tokens"], field="predecessor.input_tokens")
    predecessor_cached = _usage(record["predecessor_cached_tokens"], field="predecessor.cached_tokens")
    followup_started_at = _utc_timestamp(record["followup_started_at_utc"], field="current.followup_started_at_utc")
    predecessor_terminal_at = _utc_timestamp(
        record["predecessor_native_terminal_observed_at_utc"],
        field="predecessor.native_terminal_observed_at_utc",
    )
    comparison = _comparison(record["comparison"])
    provider_diagnostic = _closed_enum(
        record["provider_diagnostic"],
        field="current.provider_diagnostic",
        allowed=PROVIDER_DIAGNOSTIC_VALUES,
    )
    _assert_row_consistent(record)
    scalars = _validated_scalars(record)
    gap_seconds = _exact_gap_seconds(
        followup_started_at_utc=followup_started_at, predecessor_terminal_at_utc=predecessor_terminal_at
    )
    matches, _predicate_failures = evaluate_drop_predicate(
        is_follow_up=record["is_follow_up"] is True,
        current_input=_reported_value(current_input),
        current_cached=_reported_value(current_cached),
        prior_input=_reported_value(predecessor_input),
        prior_cached=_reported_value(predecessor_cached),
        gap_seconds=gap_seconds,
    )
    if not matches:
        return None
    predecessor_ref = _attempt_reference(record["predecessor_ref"], field="predecessor")
    if predecessor_ref is None:
        return None
    if (
        predecessor_ref["litellm_call_id"] != record["predecessor_call_id"]
        or predecessor_ref["ordinal"] != record["predecessor_ordinal"]
    ):
        raise CodexPromptCacheContractError("predecessor: joined row does not match the recorded reference")
    current_input_value = _reported_value(current_input)
    current_cached_value = _reported_value(current_cached)
    prior_input_value = _reported_value(predecessor_input)
    prior_cached_value = _reported_value(predecessor_cached)
    assert current_input_value is not None and current_cached_value is not None
    assert prior_input_value is not None and prior_cached_value is not None
    return {
        "environment": scalars["environment"],
        "litellm_call_id": record["litellm_call_id"],
        "ordinal": record["attempt_ordinal"],
        "logical_request_id": scalars["logical_request_id"],
        "session_id": scalars["session_id"],
        "canonical_session_id": scalars["canonical_session_id"],
        "account_label": scalars["account_label"],
        "account_hash": scalars["account_hash"],
        "model": scalars["model"],
        "followup_started_at_utc": _format_utc(followup_started_at),
        "dispatched_at_utc": _format_utc(scalars["dispatched_at"]),
        "state": scalars["state"],
        "terminal_outcome": scalars["terminal_outcome"],
        "upstream_request_id": scalars["upstream_request_id"],
        "upstream_request_id_source": scalars["upstream_request_id_source"],
        "provider_response_id": scalars["provider_response_id"],
        "native_terminal_observed_at_utc": _format_utc(scalars["native_terminal_observed_at"]),
        "input_tokens": current_input_value,
        "cached_tokens": current_cached_value,
        "cached_share": _share(current_cached_value, current_input_value),
        "provider_diagnostic": provider_diagnostic,
        "turn_state_stages": _turn_state_stages(
            record["turn_state_stages"],
            field="current.turn_state_stages",
        ),
        "comparison": comparison,
        "retry_parent": _attempt_reference(record["retry_parent"], field="current.retry_parent"),
        "litellm_cache_label": {
            "provider_cache_status": scalars["provider_cache_status"],
            "provider_cache_miss_reason": scalars["provider_cache_miss_reason"],
        },
        "predecessor": {
            "litellm_call_id": predecessor_ref["litellm_call_id"],
            "ordinal": predecessor_ref["ordinal"],
            "native_terminal_observed_at_utc": _format_utc(predecessor_terminal_at),
            "terminal_outcome": scalars["predecessor_terminal_outcome"],
            "upstream_request_id": scalars["predecessor_upstream_request_id"],
            "provider_response_id": scalars["predecessor_provider_response_id"],
            "input_tokens": prior_input_value,
            "cached_tokens": prior_cached_value,
            "cached_share": _share(prior_cached_value, prior_input_value),
            "provider_diagnostic": scalars["predecessor_provider_diagnostic"],
            "attempt_conflict": record["predecessor_attempt_conflict"] is True,
        },
        "gap_seconds": gap_seconds,
        "attempt_conflict": record["attempt_conflict"] is True,
        "classification": classify_drop(comparison=comparison, provider_diagnostic=provider_diagnostic),
    }


def _exclusion(record: Any, *, reason: str, failures: list[str] | None = None) -> dict[str, Any]:
    """Build one explicit exclusion entry; never include raw metadata."""
    return {
        "reason": reason,
        "failures": list(failures or []),
        "litellm_call_id": record["litellm_call_id"],
        "ordinal": record["attempt_ordinal"],
        "logical_request_id": record["logical_request_id"],
        "session_id": record["session_id"],
        "canonical_session_id": record["canonical_session_id"],
        "account_hash": record["account_hash"],
        "model": record["sent_model"],
        "followup_started_at_utc": record["followup_started_at_utc"],
    }


def _project_fetched_rows(
    records: Sequence[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate fetched rows into matches plus explicit exclusions.

    Rows failing the exact predicate on re-validation and conflicted attempts
    are returned as exclusions with a reason, never silently dropped. A
    malformed namespace raises so the CLI surfaces a contract error instead of
    presenting an incomplete result as complete.
    """
    matches: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for record in records:
        if record["attempt_conflict"] is True:
            exclusions.append(_exclusion(record, reason="current_attempt_conflicted"))
            continue
        if record["predecessor_attempt_conflict"] is True:
            exclusions.append(_exclusion(record, reason="predecessor_attempt_conflicted"))
            continue
        projected = _project_row(record)
        if projected is None:
            failures = _row_predicate_failures(record)
            exclusions.append(_exclusion(record, reason="predicate_not_met", failures=failures))
            continue
        matches.append(projected)
    return matches, exclusions


def _row_predicate_failures(record: Any) -> list[str]:
    try:
        current_input = _usage(record["input_tokens"], field="current.input_tokens")
        current_cached = _usage(record["cached_tokens"], field="current.cached_tokens")
        predecessor_input = _usage(record["predecessor_input_tokens"], field="predecessor.input_tokens")
        predecessor_cached = _usage(record["predecessor_cached_tokens"], field="predecessor.cached_tokens")
        followup_started_at = _utc_timestamp(record["followup_started_at_utc"], field="current.followup_started_at_utc")
        predecessor_terminal_at = _utc_timestamp(
            record["predecessor_native_terminal_observed_at_utc"],
            field="predecessor.native_terminal_observed_at_utc",
        )
    except CodexPromptCacheContractError:
        return ["row_failed_contract_validation"]
    _matches, failures = evaluate_drop_predicate(
        is_follow_up=record["is_follow_up"] is True,
        current_input=_reported_value(current_input),
        current_cached=_reported_value(current_cached),
        prior_input=_reported_value(predecessor_input),
        prior_cached=_reported_value(predecessor_cached),
        gap_seconds=_exact_gap_seconds(
            followup_started_at_utc=followup_started_at,
            predecessor_terminal_at_utc=predecessor_terminal_at,
        ),
    )
    return failures


async def _fetch_rows_with_timeout(
    conn: Any,
    *,
    since: datetime,
    until: datetime,
    environment: str,
    account_hash: str | None,
    model: str | None,
    canonical_session_id: str | None,
    limit: int,
    timeout_ms: int,
) -> list[Any]:
    async with conn.transaction():
        # READ ONLY keeps the CLI from becoming a write path through a future
        # edit. ``set_config(..., true)`` scopes the timeout to this
        # transaction so the statement stays a single bound SELECT.
        await conn.execute("SET TRANSACTION READ ONLY")
        await conn.execute("SELECT set_config('statement_timeout', $1::text, true)", f"{timeout_ms}ms")
        rows = await conn.fetch(
            CODEX_PROMPT_CACHE_RECENT_DROPS_SQL,
            since,
            until,
            environment,
            account_hash,
            model,
            canonical_session_id,
            DROP_MIN_CURRENT_INPUT_TOKENS_EXCLUSIVE,
            _MAX_GAP_INTERVAL,
            limit,
        )
    # The session-history pool uses asyncpg's default JSONB text codec.
    result = []
    for row in rows:
        projected = dict(row)
        for field in (
            "turn_state_stages",
            "input_tokens",
            "cached_tokens",
            "comparison",
            "retry_parent",
            "predecessor_ref",
            "predecessor_input_tokens",
            "predecessor_cached_tokens",
        ):
            value = projected[field]
            if isinstance(value, str):
                projected[field] = json.loads(value)
        result.append(projected)
    return result


_CURRENT_DATABASE_SQL = "SELECT current_database()"
_REQUIRED_DATABASE_NAME = "aawm_tristore"
_MAX_GAP_INTERVAL = timedelta(seconds=DROP_MAX_GAP_SECONDS_INCLUSIVE)


async def fetch_recent_codex_prompt_cache_drops(
    *,
    since: datetime,
    until: datetime,
    environment: str,
    account_hash: str | None = None,
    model: str | None = None,
    canonical_session_id: str | None = None,
    limit: int = DEFAULT_LIMIT,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """Run the one bounded read-only SELECT and project allowlisted output.

    Returns ``{"matches": [...], "exclusions": [...], "truncated": bool}``.
    Exclusions name conflicted attempts and rows that fail the predicate on
    re-validation; a ``truncated`` result means the limit was reached and older
    drops may exist. The caller must not present an empty result as proof of
    complete diagnostic coverage.
    """
    if since >= until:
        raise ValueError("since must be earlier than until")
    validate_limit_and_timeout(limit=limit, timeout_ms=timeout_ms)
    pool = await _get_aawm_session_history_pool()
    async with pool.acquire() as conn:
        database_name = await conn.fetchval(_CURRENT_DATABASE_SQL)
        if database_name != _REQUIRED_DATABASE_NAME:
            raise RuntimeError(
                "Codex prompt-cache drop queries require database "
                f"{_REQUIRED_DATABASE_NAME!r}; connected database is {database_name!r}"
            )
        records = await _fetch_rows_with_timeout(
            conn,
            since=since,
            until=until,
            environment=environment,
            account_hash=account_hash,
            model=model,
            canonical_session_id=canonical_session_id,
            limit=limit,
            timeout_ms=timeout_ms,
        )
    matches, exclusions = _project_fetched_rows(records)
    return {
        "database": database_name,
        "since": since,
        "until": until,
        "environment": environment,
        "account_hash": account_hash,
        "model": model,
        "canonical_session_id": canonical_session_id,
        "limit": limit,
        "timeout_ms": timeout_ms,
        "truncated": len(records) >= limit,
        "matches": matches,
        "exclusions": exclusions,
    }


def validate_limit_and_timeout(*, limit: int, timeout_ms: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if not 1 <= limit <= _MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {_MAX_LIMIT}")
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
        raise TypeError("timeout_ms must be an integer")
    if not 1 <= timeout_ms <= _MAX_TIMEOUT_MS:
        raise ValueError(f"timeout_ms must be between 1 and {_MAX_TIMEOUT_MS}")
