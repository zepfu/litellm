"""Write-side validation for the D1-802 ``codex_prompt_cache_v1`` namespace.

The namespace is persisted under ``session_history.metadata`` and merged by
``_AAWM_SESSION_HISTORY_INSERT_SQL`` under the row's ``ON CONFLICT`` lock.
This module is the single write-side gate: a payload that fails validation is
stripped before the payload is built, so a malformed or partial namespace can
never reach the merge expression or poison ordinary session-history
persistence. It is deliberately independent of the read-side validator in
``codex_prompt_cache_drops.py``: that one projects a persisted namespace into
the operational query output and forbids ``promotion_ticket`` in its output,
whereas this one accepts the bounded opaque ticket that postcommit receipt
extraction needs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, NoReturn

from litellm.integrations.aawm_session_history.sql import (
    CODEX_PROMPT_CACHE_METADATA_KEY,
    CODEX_PROMPT_CACHE_SUPPORTED_VERSION,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    PROVIDER_DIAGNOSTIC_VALUES,
)

__all__ = [
    "CODEX_PROMPT_CACHE_METADATA_KEY",
    "CODEX_PROMPT_CACHE_SUPPORTED_VERSION",
    "CodexPromptCacheWriteError",
    "extract_codex_prompt_cache_receipts",
    "sanitized_codex_prompt_cache_metadata",
    "validate_codex_prompt_cache_v1_for_write",
]


class CodexPromptCacheWriteError(ValueError):
    """Raised when an incoming D1 namespace fails the frozen v1 contract."""


_RFC3339_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")
_ORDINAL_KEY_RE = re.compile(r"^[1-9]\d{0,9}$")
_MAX_ORDINAL = 2_147_483_647
_PROMOTION_TICKET_RE = re.compile(r"^[A-Za-z0-9._:\-]{1,512}$")

# Closed vocabularies. These mirror the read-side contract owned by
# ``codex_prompt_cache_drops.py`` and the fingerprint ``types.py`` so a value
# this gate accepts is one the reader can project.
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
USAGE_STATE_VALUES = frozenset({"absent", "reported", "invalid"})
UPSTREAM_REQUEST_ID_SOURCE_VALUES = frozenset({"x-request-id", "x-oai-request-id"})
USAGE_SOURCE_VALUES = frozenset(
    {
        "response.usage.input_tokens",
        "response.usage.input_tokens_details.cached_tokens",
        "response.usage.prompt_tokens_details.cached_tokens",
    }
)

COMPARISON_AVAILABILITY_VALUES = frozenset({"available", "missing", "ambiguous", "incompatible", "unavailable"})
COMPARISON_UNAVAILABLE_REASON_VALUES = frozenset(
    {
        "no_baseline",
        "predecessor_fenced",
        "overlapping_candidates",
        "key_epoch_mismatch",
        "encoding_mismatch",
        "scope_mismatch",
        "capacity_exhausted",
        "store_unavailable",
        "snapshot_expired",
        "snapshot_unbuildable",
        "key_unavailable",
        "auth_scope_unavailable",
    }
)
_COMPARISON_REASON_BY_AVAILABILITY: dict[str, frozenset] = {
    "available": frozenset(),
    "missing": frozenset({"no_baseline", "predecessor_fenced"}),
    "ambiguous": frozenset({"overlapping_candidates"}),
    "incompatible": frozenset({"key_epoch_mismatch", "encoding_mismatch", "scope_mismatch"}),
    "unavailable": frozenset(
        {
            "capacity_exhausted",
            "store_unavailable",
            "snapshot_expired",
            "snapshot_unbuildable",
            "key_unavailable",
            "auth_scope_unavailable",
        }
    ),
}
COMPARISON_RELATION_VALUES = frozenset({"identical", "appended", "changed", "truncated"})
SETTINGS_CHANGED_VALUES = frozenset(
    {
        "model",
        "reasoning_effort",
        "service_tier",
        "tools",
        "tool_choice",
        "parallel_tools",
        "cache_settings",
        "residual_envelope",
        "prepared_body",
    }
)
# Ordered exactly like ``SETTING_DOMAINS`` in the fingerprint ``types.py`` and
# the read-side comparison projector, so a canonical equal-replay comparison
# sorts identically on every side.
_SETTINGS_CHANGED_ORDER: dict[str, int] = {
    name: index
    for index, name in enumerate(
        (
            "model",
            "reasoning_effort",
            "service_tier",
            "tools",
            "tool_choice",
            "parallel_tools",
            "cache_settings",
            "residual_envelope",
            "prepared_body",
        )
    )
}
ITEM_TYPE_VALUES = frozenset(
    {
        "end_of_input",
        "message",
        "function_call",
        "function_call_output",
        "web_search_call",
        "computer_call",
        "reasoning",
        "image_generation_call",
        "code_interpreter_call",
        "local_shell_call",
        "mcp_call",
        "mcp_list_tools",
        "mcp_approval_request",
        "mcp_approval_response",
        "custom_tool_call",
        "item_reference",
        "other",
        "malformed",
    }
)

# Exact key sets. The namespace is closed: an unknown key is rejected rather
# than passed through, so no future field can leak content by accident.
_NAMESPACE_KEYS = frozenset(
    {
        "version",
        "logical_request_id",
        "followup_started_at_utc",
        "canonical_session_id",
        "environment",
        "predecessor",
        "attempts",
        "conflicts",
    }
)
_ATTEMPT_KEYS = frozenset(
    {
        "ordinal",
        "litellm_call_id",
        "retry_parent",
        "state",
        "terminal_outcome",
        "followup_started_at_utc",
        "dispatched_at_utc",
        "account_label",
        "account_hash",
        "model",
        "is_follow_up",
        "turn_state_stages",
        "upstream_request_id",
        "upstream_request_id_source",
        "provider_response_id",
        "native_terminal_observed_at_utc",
        "input_tokens",
        "cached_tokens",
        "provider_diagnostic",
        "comparison",
        "promotion_ticket",
    }
)
_USAGE_KEYS = frozenset({"state", "value", "source"})
_TURN_STATE_STAGE_KEYS = frozenset({"received", "verified", "final_header_present", "forwarded"})
_REFERENCE_KEYS = frozenset({"litellm_call_id", "ordinal"})
_COMPARISON_KEYS = frozenset(
    {
        "availability",
        "unavailable_reason",
        "matched_prior_item_count",
        "relation",
        "append_only",
        "first_changed_index",
        "prior_item_type",
        "current_item_type",
        "settings_changed",
    }
)


def _fail(field: str, detail: str) -> NoReturn:
    raise CodexPromptCacheWriteError(f"{field}: {detail}")


def _utc_timestamp(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _RFC3339_UTC_RE.match(value):
        _fail(field, "expected RFC3339 UTC 'Z' timestamp")
    assert isinstance(value, str)
    # ``fromisoformat`` accepts impossible calendar/time values that the
    # regex alone cannot rule out; a stored value must round-trip.
    try:
        # Python 3.9 ``fromisoformat`` does not accept a trailing ``Z``.
        datetime.fromisoformat(
            value.replace("Z", "+00:00")  # noqa: FURB162 -- Python 3.9
        ).astimezone(UTC)
    except ValueError:
        _fail(field, "not a valid calendar timestamp")
    return value


def _bounded_text(value: Any, *, field: str, max_length: int = 256) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > max_length:
        _fail(field, f"expected non-empty text <= {max_length}")
    assert isinstance(value, str)
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        _fail(field, "control characters are not allowed")
    return value


def _bounded_id(value: Any, *, field: str) -> str | None:
    text = _bounded_text(value, field=field, max_length=128)
    if text is not None and not _SAFE_ID_RE.match(text):
        _fail(field, "unexpected identifier shape")
    return text


def _exact_int(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        _fail(field, "boolean is not an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    _fail(field, "expected exact integer")


def _non_negative_int(value: Any, *, field: str) -> int | None:
    parsed = _exact_int(value, field=field)
    if parsed is not None and parsed < 0:
        _fail(field, "expected non-negative integer")
    return parsed


def _closed_enum(value: Any, *, field: str, allowed: frozenset) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in allowed:
        _fail(field, "value outside closed enum")
    return value


def _bool(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        _fail(field, "expected boolean")
    return value


def _exact_keys(value: Any, *, field: str, keys: frozenset, required: frozenset) -> None:
    if not isinstance(value, Mapping):
        _fail(field, "expected object")
    assert isinstance(value, Mapping)
    unknown = set(value.keys()) - keys
    if unknown:
        _fail(field, f"unexpected keys: {sorted(k for k in unknown if isinstance(k, str))}")
    missing = required - set(value.keys())
    if missing:
        _fail(field, f"missing required keys: {sorted(missing)}")


def _usage(value: Any, *, field: str) -> dict[str, Any]:
    _exact_keys(value, field=field, keys=_USAGE_KEYS, required=_USAGE_KEYS)
    assert isinstance(value, Mapping)
    state = _closed_enum(value["state"], field=f"{field}.state", allowed=USAGE_STATE_VALUES)
    assert state is not None
    if state == "reported":
        tokens = _non_negative_int(value["value"], field=f"{field}.value")
        if tokens is None:
            _fail(f"{field}.value", "reported usage requires a value")
        source = _bounded_text(value["source"], field=f"{field}.source", max_length=128)
        if source is None:
            _fail(f"{field}.source", "reported usage requires a source path")
        if source not in USAGE_SOURCE_VALUES:
            _fail(f"{field}.source", "value outside closed enum")
        return {"state": "reported", "value": tokens, "source": source}
    if value["value"] is not None:
        _fail(f"{field}.value", f"must be null when {state}")
    source = value["source"]
    if state == "absent" and source is not None:
        _fail(f"{field}.source", "must be null when absent")
    if state == "invalid":
        # ``invalid`` keeps the offending path so the reader can tell a
        # malformed usage object from an absent one.
        if source is None:
            _fail(f"{field}.source", "invalid usage requires a source path")
        if source not in USAGE_SOURCE_VALUES:
            _fail(f"{field}.source", "value outside closed enum")
    return {"state": state, "value": None, "source": source}


def _turn_state_stages(value: Any, *, field: str) -> dict[str, bool] | None:
    if value is None:
        return None
    _exact_keys(
        value,
        field=field,
        keys=_TURN_STATE_STAGE_KEYS,
        required=_TURN_STATE_STAGE_KEYS,
    )
    assert isinstance(value, Mapping)
    stages = {name: _bool(value[name], field=f"{field}.{name}") for name in _TURN_STATE_STAGE_KEYS}
    if stages["verified"] and not stages["received"]:
        _fail(field, "verified requires receipt")
    if stages["final_header_present"] and not stages["verified"]:
        _fail(field, "final header requires verification")
    if stages["forwarded"] and not stages["final_header_present"]:
        _fail(field, "forwarding requires the final header")
    return stages


def _attempt_reference(value: Any, *, field: str) -> dict[str, Any] | None:
    if value is None:
        return None
    _exact_keys(value, field=field, keys=_REFERENCE_KEYS, required=_REFERENCE_KEYS)
    assert isinstance(value, Mapping)
    call_id = _bounded_id(value["litellm_call_id"], field=f"{field}.litellm_call_id")
    if call_id is None:
        _fail(f"{field}.litellm_call_id", "required")
    ordinal = _ordinal(value["ordinal"], field=f"{field}.ordinal")
    return {"litellm_call_id": call_id, "ordinal": ordinal}


def _ordinal(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        _fail(field, "boolean is not an ordinal")
    if isinstance(value, int):
        ordinal = value
    elif isinstance(value, str) and _ORDINAL_KEY_RE.match(value):
        ordinal = int(value)
    else:
        _fail(field, "expected positive integer ordinal")
    if not 1 <= ordinal <= _MAX_ORDINAL:
        _fail(field, "ordinal out of range")
    return ordinal


def _validate_available_comparison_semantics(
    *,
    relation: str | None,
    append_only: bool | None,
    matched: int | None,
    first_changed_index: int | None,
    prior_item_type: str | None,
    current_item_type: str | None,
) -> None:
    divergent_relations = {"appended", "changed", "truncated"}
    if relation in divergent_relations and first_changed_index is None:
        _fail("comparison.first_changed_index", "required when relation is not identical")
    if first_changed_index is not None and (prior_item_type is None or current_item_type is None):
        _fail(
            "comparison.prior_item_type/current_item_type",
            "required with first_changed_index",
        )
    if relation not in divergent_relations and (
        first_changed_index is not None or prior_item_type is not None or current_item_type is not None
    ):
        _fail("comparison", "identical relation cannot carry a first-change position")
    if (
        relation in divergent_relations
        and first_changed_index is not None
        and matched is not None
        and first_changed_index != matched
    ):
        _fail("comparison.first_changed_index", "must equal matched_prior_item_count")
    if relation is not None and append_only is not None:
        expected_append_only = relation in {"identical", "appended"}
        if append_only is not expected_append_only:
            _fail("comparison.append_only", "must describe ordered input reuse")
    if relation == "appended" and (prior_item_type != "end_of_input" or current_item_type == "end_of_input"):
        _fail("comparison.prior_item_type", "appended relation requires end_of_input")
    if relation == "truncated" and (current_item_type != "end_of_input" or prior_item_type == "end_of_input"):
        _fail("comparison.current_item_type", "truncated relation requires end_of_input")
    if relation == "changed" and "end_of_input" in {prior_item_type, current_item_type}:
        _fail("comparison", "changed relation cannot use end_of_input")


def _comparison(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    _exact_keys(value, field="comparison", keys=_COMPARISON_KEYS, required=_COMPARISON_KEYS)
    assert isinstance(value, Mapping)
    availability = _closed_enum(
        value["availability"],
        field="comparison.availability",
        allowed=COMPARISON_AVAILABILITY_VALUES,
    )
    assert availability is not None
    matched = _non_negative_int(value["matched_prior_item_count"], field="comparison.matched_prior_item_count")
    relation = _closed_enum(value["relation"], field="comparison.relation", allowed=COMPARISON_RELATION_VALUES)
    append_only_value = value["append_only"]
    append_only = None if append_only_value is None else _bool(append_only_value, field="comparison.append_only")
    first_changed_index = _non_negative_int(value["first_changed_index"], field="comparison.first_changed_index")
    prior_item_type = _closed_enum(
        value["prior_item_type"], field="comparison.prior_item_type", allowed=ITEM_TYPE_VALUES
    )
    current_item_type = _closed_enum(
        value["current_item_type"], field="comparison.current_item_type", allowed=ITEM_TYPE_VALUES
    )
    raw_settings = value["settings_changed"]
    settings_changed: list[str] = []
    if raw_settings is not None:
        if not isinstance(raw_settings, list):
            _fail("comparison.settings_changed", "expected array")
        for entry in raw_settings:
            if entry not in SETTINGS_CHANGED_VALUES:
                _fail("comparison.settings_changed", "outside closed enum")
            if entry not in settings_changed:
                settings_changed.append(entry)
        settings_changed.sort(key=_SETTINGS_CHANGED_ORDER.__getitem__)
    raw_reason = value["unavailable_reason"]
    reason = (
        None
        if raw_reason is None
        else _closed_enum(
            raw_reason,
            field="comparison.unavailable_reason",
            allowed=COMPARISON_UNAVAILABLE_REASON_VALUES,
        )
    )
    if availability != "available":
        if reason is None or reason not in _COMPARISON_REASON_BY_AVAILABILITY[availability]:
            _fail("comparison.unavailable_reason", "does not belong to the availability")
        if (
            matched is not None
            or relation is not None
            or append_only is not None
            or first_changed_index is not None
            or prior_item_type is not None
            or current_item_type is not None
            or settings_changed
        ):
            _fail("comparison", "non-available comparison cannot carry comparison results")
    else:
        if reason is not None:
            _fail("comparison.unavailable_reason", "available comparison cannot carry a reason")
        if matched is None or relation is None or append_only is None:
            _fail("comparison", "available comparison requires matched count and relation")
    _validate_available_comparison_semantics(
        relation=relation,
        append_only=append_only,
        matched=matched,
        first_changed_index=first_changed_index,
        prior_item_type=prior_item_type,
        current_item_type=current_item_type,
    )
    return {
        "availability": availability,
        "unavailable_reason": reason,
        "matched_prior_item_count": matched,
        "relation": relation,
        "append_only": append_only,
        "first_changed_index": first_changed_index,
        "prior_item_type": prior_item_type,
        "current_item_type": current_item_type,
        "settings_changed": settings_changed,
    }


def _attempt(value: Any, *, ordinal: int, call_id: str) -> dict[str, Any]:
    field = f"attempts[{ordinal}]"
    _exact_keys(
        value,
        field=field,
        keys=_ATTEMPT_KEYS,
        required=_ATTEMPT_KEYS - {"turn_state_stages"},
    )
    assert isinstance(value, Mapping)
    attempt_call_id = _bounded_id(value["litellm_call_id"], field=f"{field}.litellm_call_id")
    if attempt_call_id != call_id:
        _fail(f"{field}.litellm_call_id", "does not match owning row")
    if _ordinal(value["ordinal"], field=f"{field}.ordinal") != ordinal:
        _fail(f"{field}.ordinal", "does not match its map key")
    state = _closed_enum(value["state"], field=f"{field}.state", allowed=ATTEMPT_STATE_VALUES)
    assert state is not None
    terminal_outcome = _closed_enum(
        value["terminal_outcome"],
        field=f"{field}.terminal_outcome",
        allowed=TERMINAL_OUTCOME_VALUES,
    )
    assert terminal_outcome is not None
    followup_started_at = _utc_timestamp(value["followup_started_at_utc"], field=f"{field}.followup_started_at_utc")
    if followup_started_at is None:
        _fail(f"{field}.followup_started_at_utc", "required")
    dispatched_at = _utc_timestamp(value["dispatched_at_utc"], field=f"{field}.dispatched_at_utc")
    # ``dispatched_at_utc`` is null exactly for outcomes that never reached the
    # wire; a dispatched attempt must carry its dispatch time.
    if (terminal_outcome in _NEVER_DISPATCHED) != (dispatched_at is None):
        _fail(f"{field}.dispatched_at_utc", "must be null iff terminal_outcome never dispatched")
    account_label = _bounded_text(value["account_label"], field=f"{field}.account_label", max_length=128)
    account_hash = _bounded_id(value["account_hash"], field=f"{field}.account_hash")
    model = _bounded_text(value["model"], field=f"{field}.model", max_length=128)
    is_follow_up = _bool(value["is_follow_up"], field=f"{field}.is_follow_up")
    turn_state_stages = _turn_state_stages(
        value.get("turn_state_stages"),
        field=f"{field}.turn_state_stages",
    )
    upstream_request_id = _bounded_id(value["upstream_request_id"], field=f"{field}.upstream_request_id")
    upstream_request_id_source_raw = value["upstream_request_id_source"]
    upstream_request_id_source = _closed_enum(
        upstream_request_id_source_raw,
        field=f"{field}.upstream_request_id_source",
        allowed=UPSTREAM_REQUEST_ID_SOURCE_VALUES,
    )
    if (upstream_request_id is None) != (upstream_request_id_source is None):
        _fail(f"{field}.upstream_request_id_source", "must be null iff upstream_request_id is null")
    provider_response_id = _bounded_id(value["provider_response_id"], field=f"{field}.provider_response_id")
    native_terminal_observed_at = _utc_timestamp(
        value["native_terminal_observed_at_utc"],
        field=f"{field}.native_terminal_observed_at_utc",
    )
    if native_terminal_observed_at is not None and dispatched_at is None:
        _fail(
            f"{field}.native_terminal_observed_at_utc",
            "cannot precede dispatch",
        )
    input_tokens = _usage(value["input_tokens"], field=f"{field}.input_tokens")
    cached_tokens = _usage(value["cached_tokens"], field=f"{field}.cached_tokens")
    provider_diagnostic = _closed_enum(
        value["provider_diagnostic"],
        field=f"{field}.provider_diagnostic",
        allowed=PROVIDER_DIAGNOSTIC_VALUES,
    )
    comparison = _comparison(value["comparison"])
    promotion_ticket = value["promotion_ticket"]
    if promotion_ticket is not None and (
        not isinstance(promotion_ticket, str) or not _PROMOTION_TICKET_RE.match(promotion_ticket)
    ):
        _fail(f"{field}.promotion_ticket", "expected bounded opaque ticket")
    return {
        "ordinal": ordinal,
        "litellm_call_id": attempt_call_id,
        "retry_parent": _attempt_reference(value["retry_parent"], field=f"{field}.retry_parent"),
        "state": state,
        "terminal_outcome": terminal_outcome,
        "followup_started_at_utc": followup_started_at,
        "dispatched_at_utc": dispatched_at,
        "account_label": account_label,
        "account_hash": account_hash,
        "model": model,
        "is_follow_up": is_follow_up,
        "turn_state_stages": turn_state_stages,
        "upstream_request_id": upstream_request_id,
        "upstream_request_id_source": upstream_request_id_source,
        "provider_response_id": provider_response_id,
        "native_terminal_observed_at_utc": native_terminal_observed_at,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "provider_diagnostic": provider_diagnostic,
        "comparison": comparison,
        "promotion_ticket": promotion_ticket,
    }


_NEVER_DISPATCHED = frozenset({"synthetic", "pre_send_aborted"})


def validate_codex_prompt_cache_v1_for_write(value: Any, *, call_id: str) -> dict[str, Any] | None:
    """Validate an incoming namespace against the frozen v1 contract.

    Returns ``None`` when ``value`` is ``None`` (no namespace on this record).
    Raises :class:`CodexPromptCacheWriteError` for anything else that is not a
    complete, closed, well-formed v1 namespace.
    """
    if value is None:
        return None
    _exact_keys(
        value,
        field=CODEX_PROMPT_CACHE_METADATA_KEY,
        keys=_NAMESPACE_KEYS,
        required=_NAMESPACE_KEYS - {"conflicts"},
    )
    assert isinstance(value, Mapping)
    version = _exact_int(value["version"], field="codex_prompt_cache_v1.version")
    if version != CODEX_PROMPT_CACHE_SUPPORTED_VERSION:
        _fail("codex_prompt_cache_v1.version", "unsupported (expected 1)")
    logical_request_id = _bounded_id(value["logical_request_id"], field="codex_prompt_cache_v1.logical_request_id")
    if logical_request_id is None:
        _fail("codex_prompt_cache_v1.logical_request_id", "required")
    followup_started_at = _utc_timestamp(
        value["followup_started_at_utc"],
        field="codex_prompt_cache_v1.followup_started_at_utc",
    )
    if followup_started_at is None:
        _fail("codex_prompt_cache_v1.followup_started_at_utc", "required")
    canonical_session_id = _bounded_id(
        value["canonical_session_id"], field="codex_prompt_cache_v1.canonical_session_id"
    )
    environment = _bounded_text(value["environment"], field="codex_prompt_cache_v1.environment", max_length=64)
    predecessor = _attempt_reference(value["predecessor"], field="codex_prompt_cache_v1.predecessor")
    raw_attempts = value["attempts"]
    if not isinstance(raw_attempts, Mapping) or not raw_attempts:
        _fail("codex_prompt_cache_v1.attempts", "expected non-empty object")
    assert isinstance(raw_attempts, Mapping)
    attempts: dict[str, dict[str, Any]] = {}
    for raw_key, raw_attempt in raw_attempts.items():
        if not isinstance(raw_key, str) or not _ORDINAL_KEY_RE.match(raw_key):
            _fail("codex_prompt_cache_v1.attempts", "expected positive integer string keys")
        ordinal = int(raw_key)
        attempts[raw_key] = _attempt(raw_attempt, ordinal=ordinal, call_id=call_id)
    raw_conflicts = value.get("conflicts")
    conflicts: dict[str, bool] = {}
    if raw_conflicts is not None:
        if not isinstance(raw_conflicts, Mapping):
            _fail("codex_prompt_cache_v1.conflicts", "expected object")
        assert isinstance(raw_conflicts, Mapping)
        for raw_key, raw_flag in raw_conflicts.items():
            if not isinstance(raw_key, str) or not _ORDINAL_KEY_RE.match(raw_key):
                _fail("codex_prompt_cache_v1.conflicts", "expected positive integer string keys")
            conflicts[raw_key] = _bool(raw_flag, field=f"conflicts[{raw_key}]")
    # The producer never writes ``conflicts``; if a caller supplies one it may
    # only describe ordinals it also carries, so the merge can never be fed a
    # flag for an ordinal with no payload on either side.
    if conflicts and not set(conflicts).issubset(attempts):
        _fail("codex_prompt_cache_v1.conflicts", "may only reference supplied ordinals")
    return {
        "version": version,
        "logical_request_id": logical_request_id,
        "followup_started_at_utc": followup_started_at,
        "canonical_session_id": canonical_session_id,
        "environment": environment,
        "predecessor": predecessor,
        "attempts": attempts,
        "conflicts": conflicts,
    }


def _namespace_without_process_token(namespace: Mapping[str, Any]) -> Mapping[str, Any]:
    """Drop the in-process seal token. It is not a durable attempt field."""

    attempts = namespace.get("attempts")
    if not isinstance(attempts, Mapping):
        return namespace
    if not any(isinstance(entry, dict) and "_pc16_attempt_token" in entry for entry in attempts.values()):
        return namespace
    cleaned: dict[str, Any] = {}
    for key, entry in attempts.items():
        if isinstance(entry, dict) and "_pc16_attempt_token" in entry:
            cleaned[key] = {field: value for field, value in entry.items() if field != "_pc16_attempt_token"}
        else:
            cleaned[key] = entry
    return {**namespace, "attempts": cleaned}


def sanitized_codex_prompt_cache_metadata(record: dict[str, Any]) -> Any:
    """Return record metadata with a malformed D1 namespace removed.

    Ordinary persistence continues with every other metadata key intact. The
    input record is never mutated: a valid or absent namespace returns the
    original mapping, and a malformed one returns a copy that differs only by
    the removed key. The attempt's ``litellm_call_id`` must match the owning
    row's ``litellm_call_id``, which is why the whole record is taken.
    The process-local seal token is removed before validation so it is not
    stored and does not reject the namespace.
    """
    metadata = record.get("metadata")
    if not isinstance(metadata, Mapping):
        return metadata
    namespace = metadata.get(CODEX_PROMPT_CACHE_METADATA_KEY)
    if namespace is None:
        return metadata
    call_id = record.get("litellm_call_id")
    if not isinstance(call_id, str):
        # A row without a string call id cannot own a sealed attempt.
        return {k: v for k, v in metadata.items() if k != CODEX_PROMPT_CACHE_METADATA_KEY}
    checked: Any = namespace
    if isinstance(namespace, Mapping):
        checked = _namespace_without_process_token(namespace)
    try:
        validate_codex_prompt_cache_v1_for_write(checked, call_id=call_id)
    except CodexPromptCacheWriteError:
        return {k: v for k, v in metadata.items() if k != CODEX_PROMPT_CACHE_METADATA_KEY}
    if checked is namespace:
        return metadata
    return {**metadata, CODEX_PROMPT_CACHE_METADATA_KEY: checked}


def extract_codex_prompt_cache_receipts(
    namespaces_by_call_id: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Project in-transaction final readback into postcommit receipts.

    A receipt exists only for an unconflicted, sealed, completed attempt that
    carries a promotion ticket. The caller runs the readback inside the primary
    transaction after all same-batch merges, so a contradiction introduced by a
    later row in the same batch suppresses the receipt before the commit.
    """
    receipts: list[dict[str, Any]] = []
    seen: set = set()
    for call_id, namespace in namespaces_by_call_id.items():
        if not isinstance(namespace, Mapping):
            continue
        conflicts = namespace.get("conflicts")
        conflict_keys = (
            {key for key, flag in conflicts.items() if flag is True} if isinstance(conflicts, Mapping) else set()
        )
        for raw_key, attempt in (namespace.get("attempts") or {}).items():
            if not isinstance(attempt, Mapping):
                continue
            if raw_key in conflict_keys:
                continue
            if attempt.get("state") != "sealed" or attempt.get("terminal_outcome") != "completed":
                continue
            ticket = attempt.get("promotion_ticket")
            if not isinstance(ticket, str) or not ticket:
                continue
            receipt_key = (call_id, raw_key)
            if receipt_key in seen:
                continue
            seen.add(receipt_key)
            receipts.append(
                {
                    "litellm_call_id": call_id,
                    "ordinal": attempt.get("ordinal"),
                    "promotion_ticket": ticket,
                }
            )
    return receipts
