"""Trusted consecutive-request comparison for PC16 cache evidence.

Digests are comparable only inside one deployment. This module does not call
providers and does not decide whether a first follow-up is a cache miss.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from typing import Any, Optional

_DIGEST_DOMAIN = "aawm-pc16-cache-comparison-v1"
_KEY_DOMAIN = b"aawm-pc16-cache-comparison-v1"
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_TEN_MINUTE_CONVENTION_SECONDS = 600

# provider_account_hash is an unkeyed SHA-256 of the selected credential, not
# an HMAC under a proxy secret. Fall back to the deployment salt or master key
# when present so consecutive processes agree, and never use the raw text.
_SECRET_ENV_NAMES = ("LITELLM_SALT_KEY", "LITELLM_MASTER_KEY")

_REJECTED_DISPATCH_KINDS = frozenset(
    {
        "retry",
        "retries",
        "fallback",
        "fallbacks",
        "parallel",
        "parallel_branch",
        "parallel-branch",
        "branch",
        "reservation",
        "reserved",
        "unsent",
    }
)

_SCOPE_FIELDS = (
    "principal_digest",
    "environment",
    "session_digest",
    "provider",
    "model",
    "account_scope_digest",
)

_FIELD_SOURCES = (
    ("instructions", "instruction_digest"),
    ("tools", "tools_digest"),
    ("cache_key", "cache_key_digest"),
    ("session_headers", "session_headers_digest"),
    ("settings", "settings_digest"),
    ("retention", "retention_digest"),
    ("provider", "provider"),
    ("account", "account_scope_digest"),
    ("model", "model"),
)

_SECRET_KEY = re.compile(
    r"authorization|api[-_]?key|bearer|token|secret|password|cookie|"
    r"user(?:[-_]?label|-?id)?|e-?mail",
    re.IGNORECASE,
)

_hmac_key_cache: Optional[bytes] = None
_hmac_key_pid: Optional[int] = None
_registry_lock = threading.Lock()
# In-process only. A restart leaves this empty, which is missing_baseline,
# not a match. Record builds do not write it.
_PREDECESSOR_REGISTRY: dict[tuple[str, ...], dict[str, Any]] = {}


def _deployment_secret() -> Optional[bytes]:
    for name in _SECRET_ENV_NAMES:
        value = os.environ.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip().encode("utf-8")
    return None


def _hmac_key() -> bytes:
    global _hmac_key_cache, _hmac_key_pid

    pid = os.getpid()
    if _hmac_key_cache is not None and _hmac_key_pid == pid:
        return _hmac_key_cache
    secret = _deployment_secret()
    if secret is None:
        key = secrets.token_bytes(32)
    else:
        key = hmac.new(_KEY_DOMAIN, secret, hashlib.sha256).digest()
    _hmac_key_cache = key
    _hmac_key_pid = pid
    return key


def digest_pc16_text(value: str, *, scope: str) -> str:
    """Return a scoped HMAC-SHA256 hex digest. Never the raw value."""

    if not isinstance(value, str):
        raise TypeError("pc16 digest value must be a string")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("pc16 digest scope must be a non-empty string")
    payload = "\0".join((_DIGEST_DOMAIN, scope.strip(), value)).encode("utf-8")
    return hmac.new(_hmac_key(), payload, hashlib.sha256).hexdigest()


def _is_hex_digest(value: Any) -> bool:
    return isinstance(value, str) and _HEX_DIGEST.fullmatch(value) is not None


def _plain_text(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 1
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes"}
    return False


def _as_epoch(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    timestamp = getattr(value, "timestamp", None)
    if callable(timestamp):
        try:
            return float(timestamp())
        except (TypeError, ValueError, OSError):
            return None
    return None


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if isinstance(key, str) and _SECRET_KEY.search(key):
                continue
            redacted[key] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _digest_structured(value: Any, *, scope: str) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        if _is_hex_digest(value.strip()):
            return value.strip()
        return digest_pc16_text(value, scope=scope)
    redacted = _redact(value)
    if redacted in ({}, []):
        return None
    return digest_pc16_text(_canonical(redacted), scope=scope)


def _first_digest(
    parts: dict,
    *,
    scope: str,
    digest_keys: tuple[str, ...],
    raw_keys: tuple[str, ...],
) -> Optional[str]:
    for key in digest_keys:
        if key not in parts:
            continue
        digested = _digest_structured(parts.get(key), scope=scope)
        if digested is not None:
            return digested
    for key in raw_keys:
        if key not in parts:
            continue
        value = parts.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            if not value.strip():
                continue
            return digest_pc16_text(value, scope=scope)
        redacted = _redact(value)
        if redacted in ({}, []):
            continue
        return digest_pc16_text(_canonical(redacted), scope=scope)
    return None


def _fingerprint(
    parts: dict,
    *,
    scope: str,
    keys: tuple[str, ...],
    required: bool,
) -> Optional[list]:
    for key in keys:
        if key not in parts:
            continue
        value = parts.get(key)
        if value is None:
            return [] if required else None
        items = value if isinstance(value, list) else [value]
        digested = []
        for item in items:
            if isinstance(item, str):
                if not item.strip():
                    continue
                # message_fingerprint may already be hex; any other string is raw.
                if key.endswith("fingerprint") and _is_hex_digest(item.strip()):
                    digested.append(item.strip())
                else:
                    digested.append(digest_pc16_text(item, scope=scope))
                continue
            redacted = _redact(item)
            digested.append(digest_pc16_text(_canonical(redacted), scope=scope))
        return digested
    return [] if required else None


def bound_pc16_request(parts: dict) -> dict:
    """Copy non-secret attempt fields and digest raw strings before storage."""

    if not isinstance(parts, dict):
        raise TypeError("pc16 bounded request requires a dict")
    attempt_id = parts.get("attempt_id")
    if attempt_id is not None and not isinstance(attempt_id, str):
        attempt_id = str(attempt_id)
    bounded = {
        "attempt_id": attempt_id,
        "accepted": _as_bool(parts.get("accepted")),
        "principal_digest": _first_digest(
            parts,
            scope="principal",
            digest_keys=("principal_digest",),
            raw_keys=("principal", "authenticated_principal"),
        ),
        "dispatch_kind": _plain_text(parts.get("dispatch_kind")),
        "terminal_outcome": _plain_text(parts.get("terminal_outcome")),
        "provider": _plain_text(parts.get("provider")),
        "model": _plain_text(parts.get("model")),
        "account_scope_digest": _first_digest(
            parts,
            scope="account",
            digest_keys=("account_scope_digest",),
            raw_keys=("account_scope", "account"),
        ),
        "environment": _plain_text(parts.get("environment")),
        "session_digest": _first_digest(
            parts,
            scope="session",
            digest_keys=("session_digest",),
            raw_keys=("session", "session_id"),
        ),
        "instruction_digest": _first_digest(
            parts,
            scope="instructions",
            digest_keys=("instruction_digest",),
            raw_keys=("instructions", "instruction"),
        ),
        "tools_digest": _first_digest(
            parts,
            scope="tools",
            digest_keys=("tools_digest",),
            raw_keys=("tools", "tool_schemas", "tool_schema", "tools_schema"),
        ),
        "cache_key_digest": _first_digest(
            parts,
            scope="cache_key",
            digest_keys=("cache_key_digest",),
            raw_keys=("cache_key", "prompt_cache_key"),
        ),
        "session_headers_digest": _first_digest(
            parts,
            scope="session_headers",
            digest_keys=("session_headers_digest",),
            raw_keys=("session_headers",),
        ),
        "settings_digest": _first_digest(
            parts,
            scope="settings",
            digest_keys=("settings_digest",),
            raw_keys=("settings",),
        ),
        "retention_digest": _first_digest(
            parts,
            scope="retention",
            digest_keys=("retention_digest",),
            raw_keys=("retention",),
        ),
        "message_fingerprint": _fingerprint(
            parts,
            scope="message",
            keys=("messages", "message_fingerprint"),
            required=True,
        ),
        "completed_at": _as_epoch(parts.get("completed_at")),
        "compaction": _as_bool(parts.get("compaction"))
        or _plain_text(parts.get("dispatch_kind")) == "compaction",
        "ingress_fingerprint": _fingerprint(
            parts,
            scope="ingress",
            keys=("ingress_fingerprint", "ingress"),
            required=False,
        ),
        "outbound_fingerprint": _fingerprint(
            parts,
            scope="outbound",
            keys=("outbound_fingerprint", "outbound"),
            required=False,
        ),
    }
    if "retention_expired" in parts:
        bounded["retention_expired"] = parts.get("retention_expired") is True
    return bounded


def _scope_token(attempt: dict, key: str) -> Optional[str]:
    value = attempt.get(key)
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _same_scope(left: dict, right: dict) -> bool:
    for key in _SCOPE_FIELDS:
        token = _scope_token(left, key)
        if token is None or token != _scope_token(right, key):
            return False
    return True


def _is_compaction(attempt: dict) -> bool:
    if attempt.get("compaction") is True:
        return True
    return _plain_text(attempt.get("dispatch_kind")) == "compaction"


def _is_content_predecessor(attempt: dict) -> bool:
    if attempt.get("accepted") is not True:
        return False
    outcome = _plain_text(attempt.get("terminal_outcome"))
    if outcome is None or outcome.casefold() != "completed":
        return False
    kind = _plain_text(attempt.get("dispatch_kind")) or "primary"
    if kind.casefold() in _REJECTED_DISPATCH_KINDS:
        return False
    return True


def select_pc16_predecessor(
    attempts: list[dict], current_attempt_id: str
) -> dict | None:
    """Return the nearest accepted completed primary in the same scope.

    Retries, fallbacks, parallel branches, reservations, and non-completed
    attempts are skipped. A nearer scope change or compaction stops the walk
    so an older primary is not a false match. Expired retention is skipped
    and matches only when another candidate remains.
    """

    if not isinstance(attempts, list):
        return None
    current_index = None
    for index, attempt in enumerate(attempts):
        if isinstance(attempt, dict) and attempt.get("attempt_id") == current_attempt_id:
            current_index = index
    if current_index is None:
        return None
    current = attempts[current_index]
    if not isinstance(current, dict) or _is_compaction(current):
        return None
    for attempt in reversed(attempts[:current_index]):
        if not isinstance(attempt, dict):
            continue
        if _is_compaction(attempt):
            return None
        if not _is_content_predecessor(attempt):
            continue
        if attempt.get("retention_expired") is True:
            continue
        if not _same_scope(attempt, current):
            return None
        return attempt
    return None


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _classify_field(current_value: Any, prior_value: Any) -> str:
    current_present = _present(current_value)
    prior_present = _present(prior_value)
    if not current_present and not prior_present:
        return "missing"
    if current_present and not prior_present:
        return "new"
    if prior_present and not current_present:
        return "missing"
    if current_value == prior_value:
        return "equal"
    return "changed"


def _field_map(current: dict, predecessor: dict) -> dict:
    return {
        name: _classify_field(current.get(source), predecessor.get(source))
        for name, source in _FIELD_SOURCES
    }


def _empty_fields() -> dict:
    return {name: None for name, _source in _FIELD_SOURCES}


def _sequence_mismatch(left: list, right: list) -> Optional[int]:
    overlap = min(len(left), len(right))
    for index in range(overlap):
        if left[index] != right[index]:
            return index
    if len(left) != len(right):
        return overlap
    return None


def _prefix_comparison(prior: list, current: list) -> tuple[bool, Optional[int], int]:
    # Two empty fingerprints are not an append-only prefix match.
    if len(prior) == 0 and len(current) == 0:
        return False, None, 0
    mismatch = _sequence_mismatch(prior, current)
    if mismatch is None or (mismatch == len(prior) and len(current) >= len(prior)):
        return True, None, len(prior)
    return False, mismatch, mismatch


def _message_comparison(current: dict, predecessor: dict) -> tuple[Any, Any, Any]:
    prior = predecessor.get("message_fingerprint")
    current_messages = current.get("message_fingerprint")
    if not isinstance(prior, list) or not isinstance(current_messages, list):
        return None, None, None
    return _prefix_comparison(prior, current_messages)


def _ingress_outbound(current: dict) -> Optional[dict]:
    ingress = current.get("ingress_fingerprint")
    outbound = current.get("outbound_fingerprint")
    if not isinstance(ingress, list) or not isinstance(outbound, list):
        return None
    mismatch = _sequence_mismatch(ingress, outbound)
    if mismatch is None:
        return {"relation": "identical", "first_changed_position": None}
    return {"relation": "changed", "first_changed_position": mismatch}


def _provider_reported_cause(current: Any) -> Optional[str]:
    if not isinstance(current, dict):
        return None
    cause = current.get("provider_reported_cause")
    if isinstance(cause, str) and cause.strip():
        return cause.strip()
    return None


def _status_differs(status: Any) -> bool:
    return status in {"changed", "new"}


def _observed_difference(
    fields: dict,
    *,
    append_only: Any,
    first_changed_position: Any,
) -> Optional[str]:
    if any(_status_differs(fields.get(name)) for name in ("provider", "account", "model")):
        return "identity_changed"
    prefix_changed = append_only is False or first_changed_position is not None
    if prefix_changed or _status_differs(fields.get("instructions")):
        return "prefix_changed"
    if any(_status_differs(fields.get(name)) for name in ("tools", "cache_key")):
        return "tool_or_key_changed"
    if any(
        _status_differs(fields.get(name))
        for name in ("settings", "session_headers", "retention")
    ):
        return "settings_changed"
    return None


def _gap_seconds(current: dict, predecessor: dict) -> Optional[float]:
    current_at = current.get("completed_at")
    prior_at = predecessor.get("completed_at")
    if isinstance(current_at, bool) or isinstance(prior_at, bool):
        return None
    if isinstance(current_at, (int, float)) and isinstance(prior_at, (int, float)):
        return float(current_at) - float(prior_at)
    return None


def _unavailable(reason: str, *, cause: Optional[str]) -> dict:
    return {
        "availability": "unavailable",
        "reason": reason,
        "predecessor_attempt_id": None,
        "matched_prior_length": None,
        "append_only": None,
        "first_changed_position": None,
        "gap_seconds": None,
        "fields": _empty_fields(),
        "ingress_outbound": None,
        "provider_reported_cause": cause,
        "observed_difference": None,
        "backend_placement": "unknown",
        "ten_minute_convention_seconds": _TEN_MINUTE_CONVENTION_SECONDS,
    }


def _unavailability_reason(
    *,
    scope_ok: bool,
    predecessor: Any,
    nearer_rejected_reason: Optional[str],
    current: dict,
) -> Optional[str]:
    if isinstance(current, dict) and _is_compaction(current):
        return "compaction_boundary"
    if isinstance(predecessor, dict) and _is_compaction(predecessor):
        return "compaction_boundary"
    if scope_ok and isinstance(predecessor, dict):
        return None
    if isinstance(nearer_rejected_reason, str) and nearer_rejected_reason.strip():
        return nearer_rejected_reason.strip()
    if not scope_ok:
        return "scope_mismatch"
    return "missing_baseline"


def build_pc16_comparison(
    *,
    current: dict,
    predecessor: dict | None,
    scope_ok: bool = True,
    nearer_rejected_reason: str | None = None,
    diagnostic_error: str | None = None,
) -> dict:
    """Compare one bounded attempt with an optional trusted predecessor.

    Provider-reported causes are copied through and are not observed
    differences. A gap is recorded in seconds; the ten-minute value is only
    the comparison convention.
    """

    if diagnostic_error is not None:
        return _unavailable(
            "diagnostic_failure",
            cause=_provider_reported_cause(current),
        )
    if not isinstance(current, dict):
        return _unavailable("diagnostic_failure", cause=None)
    reason = _unavailability_reason(
        scope_ok=scope_ok,
        predecessor=predecessor,
        nearer_rejected_reason=nearer_rejected_reason,
        current=current,
    )
    cause = _provider_reported_cause(current)
    if reason is not None or not isinstance(predecessor, dict):
        return _unavailable(reason or "missing_baseline", cause=cause)

    append_only, first_changed_position, matched_prior_length = _message_comparison(
        current, predecessor
    )
    fields = _field_map(current, predecessor)
    return {
        "availability": "available",
        "reason": None,
        "predecessor_attempt_id": predecessor.get("attempt_id"),
        "matched_prior_length": matched_prior_length,
        "append_only": append_only,
        "first_changed_position": first_changed_position,
        "gap_seconds": _gap_seconds(current, predecessor),
        "fields": fields,
        "ingress_outbound": _ingress_outbound(current),
        "provider_reported_cause": cause,
        "observed_difference": _observed_difference(
            fields,
            append_only=append_only,
            first_changed_position=first_changed_position,
        ),
        "backend_placement": "unknown",
        "ten_minute_convention_seconds": _TEN_MINUTE_CONVENTION_SECONDS,
    }


def _registry_key(attempt: dict) -> Optional[tuple[str, ...]]:
    tokens = []
    for key in _SCOPE_FIELDS:
        token = _scope_token(attempt, key)
        if token is None:
            return None
        tokens.append(token)
    return tuple(tokens)


def _epoch_from_record(value: Any) -> Optional[float]:
    epoch = _as_epoch(value)
    if epoch is not None:
        return epoch
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        return float(parsed.timestamp())
    except (TypeError, ValueError, OSError):
        return None


def clear_pc16_predecessor_registry() -> None:
    """Drop in-process predecessors. Tests use this to isolate registry state."""

    with _registry_lock:
        _PREDECESSOR_REGISTRY.clear()


def lookup_pc16_registered_predecessor(
    attempt: dict,
) -> tuple[Optional[dict], Optional[str]]:
    """Read a durable predecessor. Does not register the current attempt."""

    if not isinstance(attempt, dict):
        return None, None
    key = _registry_key(attempt)
    if key is None:
        return None, None
    with _registry_lock:
        state = _PREDECESSOR_REGISTRY.get(key)
        if not isinstance(state, dict):
            return None, None
        if state.get("compaction_boundary") is True:
            return None, "compaction_boundary"
        predecessor = state.get("predecessor")
        if not isinstance(predecessor, dict):
            return None, None
        return copy.deepcopy(predecessor), None


def _evidence_mapping(record: dict) -> Optional[dict]:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = record
    evidence = metadata.get("pc16_cache_evidence_v1")
    if isinstance(evidence, dict):
        return evidence
    return None


def _acceptance_candidate(record: dict) -> Optional[dict]:
    evidence = _evidence_mapping(record)
    if evidence is None:
        return None
    if evidence.get("terminal_outcome") != "completed":
        return None
    if evidence.get("dispatch_kind") != "primary":
        return None
    if evidence.get("mirrored_observation") is True:
        return None
    bounded = evidence.get("bounded_attempt")
    if not isinstance(bounded, dict):
        return None
    if bounded.get("final_wire") is not True:
        return None
    if bounded.get("accepted") is not True:
        return None
    fingerprints = bounded.get("message_fingerprint")
    if not isinstance(fingerprints, list) or len(fingerprints) == 0:
        return None
    if _registry_key(bounded) is None:
        return None
    kind = _plain_text(bounded.get("dispatch_kind")) or "primary"
    if kind.casefold() in _REJECTED_DISPATCH_KINDS:
        return None
    candidate = copy.deepcopy(bounded)
    completed_at = _epoch_from_record(record.get("end_time"))
    if completed_at is None:
        completed_at = _epoch_from_record(record.get("start_time"))
    if completed_at is None:
        completed_at = _epoch_from_record(candidate.get("completed_at"))
    candidate["completed_at"] = completed_at
    return candidate


def record_pc16_durable_acceptance(records: list) -> None:
    """Store predecessors only after a completed durable write.

    Retries, fallbacks, parallel branches, reservations, failed, cancelled,
    unsent, and compaction do not replace a good predecessor. Compaction
    arms a boundary so the next request cannot match across it. Callers
    must invoke this only after persist has succeeded.
    """

    if not isinstance(records, list):
        return
    with _registry_lock:
        for record in records:
            if not isinstance(record, dict):
                continue
            candidate = _acceptance_candidate(record)
            if candidate is None:
                continue
            key = _registry_key(candidate)
            if key is None:
                continue
            state = _PREDECESSOR_REGISTRY.get(key)
            if not isinstance(state, dict):
                state = {"predecessor": None, "compaction_boundary": False}
            if _is_compaction(candidate):
                state["compaction_boundary"] = True
                _PREDECESSOR_REGISTRY[key] = state
                continue
            if not _is_content_predecessor(candidate):
                continue
            state["predecessor"] = candidate
            state["compaction_boundary"] = False
            _PREDECESSOR_REGISTRY[key] = state
