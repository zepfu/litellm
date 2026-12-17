"""Trusted consecutive-request comparison for PC16 cache evidence.

Digests are comparable only inside one deployment. This module does not call
providers and does not decide whether a first follow-up is a cache miss.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import threading
from datetime import UTC, datetime
from typing import Any

_DIGEST_DOMAIN = "aawm-pc16-cache-comparison-v1"
_KEY_DOMAIN = b"aawm-pc16-cache-comparison-v1"
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_TEN_MINUTE_CONVENTION_SECONDS = 600
# Ingress and outbound digests of the same field share this domain so identical
# bodies compare equal. A longer fingerprint is not a prefix match.
_WIRE_BODY_SCOPE = "wire-body"
_FINGERPRINT_RETAINED_BOUND = 40
_COMPARISON_EXCEEDED_BOUND = "comparison_exceeded_bound"
# Newest eligible attempts kept per session chain, plus the compaction
# boundary that still gates them. This is not the 600-second gap convention.
_PREDECESSOR_CHAIN_BOUND = 32
# Distinct session keys retained in-process. Eviction uses acceptance
# sequence, not a clock and not the ten-minute comparison convention.
_PREDECESSOR_REGISTRY_KEY_BOUND = 128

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

_SESSION_FIELDS = (
    "principal_digest",
    "environment",
    "session_digest",
)
_ROUTE_FIELDS = (
    "provider",
    "model",
    "account_scope_digest",
)
_SCOPE_FIELDS = _SESSION_FIELDS + _ROUTE_FIELDS
_FINGERPRINT_LIST_KEYS = (
    "message_fingerprint",
    "ingress_fingerprint",
    "outbound_fingerprint",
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

_hmac_key_cache: bytes | None = None
_hmac_key_pid: int | None = None
_hmac_key_lock = threading.Lock()
_registry_lock = threading.Lock()
_registry_seq = 0
# In-process only. Keyed by principal, environment, and session — not by
# route — so a scope switch stays visible when the old route returns.
# A restart leaves this empty, which is missing_baseline, not a match.
# Record builds do not write it.
_PREDECESSOR_REGISTRY: dict[tuple[str, ...], list[dict[str, Any]]] = {}


def _deployment_secret() -> bytes | None:
    for name in _SECRET_ENV_NAMES:
        value = os.environ.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip().encode("utf-8")
    return None


def _hmac_key() -> bytes:
    global _hmac_key_cache, _hmac_key_pid

    pid = os.getpid()
    cached = _hmac_key_cache
    if cached is not None and _hmac_key_pid == pid:
        return cached
    # The cache fill, including the random fallback, is one critical section.
    # Two first callers must share that key instead of each minting one.
    with _hmac_key_lock:
        pid = os.getpid()
        cached = _hmac_key_cache
        if cached is not None and _hmac_key_pid == pid:
            return cached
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
    payload = "\0".join((_DIGEST_DOMAIN, scope.strip(), value)).encode("utf-8")  # noqa: FLY002
    return hmac.new(_hmac_key(), payload, hashlib.sha256).hexdigest()


def _is_hex_digest(value: Any) -> bool:
    return isinstance(value, str) and _HEX_DIGEST.fullmatch(value) is not None


def _plain_text(value: Any) -> str | None:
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


def _as_epoch(value: Any) -> float | None:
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


def _digest_structured(value: Any, *, scope: str) -> str | None:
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
) -> str | None:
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
) -> list | None:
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


def _fingerprint_over_bound(value: Any) -> bool:
    return isinstance(value, list) and len(value) > _FINGERPRINT_RETAINED_BOUND


def bound_pc16_request(parts: dict) -> dict:
    """Copy non-secret attempt fields and digest raw strings before storage."""

    if not isinstance(parts, dict):
        raise TypeError("pc16 bounded request requires a dict")
    attempt_id = parts.get("attempt_id")
    if attempt_id is not None and not isinstance(attempt_id, str):
        attempt_id = str(attempt_id)
    message_fingerprint = _fingerprint(
        parts,
        scope="message",
        keys=("messages", "message_fingerprint"),
        required=True,
    )
    # Same private domain for both sides. Different domains made identical
    # bodies look changed.
    ingress_fingerprint = _fingerprint(
        parts,
        scope=_WIRE_BODY_SCOPE,
        keys=("ingress_fingerprint", "ingress"),
        required=False,
    )
    outbound_fingerprint = _fingerprint(
        parts,
        scope=_WIRE_BODY_SCOPE,
        keys=("outbound_fingerprint", "outbound"),
        required=False,
    )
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
        "message_fingerprint": message_fingerprint,
        "started_at": _as_epoch(parts.get("started_at")),
        "completed_at": _as_epoch(parts.get("completed_at")),
        "compaction": _as_bool(parts.get("compaction")) or _plain_text(parts.get("dispatch_kind")) == "compaction",
        "ingress_fingerprint": ingress_fingerprint,
        "outbound_fingerprint": outbound_fingerprint,
    }
    if any(_fingerprint_over_bound(bounded.get(key)) for key in _FINGERPRINT_LIST_KEYS):
        bounded["fingerprint_exceeded_bound"] = True
    if parts.get("proxy_response_cache") is True:
        bounded["proxy_response_cache"] = True
    if "retention_expired" in parts:
        bounded["retention_expired"] = parts.get("retention_expired") is True
    return bounded


def _scope_token(attempt: dict, key: str) -> str | None:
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


def _route_difference(left: dict, right: dict) -> str:
    """Return same, different, or unknown for provider, model, and account."""

    for key in _ROUTE_FIELDS:
        left_token = _scope_token(left, key)
        right_token = _scope_token(right, key)
        if left_token is None or right_token is None:
            return "unknown"
        if left_token != right_token:
            return "different"
    return "same"


def derive_pc16_session_relation(current: dict, priors: list[dict]) -> tuple[str, float | None]:
    """Relation from durable evidence. Comparison reasons are not proof.

    ``missing_baseline`` is not the same session. ``scope_mismatch`` is not
    a different session. This does not return ``new_session``. An empty
    registry after restart or eviction is ``unknown``, not a new session.
    600 seconds is only this comparison convention.
    """

    if not isinstance(current, dict):
        return "unknown", None
    if _scope_token(current, "principal_digest") is None or _scope_token(current, "session_digest") is None:
        return "unknown", None
    durable = [item for item in priors if isinstance(item, dict)]
    if not durable:
        # An empty in-process registry is not a proven first session.
        # Restart and eviction look the same.
        return "unknown", None
    nearest = durable[-1]
    if _scope_token(nearest, "principal_digest") != _scope_token(current, "principal_digest") or _scope_token(
        nearest, "session_digest"
    ) != _scope_token(current, "session_digest"):
        return "unknown", None
    difference = _route_difference(current, nearest)
    if difference == "unknown":
        return "unknown", None
    if difference == "different":
        return "scope_change", None
    gap = _gap_seconds(current, nearest)
    if gap is not None and gap > _TEN_MINUTE_CONVENTION_SECONDS:
        return "idle_gap", gap
    return "same_session", gap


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
    # Completion is not invented from start time. Without it the attempt stays
    # incomplete and is not a warm content predecessor.
    if _as_epoch(attempt.get("completed_at")) is None:
        return False
    kind = _plain_text(attempt.get("dispatch_kind")) or "primary"
    return kind.casefold() not in _REJECTED_DISPATCH_KINDS


def select_pc16_predecessor(attempts: list[dict], current_attempt_id: str) -> dict | None:
    """Return the nearest accepted completed primary in the same scope.

    Retries, fallbacks, parallel branches, reservations, and non-completed
    attempts are skipped. A nearer scope change, compaction, or expired
    retention stops the walk so an older primary is not a false match.
    The ten-minute gap convention is not retention expiry.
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
            return None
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
        return "removed"
    if current_value == prior_value:
        return "equal"
    return "changed"


def _field_map(current: dict, predecessor: dict) -> dict:
    return {name: _classify_field(current.get(source), predecessor.get(source)) for name, source in _FIELD_SOURCES}


def _empty_fields() -> dict:
    return {name: None for name, _source in _FIELD_SOURCES}


def _sequence_mismatch(left: list, right: list) -> int | None:
    overlap = min(len(left), len(right))
    for index in range(overlap):
        if left[index] != right[index]:
            return index
    if len(left) != len(right):
        return overlap
    return None


def _prefix_comparison(prior: list, current: list) -> tuple[bool, int | None, int]:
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


def _ingress_outbound(current: dict) -> dict | None:
    ingress = current.get("ingress_fingerprint")
    outbound = current.get("outbound_fingerprint")
    if not isinstance(ingress, list) or not isinstance(outbound, list):
        return None
    mismatch = _sequence_mismatch(ingress, outbound)
    if mismatch is None:
        return {"relation": "identical", "first_changed_position": None}
    return {"relation": "changed", "first_changed_position": mismatch}


def _provider_reported_cause(current: Any) -> str | None:
    if not isinstance(current, dict):
        return None
    cause = current.get("provider_reported_cause")
    if isinstance(cause, str) and cause.strip():
        return cause.strip()
    return None


def _status_differs(status: Any) -> bool:
    return status in {"changed", "new", "removed"}


def _observed_difference(
    fields: dict,
    *,
    append_only: Any,
    first_changed_position: Any,
) -> str | None:
    if any(_status_differs(fields.get(name)) for name in ("provider", "account", "model")):
        return "identity_changed"
    prefix_changed = append_only is False or first_changed_position is not None
    if prefix_changed or _status_differs(fields.get("instructions")):
        return "prefix_changed"
    if any(_status_differs(fields.get(name)) for name in ("tools", "cache_key")):
        return "tool_or_key_changed"
    if any(_status_differs(fields.get(name)) for name in ("settings", "session_headers", "retention")):
        return "settings_changed"
    return None


def _gap_seconds(current: dict, predecessor: dict) -> float | None:
    """Current dispatch start minus predecessor completion.

    Predecessor completion is never invented from start time. The ten-minute
    constant is a reader convention and is not applied here.
    """

    current_at = current.get("started_at")
    prior_at = predecessor.get("completed_at")
    if isinstance(current_at, bool) or isinstance(prior_at, bool):
        return None
    if isinstance(current_at, (int, float)) and isinstance(prior_at, (int, float)):
        return float(current_at) - float(prior_at)
    return None


def _unavailable(reason: str, *, cause: str | None) -> dict:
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
    nearer_rejected_reason: str | None,
    current: dict,
) -> str | None:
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


def _comparison_exceeded_bound(attempt: Any) -> bool:
    if not isinstance(attempt, dict):
        return False
    if attempt.get("fingerprint_exceeded_bound") is True:
        return True
    return any(_fingerprint_over_bound(attempt.get(key)) for key in _FINGERPRINT_LIST_KEYS)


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
    differences. The gap is current dispatch start minus predecessor
    completion. The ten-minute value is only the comparison convention.
    A fingerprint longer than the retained bound is unavailable; it is not
    truncated into a prefix match.
    """

    if diagnostic_error is not None:
        return _unavailable(
            "diagnostic_failure",
            cause=_provider_reported_cause(current),
        )
    if not isinstance(current, dict):
        return _unavailable("diagnostic_failure", cause=None)
    if _comparison_exceeded_bound(current) or _comparison_exceeded_bound(predecessor):
        return _unavailable(
            _COMPARISON_EXCEEDED_BOUND,
            cause=_provider_reported_cause(current),
        )
    reason = _unavailability_reason(
        scope_ok=scope_ok,
        predecessor=predecessor,
        nearer_rejected_reason=nearer_rejected_reason,
        current=current,
    )
    cause = _provider_reported_cause(current)
    if reason is not None or not isinstance(predecessor, dict):
        return _unavailable(reason or "missing_baseline", cause=cause)

    append_only, first_changed_position, matched_prior_length = _message_comparison(current, predecessor)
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


def _token_key(attempt: dict, fields: tuple[str, ...]) -> tuple[str, ...] | None:
    tokens = []
    for key in fields:
        token = _scope_token(attempt, key)
        if token is None:
            return None
        tokens.append(token)
    return tuple(tokens)


def _session_key(attempt: dict) -> tuple[str, ...] | None:
    return _token_key(attempt, _SESSION_FIELDS)


def _registry_key(attempt: dict) -> tuple[str, ...] | None:
    return _token_key(attempt, _SCOPE_FIELDS)


def _dispatch_stamp(attempt: dict) -> float | None:
    started = _as_epoch(attempt.get("started_at"))
    if started is not None:
        return started
    return _as_epoch(attempt.get("completed_at"))


def _intervals_overlap(prior: dict, current: dict) -> bool:
    start = _as_epoch(current.get("started_at"))
    end = _as_epoch(current.get("completed_at"))
    prior_start = _as_epoch(prior.get("started_at"))
    prior_end = _as_epoch(prior.get("completed_at"))
    if None in (start, end, prior_start, prior_end):
        return False
    return start < prior_end and prior_start < end


def _attempt_seq(attempt: dict) -> int:
    seq = attempt.get("_pc16_seq")
    if isinstance(seq, int) and not isinstance(seq, bool):
        return seq
    return 0


def _stored_frontier(attempt: dict) -> float | None:
    frontier = attempt.get("_pc16_sort_stamp")
    if isinstance(frontier, bool) or not isinstance(frontier, (int, float)):
        return None
    return float(frontier)


def _finite_placement_stamp(attempt: dict) -> float | None:
    """Return a real dispatch stamp or a finite pin. Never invent one."""

    stamp = _dispatch_stamp(attempt)
    if stamp is not None and math.isfinite(stamp):
        return stamp
    frontier = _stored_frontier(attempt)
    if frontier is not None and math.isfinite(frontier):
        return frontier
    return None


def _unorderable_attempt(attempt: dict) -> bool:
    return _dispatch_stamp(attempt) is None and _stored_frontier(attempt) is None


def _attempt_sort_key(attempt: dict) -> tuple[float, int, int]:
    """Order by stamp. A missing stamp is the stored frontier, not epoch 0.

    Real stamps use placement 0. An unstamped attempt placed at the newest
    finite stamp already in the chain uses placement 1 so it sorts after that
    stamp and before any later higher stamp. Two real stamps never reorder by
    acceptance sequence ahead of stamp order. An attempt with no finite stamp
    stays unorderable and sorts after every finite stamp. That sentinel is not
    a provider TTL and not a timestamp.
    """

    seq_value = _attempt_seq(attempt)
    stamp = _dispatch_stamp(attempt)
    if stamp is not None:
        return (stamp, 0, seq_value)
    frontier = _stored_frontier(attempt)
    if frontier is None or not math.isfinite(frontier):
        return (math.inf, 1, seq_value)
    return (frontier, 1, seq_value)


def _compaction_boundary_key(attempt: dict) -> tuple[int, float, int, int]:
    """Prefer a real finite compaction stamp over an unorderable infinity key.

    The infinity sentinel still sorts after finite stamps. It is not a newer
    boundary than a compaction that carries a real stamp, and it is not epoch 0.
    """

    stamp, placement, seq_value = _attempt_sort_key(attempt)
    return (int(math.isfinite(stamp)), stamp, placement, seq_value)


def _dispatched_before(prior: dict, current: dict) -> bool:
    current_stamp = _as_epoch(current.get("started_at"))
    if current_stamp is None:
        return True
    if _unorderable_attempt(prior):
        # No accepted stamp. A compaction still closes the chain. This is
        # not epoch 0 and not retention expiry.
        return _is_compaction(prior)
    prior_stamp = _attempt_sort_key(prior)[0]
    if not math.isfinite(prior_stamp):
        return _is_compaction(prior)
    return prior_stamp < current_stamp


def _remember_dispatch(
    attempt: dict,
    *,
    overlap: bool,
    first_followup: bool | None,
    session_relation: str,
    session_gap: float | None,
) -> None:
    if not isinstance(attempt, dict):
        return
    attempt["_pc16_overlap"] = overlap
    attempt["_pc16_first_followup"] = first_followup
    attempt["_pc16_session_relation"] = session_relation
    attempt["_pc16_session_gap"] = session_gap


def _next_registry_seq() -> int:
    global _registry_seq

    _registry_seq += 1
    return _registry_seq


def _epoch_from_record(value: Any) -> float | None:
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
        parsed = parsed.replace(tzinfo=UTC)
    try:
        return float(parsed.timestamp())
    except (TypeError, ValueError, OSError):
        return None


def clear_pc16_predecessor_registry() -> None:
    """Drop in-process predecessors. Tests use this to isolate registry state."""

    global _registry_seq

    with _registry_lock:
        _PREDECESSOR_REGISTRY.clear()
        _registry_seq = 0


def _older_content_count(ordered: list[dict], chosen: dict) -> int:
    count = 0
    for item in ordered:
        if item.get("attempt_id") == chosen.get("attempt_id"):
            return count + 1
        if _is_compaction(item) or not _same_scope(item, chosen):
            count = 0
            continue
        if item.get("retention_expired") is True or item.get("fingerprint_exceeded_bound") is True:
            count = 0
            continue
        if item.get("proxy_response_cache") is True or not _is_content_predecessor(item):
            continue
        count += 1
    return count


def _select_registered_predecessor(
    ordered: list[dict],
    attempt: dict,
) -> tuple[dict | None, str | None, bool]:
    """Walk newer durable attempts first. The first closing reason stops the walk."""

    overlap = False
    reason = None
    chosen = None
    for item in reversed(ordered):
        if _intervals_overlap(item, attempt):
            overlap = True
            if _route_difference(item, attempt) != "same":
                reason = "scope_mismatch"
                break
            continue
        # A scope switch closes the chain. Returning to the old provider
        # must not reuse the pre-switch attempt as a predecessor.
        difference = _route_difference(item, attempt)
        if difference != "same":
            reason = "scope_mismatch"
            break
        if _is_compaction(item):
            reason = "compaction_boundary"
            break
        if item.get("proxy_response_cache") is True or not _is_content_predecessor(item):
            continue
        if item.get("fingerprint_exceeded_bound") is True or _comparison_exceeded_bound(item):
            reason = _COMPARISON_EXCEEDED_BOUND
            break
        if item.get("retention_expired") is True:
            # Stop. An older attempt is not a warm predecessor, and the
            # ten-minute gap convention is not this expiry.
            reason = "retention_expired"
            break
        if not _same_scope(item, attempt):
            reason = "scope_mismatch"
            break
        chosen = item
        break
    return chosen, reason, overlap


def lookup_pc16_registered_predecessor(
    attempt: dict,
) -> tuple[dict | None, str | None]:
    """Read the predecessor already durable at this attempt's dispatch.

    Does not register the current attempt. A newer durable attempt is kept
    when an older one is flushed later. A scope change between this attempt
    and an older same-route attempt is not bridged. Overlap, proxy response
    cache hits, and incomplete terminals are not predecessors. Compaction
    is visible here, before classification runs.
    """

    if not isinstance(attempt, dict):
        return None, None
    key = _session_key(attempt)
    if key is None:
        attempt["_pc16_chain_truncated"] = False
        _remember_dispatch(
            attempt,
            overlap=False,
            first_followup=None,
            session_relation="unknown",
            session_gap=None,
        )
        return None, None
    with _registry_lock:
        stored = _PREDECESSOR_REGISTRY.get(key)
        attempts = [copy.deepcopy(item) for item in stored] if isinstance(stored, list) else []
    chain_truncated = any(item.get("_pc16_chain_truncated") is True for item in attempts)
    attempt["_pc16_chain_truncated"] = chain_truncated
    ordered = [item for item in attempts if isinstance(item, dict) and _dispatched_before(item, attempt)]
    ordered.sort(key=_attempt_sort_key)
    session_relation, session_gap = derive_pc16_session_relation(attempt, ordered)
    chosen, reason, overlap = _select_registered_predecessor(ordered, attempt)
    first_followup = None
    if isinstance(chosen, dict):
        older = _older_content_count(ordered, chosen)
        # A dropped prefix makes the oldest visible content attempt unsupported.
        if older > 1 or (older == 1 and not chain_truncated):
            first_followup = older == 1
    _remember_dispatch(
        attempt,
        overlap=overlap,
        first_followup=first_followup,
        session_relation=session_relation,
        session_gap=session_gap,
    )
    if not isinstance(chosen, dict):
        return None, reason
    for private in ("_pc16_seq", "_pc16_sort_stamp", "_pc16_chain_truncated"):
        chosen.pop(private, None)
    return chosen, reason


def _evidence_mapping(record: dict) -> dict | None:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = record
    evidence = metadata.get("pc16_cache_evidence_v1")
    if isinstance(evidence, dict):
        return evidence
    return None


def _bounded_dispatch_clock(candidate: dict, field: str, record_clock: Any) -> float | None:
    """Keep a bounded dispatch clock, including an explicit null.

    A session-history row clock fills that field only when the key is absent.
    A present null is not absence. This does not invent epoch 0.
    """

    if field in candidate:
        return _epoch_from_record(candidate.get(field))
    return _epoch_from_record(record_clock)


def _acceptance_candidate(record: dict) -> dict | None:
    evidence = _evidence_mapping(record)
    if evidence is None:
        return None
    outcome = evidence.get("terminal_outcome")
    if outcome != "completed":
        return None
    if evidence.get("dispatch_kind") != "primary":
        return None
    if evidence.get("mirrored_observation") is True:
        return None
    cached_read = evidence.get("cached_read")
    if isinstance(cached_read, dict) and cached_read.get("state") == "proxy_response_cache":
        return None
    bounded = evidence.get("bounded_attempt")
    if not isinstance(bounded, dict):
        return None
    if bounded.get("final_wire") is not True:
        return None
    if bounded.get("accepted") is not True:
        return None
    if bounded.get("proxy_response_cache") is True:
        return None
    exceeded = bounded.get("fingerprint_exceeded_bound") is True or _comparison_exceeded_bound(bounded)
    fingerprints = bounded.get("message_fingerprint")
    if not exceeded and (not isinstance(fingerprints, list) or len(fingerprints) == 0):
        return None
    if _registry_key(bounded) is None or _session_key(bounded) is None:
        return None
    kind = _plain_text(bounded.get("dispatch_kind")) or "primary"
    if kind.casefold() in _REJECTED_DISPATCH_KINDS:
        return None
    candidate = copy.deepcopy(bounded)
    for private in (
        "_pc16_overlap",
        "_pc16_first_followup",
        "_pc16_seq",
        "_pc16_sort_stamp",
        "_pc16_chain_truncated",
    ):
        candidate.pop(private, None)
    if exceeded:
        candidate["fingerprint_exceeded_bound"] = True
        for key in _FINGERPRINT_LIST_KEYS:
            if _fingerprint_over_bound(candidate.get(key)):
                candidate[key] = None
    candidate["started_at"] = _bounded_dispatch_clock(candidate, "started_at", record.get("start_time"))
    candidate["completed_at"] = _bounded_dispatch_clock(candidate, "completed_at", record.get("end_time"))
    return candidate


def _trim_predecessor_chain(chain: list[dict]) -> list[dict]:
    """Keep the newest eligible attempts and the compaction boundary gating them.

    A length drop sticks on the surviving same-side attempts so the oldest
    retained content attempt is not later treated as the first follow-up.
    A newer compaction boundary starts a new side and does not inherit that
    prefix loss. An unorderable compaction does not outrank a later
    compaction with a real finite stamp, so it is not kept after sends proved
    past that stamp.
    """

    items = [item for item in chain if isinstance(item, dict)]
    compactions = [item for item in items if _is_compaction(item)]
    boundary = max(compactions, key=_compaction_boundary_key) if compactions else None
    eligible = [item for item in items if not _is_compaction(item)]
    if boundary is not None:
        boundary_key = _attempt_sort_key(boundary)
        eligible = [item for item in eligible if _attempt_sort_key(item) > boundary_key]
    length_truncated = len(eligible) > _PREDECESSOR_CHAIN_BOUND
    prefix_truncated = any(item.get("_pc16_chain_truncated") is True for item in eligible)
    truncated = length_truncated or prefix_truncated
    eligible.sort(key=_attempt_sort_key, reverse=True)
    kept = {id(item) for item in eligible[:_PREDECESSOR_CHAIN_BOUND]}
    if boundary is not None:
        kept.add(id(boundary))
    trimmed = [item for item in chain if isinstance(item, dict) and id(item) in kept]
    for item in trimmed:
        if truncated:
            item["_pc16_chain_truncated"] = True
        else:
            item.pop("_pc16_chain_truncated", None)
    return trimmed


def _place_unstamped_attempt(candidate: dict, chain: list[dict]) -> None:
    """Pin a missing stamp at the newest finite stamp already accepted.

    Later higher stamps still sort after that pin. A late flush with an older
    real stamp sorts before it and cannot jump ahead of a newer stamped send.
    An empty chain has no stamp. Leave the attempt unorderable instead of
    inventing epoch 0, so a later finite stamp cannot sort after the pin.
    """

    if _dispatch_stamp(candidate) is not None:
        candidate.pop("_pc16_sort_stamp", None)
        return
    frontier: float | None = None
    for item in chain:
        if not isinstance(item, dict):
            continue
        stamp = _finite_placement_stamp(item)
        if stamp is None:
            continue
        frontier = stamp if frontier is None else max(frontier, stamp)
    if frontier is None:
        candidate.pop("_pc16_sort_stamp", None)
        return
    candidate["_pc16_sort_stamp"] = frontier


def _chain_acceptance_seq(chain: list) -> int:
    newest = 0
    if not isinstance(chain, list):
        return newest
    for item in chain:
        if isinstance(item, dict):
            newest = max(newest, _attempt_seq(item))
    return newest


def _evict_predecessor_registry_keys() -> None:
    """Drop the least recently accepted session key until the key cap holds.

    Acceptance order is the registry sequence already stored on attempts.
    The cap is not a provider TTL and not the ten-minute gap convention.
    """

    while len(_PREDECESSOR_REGISTRY) > _PREDECESSOR_REGISTRY_KEY_BOUND:
        oldest = min(
            _PREDECESSOR_REGISTRY,
            key=lambda registry_key: (
                _chain_acceptance_seq(_PREDECESSOR_REGISTRY[registry_key]),
                registry_key,
            ),
        )
        _PREDECESSOR_REGISTRY.pop(oldest, None)


def record_pc16_durable_acceptance(records: list) -> None:
    """Store attempts only after a completed durable write.

    Selection happens later, at the next attempt's dispatch, from this
    durable set. An older flush does not replace a newer eligible attempt.
    Retries, fallbacks, parallel branches, reservations, overlap, proxy
    response-cache hits, and incomplete terminals are not stored. Compaction
    stays in the chain so the next request cannot match across it. An
    unstamped compaction is placed at the newest finite stamp already
    accepted, not after later stamped sends. With no accepted stamp it stays
    unorderable and is not placed at epoch 0. Bounded started_at and
    completed_at are kept, including explicit nulls. A row start_time or
    end_time fills a clock only when that bounded field is absent. A later
    real compaction stamp replaces that unorderable boundary. Sends proved
    after the stamp resume,
    and a delayed send with no demonstrated order across the unstamped
    compaction stays on the far side. The chain keeps the newest eligible
    attempts and that compaction boundary. The registry keeps a
    finite number of session keys and evicts by acceptance sequence, not by
    a time TTL.
    Callers must invoke this only after persist has succeeded.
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
            if not _is_compaction(candidate) and not _is_content_predecessor(candidate):
                continue
            key = _session_key(candidate)
            if key is None:
                continue
            chain = _PREDECESSOR_REGISTRY.get(key)
            if not isinstance(chain, list):
                chain = []
            attempt_id = candidate.get("attempt_id")
            chain = [item for item in chain if not isinstance(item, dict) or item.get("attempt_id") != attempt_id]
            candidate["_pc16_seq"] = _next_registry_seq()
            _place_unstamped_attempt(candidate, chain)
            chain.append(candidate)
            _PREDECESSOR_REGISTRY[key] = _trim_predecessor_chain(chain)
            _evict_predecessor_registry_keys()
