"""Process-local alias-routing state manager (RR-054 #1).

Owns cooldown and affinity maps, their asyncio.Locks, probe-lock state, the
alias-scoped Codex failure-evidence gate, round-robin cursor, OpenRouter caches, and
CFG-004 publication-intent tracking so the pass-through god-module does not
declare the state maps itself.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Mapping, Optional, Sequence, Tuple

from .memory import (
    DEFAULT_MEMORY_STATE_MAX_SIZE,
    bound_memory_map,
    extend_monotonic_cooldown,
    hydrate_affinity_memory,
    hydrate_cooldown_memory,
    remaining_cooldown_seconds,
)
from .types import Payload

# Canonical family names accepted by validation paths (e.g. clear_cooldown_state).
_VALID_ALIAS_FAMILIES = frozenset({"codex", "anthropic"})

# ---------------------------------------------------------------------------
# Shared exact alias-family canonicalization (single source of truth)
# ---------------------------------------------------------------------------
#
# Every known alias_family label maps to exactly one canonical family name.
# Substring matching is intentionally NOT used: labels such as
# ``not_anthropic``, ``xanthropicx``, or ``codex_anthropic`` must NOT
# resolve to the Anthropic family.  Unknown labels default to ``"codex"``
# per the established default-family contract.

_ALIAS_FAMILY_CANONICAL_MAP: dict[str, str] = {
    "codex": "codex",
    "codex_auto_agent": "codex",
    "anthropic": "anthropic",
    "anthropic_auto_agent": "anthropic",
}

_DEFAULT_CANONICAL_FAMILY = "codex"

_CANDIDATE_SEMANTIC_INELIGIBILITY_STATE_KIND = (
    "candidate_semantic_ineligibility"
)
_CANDIDATE_SEMANTIC_INELIGIBILITY_TTL_ENV = (
    "AAWM_CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_TTL_SECONDS"
)
_CANDIDATE_SEMANTIC_INELIGIBILITY_TTL_SECONDS = 300.0
_CANDIDATE_SEMANTIC_INELIGIBILITY_MAX_TTL_SECONDS = 1800.0
_CANDIDATE_SEMANTIC_INELIGIBILITY_REASON_MAX_CHARS = 96


def get_candidate_semantic_ineligibility_ttl_seconds() -> float:
    """Return the bounded finite TTL for semantic candidate admission markers."""
    raw = os.getenv(_CANDIDATE_SEMANTIC_INELIGIBILITY_TTL_ENV)
    try:
        parsed = float(raw) if raw is not None else _CANDIDATE_SEMANTIC_INELIGIBILITY_TTL_SECONDS
    except (TypeError, ValueError):
        parsed = _CANDIDATE_SEMANTIC_INELIGIBILITY_TTL_SECONDS
    if not math.isfinite(parsed) or parsed <= 0:
        parsed = _CANDIDATE_SEMANTIC_INELIGIBILITY_TTL_SECONDS
    return min(parsed, _CANDIDATE_SEMANTIC_INELIGIBILITY_MAX_TTL_SECONDS)


def _candidate_semantic_ineligibility_reason(reason: Any) -> str:
    normalized = str(reason or "deterministic_candidate_ineligible").strip()
    return normalized[:_CANDIDATE_SEMANTIC_INELIGIBILITY_REASON_MAX_CHARS] or (
        "deterministic_candidate_ineligible"
    )


_COHERE_PROVIDER = "cohere"
_COHERE_NATIVE_LANE = "cohere_native"
_COHERE_MONTHLY_PERIODS = frozenset({"month", "monthly", "calendar_month"})
_COHERE_RPM_PERIODS = frozenset(
    {"minute", "per_minute", "rolling", "rolling_minute", "rpm"}
)
_COHERE_GENERIC_QUOTA_FIELDS = (
    "provider",
    "model",
    "quota_key",
    "quota_type",
    "limit_scope",
    "quota_period",
    "window_minutes",
    "remaining_pct",
    "observed_at",
    "expected_reset_at",
    "status",
    "exhausted",
    "source",
)


def _cohere_numeric(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _cohere_timestamp(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None
    if isinstance(value, datetime):
        resolved = value
    elif isinstance(value, str):
        try:
            resolved = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if resolved.tzinfo is None:
        resolved = resolved.replace(tzinfo=timezone.utc)
    return resolved.timestamp()


def _cohere_local_marker(observation: Mapping[str, Any]) -> bool:
    if str(observation.get("provider") or "").strip().lower() != _COHERE_PROVIDER:
        return False
    lane = observation.get("lane") or observation.get("lane_key")
    if lane is not None and str(lane).strip() != _COHERE_NATIVE_LANE:
        return False
    return (
        observation.get("locally_counted") is True
        or str(observation.get("source") or "").strip().lower()
        == "locally_counted"
    )


def _cohere_period(observation: Mapping[str, Any]) -> Optional[str]:
    quota_type = str(observation.get("quota_type") or "").strip().lower()
    quota_period = str(observation.get("quota_period") or "").strip().lower()
    if quota_type in {"monthly", "month"} or quota_period in _COHERE_MONTHLY_PERIODS:
        return "monthly"
    if quota_type in {"rpm", "requests_per_minute"} or quota_period in _COHERE_RPM_PERIODS:
        return "rpm"
    return None


def _cohere_used(
    observation: Mapping[str, Any],
    *,
    period: str,
) -> Optional[float]:
    used_names = (
        ("quota_used", "monthly_used", "month_used", "used_monthly", "used")
        if period == "monthly"
        else (
            "quota_used",
            "rpm_used",
            "rolling_minute_used",
            "minute_used",
            "used",
        )
    )
    return next(
        (
            parsed
            for name in used_names
            if (parsed := _cohere_numeric(observation.get(name))) is not None
        ),
        None,
    )


def _cohere_exhausted(
    observation: Mapping[str, Any],
    *,
    period: str,
) -> Optional[bool]:
    limit_names = (
        ("monthly_limit", "month_limit", "limit")
        if period == "monthly"
        else ("rpm_limit", "rolling_minute_limit", "minute_limit", "limit")
    )
    used = _cohere_used(observation, period=period)
    limit = next(
        (
            parsed
            for name in limit_names
            if (parsed := _cohere_numeric(observation.get(name))) is not None
        ),
        None,
    )
    if used is None:
        return None
    if period == "monthly":
        return used >= 1000
    if limit is None or limit <= 0:
        return None
    return used >= limit


def _build_cohere_local_quota_observations(
    observation: Mapping[str, Any],
) -> list[tuple[tuple[str, str, str, str, str], dict[str, Any]]]:
    if not _cohere_local_marker(observation):
        return []
    period = _cohere_period(observation)
    if period is None:
        return []
    observed_at = _cohere_timestamp(observation.get("observed_at"))
    if observed_at is None:
        return []
    model = str(observation.get("model") or "").strip()
    if period == "rpm" and not model:
        return []
    normalized = {
        key: observation.get(key) for key in _COHERE_GENERIC_QUOTA_FIELDS
    }
    normalized["provider"] = _COHERE_PROVIDER
    normalized["model"] = model or None
    normalized["observed_at"] = observed_at
    normalized["expected_reset_at"] = _cohere_timestamp(
        observation.get("expected_reset_at")
    )
    remaining_pct = _cohere_numeric(observation.get("remaining_pct"))
    normalized["remaining_pct"] = (
        remaining_pct
        if remaining_pct is not None and 0 <= remaining_pct <= 100
        else None
    )
    normalized["quota_period"] = observation.get("quota_period") or period
    normalized["quota_type"] = observation.get("quota_type") or period
    normalized["source"] = observation.get("source") or "locally_counted"
    normalized["quota_used"] = _cohere_used(observation, period=period)
    normalized["exhausted"] = _cohere_exhausted(observation, period=period)
    quota_key = str(observation.get("quota_key") or "cohere").strip()
    normalized["quota_key"] = quota_key
    key = (
        _COHERE_PROVIDER,
        "" if period == "monthly" else model,
        "",
        f"{quota_key}:{period}",
        "",
    )
    return [(key, normalized)]


def validate_alias_family(alias_family: str) -> str:
    """Strictly validate and canonicalize an alias_family label.

    Accepts only canonical ``codex``/``anthropic`` and production aliases
    ``codex_auto_agent``/``anthropic_auto_agent`` (case/whitespace-insensitive).
    Raises ``ValueError`` for unknown labels BEFORE any state lookup, lock
    acquisition, generation bump, or clear can occur.
    """
    stripped = alias_family.strip().lower()
    canonical = _ALIAS_FAMILY_CANONICAL_MAP.get(stripped)
    if canonical is None:
        raise ValueError(
            f"Unknown alias_family {alias_family!r}; "
            f"expected one of {sorted(_ALIAS_FAMILY_CANONICAL_MAP)}"
        )
    return canonical


def canonicalize_alias_family(alias_family: str) -> str:
    """Resolve an alias_family label to its canonical family name.

    Uses exact matching against ``_ALIAS_FAMILY_CANONICAL_MAP``.  Unknown
    labels default to ``"codex"`` (established default-family contract).
    """
    return _ALIAS_FAMILY_CANONICAL_MAP.get(
        alias_family.strip().lower(),
        _DEFAULT_CANONICAL_FAMILY,
    )


class RegisterBatchOutcome(Enum):
    """Result of LaneIdentityIndex.register_batch (CFG-004).

    ADDED: at least one new lane mapping was created.
    IDEMPOTENT: all lane_keys were already registered (repeated publication).
    CAPACITY_REJECTED: capacity limit exceeded; no mutation performed.
    """

    ADDED = "added"
    IDEMPOTENT = "idempotent"
    CAPACITY_REJECTED = "capacity_rejected"


class ClearReservationStatus(Enum):
    """Lifecycle status of a clear reservation (CFG-004 Wave A)."""

    ACTIVE = auto()
    COMPLETED = auto()


@dataclass
class ClearReservation:
    """Atomic multi-identity clear reservation blocking first-ever publication.

    Created when an operator or automated process clears cooldown state for
    one or more identities.  While ACTIVE, any candidate loop that encounters
    a cooldown_key covered by this reservation must wait/reselect WITHOUT
    performing provider I/O.  This prevents a race where a first-ever lane
    publication succeeds between the clear request and the clear execution.
    """

    reservation_id: str
    alias_family: str
    identity_hashes: frozenset[str]
    cooldown_keys: frozenset[str]
    status: ClearReservationStatus = ClearReservationStatus.ACTIVE
    done: asyncio.Event = field(default_factory=asyncio.Event)

    def complete(self) -> None:
        self.status = ClearReservationStatus.COMPLETED
        self.done.set()


@dataclass
class AliasFamilyState:
    """Cooldown + affinity state for one auto-agent alias family (codex/anthropic)."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cooldown_until_monotonic_by_key: dict[str, float] = field(default_factory=dict)
    # Generation that published each cooldown. Clearance of the Z.AI account
    # key refuses a hydrated generation that is not strictly newer.
    cooldown_publication_by_key: dict[str, dict[str, Any]] = field(default_factory=dict)
    cooldown_negative_until_monotonic_by_key: dict[str, float] = field(default_factory=dict)
    # Bounded bridge from an expired local cooldown read to admission. The
    # probe leader clears it after claiming a publication intent.
    cooldown_recovery_until_monotonic_by_key: dict[str, float] = field(
        default_factory=dict
    )
    candidate_semantic_ineligibility_by_key: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )
    session_affinity_by_key: dict[str, Payload] = field(default_factory=dict)
    evidence_events_by_key: dict[str, list[float]] = field(default_factory=dict)
    # CFG-004 Wave A: monotonic generation counter incremented on every clear.
    # Durable reads capture the generation before I/O and discard/retry if it
    # changes before hydration, preventing stale rehydration after a clear.
    # Per-key generation: each key tracks its own clear count so an unrelated
    # clear of key A cannot discard a valid in-flight read for key B.
    cooldown_generation_by_key: dict[str, int] = field(default_factory=dict)
    # In-flight leftover recovery after an expired cooldown timestamp is
    # popped. Concurrent readers that miss the leftover map still classify
    # the key as half-open until the popping reader finishes DualCache I/O.
    pending_recovery_by_key: dict[str, int] = field(default_factory=dict)

    def get_generation(self, cooldown_key: str) -> int:
        """Return the per-key generation counter (0 for never-cleared keys)."""
        return self.cooldown_generation_by_key.get(cooldown_key, 0)

    def bump_generation(self, keys: Sequence[str]) -> None:
        """Increment per-key generation counters for the given keys.

        Called by ``clear_cooldown_state`` so stale durable reads that
        captured a prior generation detect the intervening clear.
        """
        for key in keys:
            self.cooldown_generation_by_key[key] = (
                self.cooldown_generation_by_key.get(key, 0) + 1
            )

    def get_memory_cooldown_remaining(self, cooldown_key: str) -> float:
        now = time.monotonic()
        until = self.cooldown_until_monotonic_by_key.get(cooldown_key, 0.0)
        if until > now:
            return max(0.0, until - now)
        self.cooldown_until_monotonic_by_key.pop(cooldown_key, None)
        return 0.0

    def get_candidate_semantic_ineligibility_memory(
        self,
        candidate_key: str,
    ) -> Optional[dict[str, Any]]:
        marker = self.candidate_semantic_ineligibility_by_key.get(candidate_key)
        if not isinstance(marker, dict):
            return None
        expires_at = marker.get("expires_at_monotonic")
        if (
            isinstance(expires_at, (int, float))
            and not isinstance(expires_at, bool)
            and expires_at > time.monotonic()
        ):
            result = dict(marker)
            result["state_source"] = marker.get("state_source", "memory")
            result["remaining_seconds"] = max(
                0.0,
                float(expires_at) - time.monotonic(),
            )
            return result
        self.candidate_semantic_ineligibility_by_key.pop(candidate_key, None)
        return None

    def set_candidate_semantic_ineligibility_memory(
        self,
        candidate_key: str,
        *,
        reason: str,
        ttl_seconds: float,
        state_source: str = "memory",
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> Optional[dict[str, Any]]:
        if not isinstance(candidate_key, str) or not candidate_key:
            return None
        try:
            ttl = float(ttl_seconds)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(ttl) or ttl <= 0:
            return None
        ttl = min(ttl, _CANDIDATE_SEMANTIC_INELIGIBILITY_MAX_TTL_SECONDS)
        now_monotonic = time.monotonic()
        expires_at = now_monotonic + ttl
        existing = self.candidate_semantic_ineligibility_by_key.get(candidate_key)
        if isinstance(existing, dict):
            existing_expires_at = existing.get("expires_at_monotonic")
            if (
                isinstance(existing_expires_at, (int, float))
                and not isinstance(existing_expires_at, bool)
                and existing_expires_at > expires_at
            ):
                expires_at = float(existing_expires_at)
        marker = {
            "candidate_key": candidate_key,
            "reason": _candidate_semantic_ineligibility_reason(reason),
            "expires_at_monotonic": expires_at,
            "state_source": str(state_source or "memory"),
        }
        self.candidate_semantic_ineligibility_by_key[candidate_key] = marker
        bound_memory_map(
            self.candidate_semantic_ineligibility_by_key,
            max_size=max_size,
        )
        result = dict(marker)
        result["remaining_seconds"] = max(
            0.0,
            expires_at - time.monotonic(),
        )
        return result

    def peek_cooldown_remaining(self, cooldown_key: str) -> float:
        """Non-mutating, lock-free cooldown remaining check (TOCTOU guard).

        Safe to call while holding the probe lock: the publication
        transaction also holds this probe lock while mutating, so the
        read sees a consistent snapshot.  Does NOT acquire the family
        lock (preserving canonical family->probe ordering) and does NOT
        pop expired entries (no mutation).
        """
        until = self.cooldown_until_monotonic_by_key.get(cooldown_key, 0.0)
        now = time.monotonic()
        return max(0.0, until - now) if until > now else 0.0

    def has_leftover_cooldown_key(self, cooldown_key: str) -> bool:
        """True when a leftover cooldown timestamp is still mapped, even if expired.

        ``peek_cooldown_remaining`` reports 0.0 for both never-cooled and
        post-expiry leftover keys. The candidate loop uses leftover presence
        to keep half-open recovery single-flight after the active-cooldown
        reader pops expired timestamps.
        """
        return cooldown_key in self.cooldown_until_monotonic_by_key

    def is_negative_cached(self, cooldown_key: str) -> bool:
        now = time.monotonic()
        neg_until = self.cooldown_negative_until_monotonic_by_key.get(cooldown_key, 0.0)
        return neg_until > now

    def mark_negative_cache(
        self,
        cooldown_key: str,
        *,
        ttl_seconds: float,
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> None:
        self.cooldown_negative_until_monotonic_by_key[cooldown_key] = time.monotonic() + max(0.0, float(ttl_seconds))
        bound_memory_map(self.cooldown_negative_until_monotonic_by_key, max_size=max_size)

    def clear_negative_cache(self, cooldown_key: str) -> None:
        self.cooldown_negative_until_monotonic_by_key.pop(cooldown_key, None)

    def mark_cooldown_recovery(
        self,
        cooldown_key: str,
        *,
        ttl_seconds: float,
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> None:
        until = time.monotonic() + max(0.0, float(ttl_seconds))
        current_until = self.cooldown_recovery_until_monotonic_by_key.get(
            cooldown_key, 0.0
        )
        self.cooldown_recovery_until_monotonic_by_key[cooldown_key] = max(
            until, current_until
        )
        bound_memory_map(
            self.cooldown_recovery_until_monotonic_by_key, max_size=max_size
        )

    def has_cooldown_recovery(self, cooldown_key: str) -> bool:
        until = self.cooldown_recovery_until_monotonic_by_key.get(cooldown_key, 0.0)
        if until <= time.monotonic():
            self.cooldown_recovery_until_monotonic_by_key.pop(cooldown_key, None)
            return False
        return True

    def clear_cooldown_recovery(self, cooldown_key: str) -> None:
        self.cooldown_recovery_until_monotonic_by_key.pop(cooldown_key, None)

    def set_cooldown_memory(
        self,
        cooldown_key: str,
        cooldown_seconds: float,
        *,
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
        allow_ttl_shrink: bool = False,
    ) -> None:
        until = time.monotonic() + max(0.0, float(cooldown_seconds))
        current_until = self.cooldown_until_monotonic_by_key.get(cooldown_key, 0.0)
        if allow_ttl_shrink or until > current_until:
            self.cooldown_until_monotonic_by_key[cooldown_key] = until
            self.clear_negative_cache(cooldown_key)
            self.clear_cooldown_recovery(cooldown_key)
            bound_memory_map(self.cooldown_until_monotonic_by_key, max_size=max_size)

    def record_cooldown_publication(
        self,
        cooldown_key: str,
        *,
        generation_id: str,
        observed_at: float,
    ) -> None:
        """Remember the generation that published one cooldown key.

        A later publication replaces the record only when its observed_at is
        strictly newer, or when it is the same generation. An older generation
        cannot overwrite a newer publication.
        """

        normalized_id = str(generation_id or "").strip()
        if not normalized_id:
            return
        try:
            observed = float(observed_at)
        except (TypeError, ValueError):
            return
        if isinstance(observed_at, bool) or not math.isfinite(observed):
            return
        current = self.cooldown_publication_by_key.get(cooldown_key)
        if isinstance(current, dict) and current.get("generation_id") != normalized_id:
            current_observed = current.get("observed_at")
            if isinstance(current_observed, (int, float)) and not isinstance(current_observed, bool):
                if observed <= float(current_observed):
                    return
        self.cooldown_publication_by_key[cooldown_key] = {
            "generation_id": normalized_id,
            "observed_at": observed,
        }

    def active_cooldown_publication(
        self,
        cooldown_key: str,
    ) -> tuple[str | None, float | None]:
        """Return the generation that published a still-active cooldown.

        An expired cooldown has no active publication. The record stays until
        a clear or a newer publication replaces it, but callers that fence
        clearance only see it while the cooldown itself is still in force.
        """

        now = time.monotonic()
        until = self.cooldown_until_monotonic_by_key.get(cooldown_key, 0.0)
        if until <= now:
            return None, None
        publication = self.cooldown_publication_by_key.get(cooldown_key)
        if not isinstance(publication, dict):
            return None, None
        generation_id = publication.get("generation_id")
        observed_at = publication.get("observed_at")
        if not isinstance(generation_id, str) or not generation_id.strip():
            return None, None
        if isinstance(observed_at, bool) or not isinstance(observed_at, (int, float)):
            return None, None
        if not math.isfinite(float(observed_at)):
            return None, None
        return generation_id, float(observed_at)

    def hydrate_cooldown(
        self,
        cooldown_key: str,
        expires_at_epoch: float,
        *,
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> float:
        self.clear_negative_cache(cooldown_key)
        hydrate_cooldown_memory(
            memory_map=self.cooldown_until_monotonic_by_key,
            cooldown_key=cooldown_key,
            expires_at_epoch=expires_at_epoch,
            max_size=max_size,
        )
        remaining = remaining_cooldown_seconds(
            self.cooldown_until_monotonic_by_key, cooldown_key
        )
        if remaining > 0:
            self.clear_cooldown_recovery(cooldown_key)
        return remaining

    def record_failure_evidence(
        self,
        *,
        cooldown_key: str,
        confidence: str,
        window_seconds: float,
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
        now_monotonic: Optional[float] = None,
    ) -> int:
        """Record one failure-evidence timestamp for ``cooldown_key``.

        Trims events outside ``window_seconds`` and bounds the overall
        key-space to ``max_size`` (FIFO), mirroring ``bound_memory_map``.
        Returns the number of events currently within the window.
        """
        now = now_monotonic if now_monotonic is not None else time.monotonic()
        events = self.evidence_events_by_key.setdefault(cooldown_key, [])
        events.append(now)
        cutoff = now - max(0.0, float(window_seconds))
        events[:] = [timestamp for timestamp in events if timestamp >= cutoff]
        bound_memory_map(self.evidence_events_by_key, max_size=max_size)
        # confidence is accepted for call-site symmetry with the cooldown
        # evidence gate; only marker-tier evidence needs sliding-window
        # counting, but recording is confidence-agnostic here.
        _ = confidence
        return len(events)

    def evidence_count_within_window(
        self,
        *,
        cooldown_key: str,
        window_seconds: float,
        now_monotonic: Optional[float] = None,
    ) -> int:
        now = now_monotonic if now_monotonic is not None else time.monotonic()
        events = self.evidence_events_by_key.get(cooldown_key, [])
        cutoff = now - max(0.0, float(window_seconds))
        return len([timestamp for timestamp in events if timestamp >= cutoff])

    def evidence_map_size(self) -> int:
        return len(self.evidence_events_by_key)

    def clear_cooldown_state(
        self,
        *,
        cooldown_keys: Sequence[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Remove positive/negative cooldown and evidence for specific keys.

        Preserves session affinity and all unrelated keys.  Returns
        (positive_cleared, negative_cleared, evidence_cleared) lists
        naming the keys actually removed from each map.
        """
        positive_cleared: list[str] = []
        negative_cleared: list[str] = []
        evidence_cleared: list[str] = []
        for key in cooldown_keys:
            if self.cooldown_until_monotonic_by_key.pop(key, None) is not None:
                positive_cleared.append(key)
            if self.cooldown_negative_until_monotonic_by_key.pop(key, None) is not None:
                negative_cleared.append(key)
            self.clear_cooldown_recovery(key)
            if self.evidence_events_by_key.pop(key, None) is not None:
                evidence_cleared.append(key)
            self.pending_recovery_by_key.pop(key, None)
            self.cooldown_publication_by_key.pop(key, None)
        # Advance per-key generation so stale durable reads are detected.
        self.bump_generation(cooldown_keys)
        return positive_cleared, negative_cleared, evidence_cleared

    def get_affinity_memory(self, session_key: str) -> Optional[Payload]:
        affinity = self.session_affinity_by_key.get(session_key)
        if not isinstance(affinity, dict):
            return None
        expires_at = affinity.get("expires_at_monotonic", 0.0)
        if isinstance(expires_at, (int, float)) and expires_at > time.monotonic():
            hydrated = dict(affinity)
            hydrated["affinity_state_source"] = affinity.get("affinity_state_source", "memory")
            return hydrated
        self.session_affinity_by_key.pop(session_key, None)
        return None

    def set_affinity_memory(
        self,
        session_key: str,
        candidate: Payload,
        *,
        ttl_seconds: float,
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> None:
        self.session_affinity_by_key[session_key] = {
            "provider": candidate["provider"],
            "model": candidate["model"],
            "route_family": candidate["route_family"],
            "last_resort": bool(candidate.get("last_resort")),
            "expires_at_monotonic": time.monotonic() + max(0.0, float(ttl_seconds)),
            "affinity_state_source": "memory",
        }
        bound_memory_map(self.session_affinity_by_key, max_size=max_size)

    def hydrate_affinity(
        self,
        session_key: str,
        payload: Payload,
        expires_at_epoch: float,
        *,
        max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> Payload:
        return hydrate_affinity_memory(
            memory_map=self.session_affinity_by_key,
            session_key=session_key,
            payload=payload,
            expires_at_epoch=expires_at_epoch,
            max_size=max_size,
        )

    def clear_for_tests(self) -> None:
        """Clear every process-local map IN PLACE (test-support only).

        Uses ``.clear()`` so any module-global alias bound to these same dict
        objects (see ``llm_passthrough_endpoints``) observes the reset without
        needing to be rebound.
        """
        self.cooldown_until_monotonic_by_key.clear()
        self.cooldown_publication_by_key.clear()
        self.cooldown_negative_until_monotonic_by_key.clear()
        self.cooldown_recovery_until_monotonic_by_key.clear()
        self.candidate_semantic_ineligibility_by_key.clear()
        self.session_affinity_by_key.clear()
        self.evidence_events_by_key.clear()
        self.pending_recovery_by_key.clear()
        # Bump generation for every tracked key so any in-flight durable read
        # (which captured a prior generation) is invalidated.
        self.bump_generation(list(self.cooldown_generation_by_key))


class CodexFailureEvidenceGate:
    """Alias-scoped facade over the generic cooldown evidence policy.

    Each configured Codex alias owns an independent ``CooldownEvidenceGate``.
    The selected cooldown key is passed through unchanged inside that alias's
    gate, preventing aliases that share a provider/model/lane from advancing
    one another's evidence threshold or attempt counter.
    """

    def __init__(
        self,
        *,
        max_aliases: int = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> None:
        self._max_aliases = max_aliases
        self._gates_by_alias: dict[str, Any] = {}

    @staticmethod
    def _validate_alias(canonical_alias: str) -> str:
        if (
            not isinstance(canonical_alias, str)
            or not canonical_alias
            or canonical_alias.strip() != canonical_alias
        ):
            raise ValueError("canonical_alias must be an explicit non-empty alias")
        return canonical_alias

    @staticmethod
    def _validate_cooldown_key(cooldown_key: str) -> str:
        if not isinstance(cooldown_key, str) or not cooldown_key:
            raise ValueError("cooldown_key must be an explicit non-empty key")
        return cooldown_key

    def gate_for_alias(
        self,
        *,
        canonical_alias: str,
        create: bool = False,
    ) -> Optional[Any]:
        """Return the evidence gate for exactly ``canonical_alias``."""
        alias = self._validate_alias(canonical_alias)
        gate = self._gates_by_alias.get(alias)
        if gate is None and create:
            from .classification import CooldownEvidenceGate

            gate = CooldownEvidenceGate(family_state=AliasFamilyState())
            self._gates_by_alias[alias] = gate
            bound_memory_map(self._gates_by_alias, max_size=self._max_aliases)
        return gate

    def record(
        self,
        *,
        canonical_alias: str,
        cooldown_key: str,
        event: Any,
        now_monotonic: Optional[float] = None,
    ) -> Any:
        """Record one failure against the exact alias and cooldown key."""
        key = self._validate_cooldown_key(cooldown_key)
        gate = self.gate_for_alias(canonical_alias=canonical_alias, create=True)
        assert gate is not None
        return gate.record(
            cooldown_key=key,
            event=event,
            now_monotonic=now_monotonic,
        )

    def current_decision(
        self,
        *,
        canonical_alias: str,
        cooldown_key: str,
        now_monotonic: Optional[float] = None,
    ) -> Any:
        """Return the current decision for one exact alias/key pair."""
        key = self._validate_cooldown_key(cooldown_key)
        gate = self.gate_for_alias(canonical_alias=canonical_alias)
        if gate is None:
            from .classification import CooldownDecision

            return CooldownDecision(should_cool=False)
        return gate.current_decision(
            cooldown_key=key,
            now_monotonic=now_monotonic,
        )

    def is_cooled(
        self,
        *,
        canonical_alias: str,
        cooldown_key: str,
        now_monotonic: Optional[float] = None,
    ) -> bool:
        """Return whether one exact alias/key pair is currently cooled."""
        key = self._validate_cooldown_key(cooldown_key)
        gate = self.gate_for_alias(canonical_alias=canonical_alias)
        if gate is None:
            return False
        return bool(
            gate.is_cooled(
                cooldown_key=key,
                now_monotonic=now_monotonic,
            )
        )

    def contains(
        self,
        *,
        canonical_alias: str,
        cooldown_key: str,
    ) -> bool:
        """Return whether gate state or marker evidence exists for a pair."""
        key = self._validate_cooldown_key(cooldown_key)
        gate = self.gate_for_alias(canonical_alias=canonical_alias)
        if gate is None:
            return False
        return (
            key in gate._key_state
            or key in gate._family_state.evidence_events_by_key
        )

    def clear_entries(
        self,
        *,
        canonical_aliases: Sequence[str],
        cooldown_keys: Sequence[str],
    ) -> list[tuple[str, str]]:
        """Clear only the explicit alias/key evidence entries."""
        cleared: list[tuple[str, str]] = []
        aliases = tuple(dict.fromkeys(canonical_aliases))
        keys = tuple(dict.fromkeys(cooldown_keys))
        for canonical_alias in aliases:
            gate = self.gate_for_alias(canonical_alias=canonical_alias)
            if gate is None:
                continue
            for cooldown_key in keys:
                key = self._validate_cooldown_key(cooldown_key)
                removed_state = gate._key_state.pop(key, None) is not None
                removed_evidence = (
                    gate._family_state.evidence_events_by_key.pop(key, None)
                    is not None
                )
                if removed_state or removed_evidence:
                    cleared.append((canonical_alias, key))
            self.drop_alias_if_empty(canonical_alias=canonical_alias)
        return cleared

    def drop_alias_if_empty(self, *, canonical_alias: str) -> None:
        """Remove an alias gate after its final state entry is cleared."""
        alias = self._validate_alias(canonical_alias)
        gate = self._gates_by_alias.get(alias)
        if gate is None:
            return
        if not gate._key_state and not gate._family_state.evidence_events_by_key:
            self._gates_by_alias.pop(alias, None)

    def clear_for_tests(self) -> None:
        """Clear every alias-scoped evidence gate in place."""
        for gate in self._gates_by_alias.values():
            gate._key_state.clear()
            gate._family_state.evidence_events_by_key.clear()
        self._gates_by_alias.clear()


@dataclass
class CooldownClearResult:
    """Typed result of a targeted cooldown-state clear operation (CFG-004)."""

    alias_family: str
    positive_keys_cleared: list[str] = field(default_factory=list)
    negative_keys_cleared: list[str] = field(default_factory=list)
    evidence_keys_cleared: list[str] = field(default_factory=list)
    codex_failure_evidence_entries_cleared: list[tuple[str, str]] = field(
        default_factory=list
    )
    affinity_keys_preserved: int = 0



@dataclass
class PublicationIntent:
    """Manager-owned publication intent for CFG-004 single-flight probing.

    Created under the selected probe lock BEFORE provider I/O.  Followers
    that acquire the same probe lock while the intent is active await
    done and retry selection instead of re-probing.  The leader
    attaches the immutable plan on failure, releases the probe lock,
    performs the cooldown mutation with NO pre-held lock, then signals
    done.
    """

    transaction_id: str
    alias_family: str
    cooldown_keys: frozenset[str]
    identity_hash: str = ""
    done: asyncio.Event = field(default_factory=asyncio.Event)
    error: Optional[BaseException] = None
    plan: Optional[object] = None  # CooldownPublicationPlan, set on failure

    def complete(self, *, error: Optional[BaseException] = None) -> None:
        self.error = error
        self.done.set()


@dataclass
class ReserveOrClaimResult:
    """Result of PublicationIntentRegistry.reserve_or_claim (CFG-004 Wave A).

    ``is_leader`` is True when this call created the intent; False when an
    existing active intent was found (follower path).
    """

    intent: PublicationIntent
    is_leader: bool


class ClaimOutcome(Enum):
    """Outcome of PublicationIntentRegistry.claim_publication_or_wait (CFG-004)."""

    LEADER = auto()
    FOLLOWER = auto()
    BLOCKED_BY_CLEAR = auto()


@dataclass
class ClaimPublicationResult:
    """Result of atomic publication-claim vs clear-reservation check.

    Closes the race where a clear reservation can be created between the
    intent claim and the separate clear-reservation check (Defect 1).
    Under the registry threading lock, this atomically checks for active
    clear reservations AND active intents, then claims a new leader intent
    only if neither blocks the publication.
    """

    outcome: ClaimOutcome
    intent: Optional[PublicationIntent] = None
    clear_reservation: Optional[ClearReservation] = None


def _new_transaction_id() -> str:
    return uuid.uuid4().hex


class PublicationIntentRegistry:
    """Tracks active publication intents keyed by cooldown_key.

    Thread-safe for the check/register/remove operations.  The asyncio
    Event inside each intent is used for coroutine-level coordination.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._intents: dict[tuple[str, str], PublicationIntent] = {}
        self._identity_intents: dict[tuple[str, str], PublicationIntent] = {}
        self._clear_reservations: dict[tuple[str, str], ClearReservation] = {}
        self._identity_reservations: dict[tuple[str, str], ClearReservation] = {}

    def create(
        self,
        *,
        alias_family: str,
        cooldown_keys: frozenset[str],
        identity_hash: str = "",
    ) -> PublicationIntent:
        canonical = validate_alias_family(alias_family)
        intent = PublicationIntent(
            transaction_id=_new_transaction_id(),
            alias_family=canonical,
            cooldown_keys=cooldown_keys,
            identity_hash=identity_hash,
        )
        with self._lock:
            for key in cooldown_keys:
                self._intents[(canonical, key)] = intent
            if identity_hash:
                self._identity_intents[(canonical, identity_hash)] = intent
        return intent

    def reserve_or_claim(
        self,
        *,
        alias_family: str,
        cooldown_keys: frozenset[str],
        identity_hash: str = "",
    ) -> ReserveOrClaimResult:
        """Atomically check for existing intents and claim if none exist.

        Closes the lookup/create race: under the threading lock, checks all
        ``cooldown_keys`` for active (not done) intents.  If any key has an
        active intent, returns that intent as a follower (``is_leader=False``).
        Otherwise creates a new intent, registers it for all keys, and returns
        it as the leader (``is_leader=True``).

        Overlapping multi-identity reservations: keys that already have a
        *completed* intent are simply overwritten.  Keys with *active* intents
        cause a follower return, preventing overwrite of a concurrent leader.
        Thread-safe.
        """
        canonical = validate_alias_family(alias_family)
        with self._lock:
            for key in cooldown_keys:
                existing = self._intents.get((canonical, key))
                if existing is not None and not existing.done.is_set():
                    return ReserveOrClaimResult(intent=existing, is_leader=False)
            intent = PublicationIntent(
                transaction_id=_new_transaction_id(),
                alias_family=canonical,
                cooldown_keys=cooldown_keys,
                identity_hash=identity_hash,
            )
            for key in cooldown_keys:
                self._intents[(canonical, key)] = intent
            if identity_hash:
                self._identity_intents[(canonical, identity_hash)] = intent
            return ReserveOrClaimResult(intent=intent, is_leader=True)

    def claim_publication_or_wait(
        self,
        *,
        alias_family: str,
        cooldown_keys: frozenset[str],
        identity_hash: str = "",
    ) -> ClaimPublicationResult:
        """Atomically check clear reservations AND active intents, then claim.

        Under the registry threading lock this performs THREE checks in one
        critical section, closing the Defect-1 race where a clear reservation
        could be created between the intent claim and the separate
        ``get_clear_reservation`` check:

        1. If any ``cooldown_key`` has an ACTIVE clear reservation, return
           ``BLOCKED_BY_CLEAR`` with that reservation (caller awaits its
           ``done`` event, then reselects -- no provider I/O).
        2. If any ``cooldown_key`` has an active (not-done) publication
           intent, return ``FOLLOWER`` with that intent (caller awaits
           ``done``, then reselects).
        3. Otherwise, create a new leader intent registered for all keys
           and return ``LEADER``.

        Thread-safe.  The caller must hold the probe lock for the primary
        cooldown_key before calling this (single-flight serialization).
        """
        canonical = validate_alias_family(alias_family)
        with self._lock:
            # 1. Check clear reservations first (higher priority block).
            for key in cooldown_keys:
                res = self._clear_reservations.get((canonical, key))
                if res is not None and res.status is ClearReservationStatus.ACTIVE:
                    return ClaimPublicationResult(
                        outcome=ClaimOutcome.BLOCKED_BY_CLEAR,
                        clear_reservation=res,
                    )
            # 1b. Identity-scoped clear reservation (Finding 2): blocks
            #     first-ever publication before any cooldown_key is known.
            if identity_hash:
                res = self._identity_reservations.get((canonical, identity_hash))
                if res is not None and res.status is ClearReservationStatus.ACTIVE:
                    return ClaimPublicationResult(
                        outcome=ClaimOutcome.BLOCKED_BY_CLEAR,
                        clear_reservation=res,
                    )
            # 2. Check active publication intents.
            for key in cooldown_keys:
                existing = self._intents.get((canonical, key))
                if existing is not None and not existing.done.is_set():
                    return ClaimPublicationResult(
                        outcome=ClaimOutcome.FOLLOWER,
                        intent=existing,
                    )
            # 3. Claim leader.
            intent = PublicationIntent(
                transaction_id=_new_transaction_id(),
                alias_family=canonical,
                cooldown_keys=cooldown_keys,
                identity_hash=identity_hash,
            )
            for key in cooldown_keys:
                self._intents[(canonical, key)] = intent
            if identity_hash:
                self._identity_intents[(canonical, identity_hash)] = intent
            return ClaimPublicationResult(
                outcome=ClaimOutcome.LEADER,
                intent=intent,
            )

    def release_claim(self, intent: PublicationIntent) -> None:
        """Complete and remove a leader intent that will not probe.

        Convenience wrapper for the blocked/skip paths: signals followers
        and removes the intent from the registry in one call.
        """
        if not intent.done.is_set():
            intent.complete()
        self.remove(intent)

    def get(self, alias_family: str, cooldown_key: str) -> Optional[PublicationIntent]:
        canonical = validate_alias_family(alias_family)
        with self._lock:
            return self._intents.get((canonical, cooldown_key))

    def scan_active_intents_by_identity(
        self,
        alias_family: str,
        identity_hashes: frozenset[str],
    ) -> list[PublicationIntent]:
        """Scan active intents matching any of the given identity hashes.

        Returns deduplicated snapshots of active (not done) intents whose
        ``identity_hash`` matches any hash in ``identity_hashes`` for the
        canonical family.  Thread-safe.  Does NOT mutate registry state.

        Finding 1: enables the clear endpoint to drain already-leading
        unindexed publications that may not yet have cooldown_keys
        registered in the key-based index.  Uses the identity-keyed index
        so intents with empty cooldown_keys are still discoverable.
        """
        canonical = validate_alias_family(alias_family)
        if not identity_hashes:
            return []
        with self._lock:
            seen_ids: set[int] = set()
            results: list[PublicationIntent] = []
            # Scan identity-keyed index (catches empty-cooldown-key intents).
            for id_hash in identity_hashes:
                intent = self._identity_intents.get((canonical, id_hash))
                if intent is None or intent.done.is_set():
                    continue
                if id(intent) in seen_ids:
                    continue
                seen_ids.add(id(intent))
                results.append(intent)
            # Also scan key-based index for intents with identity hashes.
            for (fam, _key), intent in self._intents.items():
                if fam != canonical:
                    continue
                if intent.done.is_set():
                    continue
                if intent.identity_hash not in identity_hashes:
                    continue
                if id(intent) in seen_ids:
                    continue
                seen_ids.add(id(intent))
                results.append(intent)
            return results


    def remove(self, intent: PublicationIntent) -> None:
        with self._lock:
            for key in intent.cooldown_keys:
                composite = (intent.alias_family, key)
                if self._intents.get(composite) is intent:
                    self._intents.pop(composite, None)
            if intent.identity_hash:
                id_composite = (intent.alias_family, intent.identity_hash)
                if self._identity_intents.get(id_composite) is intent:
                    self._identity_intents.pop(id_composite, None)

    # ------------------------------------------------------------------
    # Clear reservations (CFG-004 Wave A)
    # ------------------------------------------------------------------

    def create_clear_reservation(
        self,
        *,
        alias_family: str,
        identity_hashes: frozenset[str],
        cooldown_keys: frozenset[str],
    ) -> ClearReservation:
        """Atomically create a clear reservation with transitive coalescing.

        Blocks first-ever lane publication for all cooldown_keys until
        the reservation is completed.

        Transitive all-or-none coalescing: if the new keys overlap TWO or
        more existing ACTIVE reservations (bridge topology), ALL overlapping
        reservations are merged into a single survivor.  Non-survivor
        reservations are completed (their ``done`` events fire) so their
        waiters wake and reselect, converging on the survivor.  This prevents
        split objects, orphaned waiters, and deadlocks.

        Thread-safe.
        """
        canonical = validate_alias_family(alias_family)
        with self._lock:
            # Find ALL distinct ACTIVE reservations overlapping any of our keys.
            overlapping: list[ClearReservation] = []
            seen_ids: set[int] = set()
            for key in cooldown_keys:
                res = self._clear_reservations.get((canonical, key))
                if res is not None and res.status is ClearReservationStatus.ACTIVE:
                    if id(res) not in seen_ids:
                        seen_ids.add(id(res))
                        overlapping.append(res)

            if overlapping:
                # Deterministic survivor: lowest reservation_id.
                survivor = min(overlapping, key=lambda r: r.reservation_id)
                merged_identities: frozenset[str] = identity_hashes
                merged_keys: set[str] = set(cooldown_keys)
                for res in overlapping:
                    merged_identities = merged_identities | res.identity_hashes
                    merged_keys = merged_keys | set(res.cooldown_keys)

                object.__setattr__(survivor, "identity_hashes", merged_identities)
                object.__setattr__(survivor, "cooldown_keys", frozenset(merged_keys))

                # Point ALL merged keys to the survivor.
                for key in merged_keys:
                    self._clear_reservations[(canonical, key)] = survivor
                for id_hash in merged_identities:
                    self._identity_reservations[(canonical, id_hash)] = survivor

                # Complete non-survivors so their waiters wake and reselect.
                for res in overlapping:
                    if res is not survivor:
                        res.complete()

                return survivor

            # No overlap: create fresh reservation.
            reservation = ClearReservation(
                reservation_id=_new_transaction_id(),
                alias_family=canonical,
                identity_hashes=identity_hashes,
                cooldown_keys=cooldown_keys,
            )
            for key in cooldown_keys:
                self._clear_reservations[(canonical, key)] = reservation
            for id_hash in identity_hashes:
                self._identity_reservations[(canonical, id_hash)] = reservation
            return reservation

    def extend_clear_reservation(
        self,
        reservation: ClearReservation,
        *,
        cooldown_keys: frozenset[str],
        identity_hashes: frozenset[str] = frozenset(),
    ) -> ClearReservation:
        """Extend an active reservation with newly discovered cooldown keys.

        Called after durable hydration discovers lane keys that were not
        known when the identity-scoped reservation was first created
        (Finding 2).  Thread-safe.
        """
        canonical = validate_alias_family(reservation.alias_family)
        with self._lock:
            if reservation.status is not ClearReservationStatus.ACTIVE:
                return reservation
            merged_keys = set(reservation.cooldown_keys) | set(cooldown_keys)
            merged_identities = set(reservation.identity_hashes) | set(
                identity_hashes
            )
            object.__setattr__(
                reservation, "cooldown_keys", frozenset(merged_keys)
            )
            object.__setattr__(
                reservation, "identity_hashes", frozenset(merged_identities)
            )
            for key in cooldown_keys:
                self._clear_reservations[(canonical, key)] = reservation
            for id_hash in identity_hashes:
                self._identity_reservations[(canonical, id_hash)] = reservation
            return reservation

    def get_clear_reservation_by_identity(
        self, alias_family: str, identity_hash: str
    ) -> Optional[ClearReservation]:
        """Return the ACTIVE clear reservation for an identity hash, or None."""
        canonical = validate_alias_family(alias_family)
        with self._lock:
            res = self._identity_reservations.get((canonical, identity_hash))
            if res is not None and res.status is ClearReservationStatus.ACTIVE:
                return res
            return None

    def get_clear_reservation(
        self, alias_family: str, cooldown_key: str
    ) -> Optional[ClearReservation]:
        """Return the ACTIVE clear reservation for a key, or None."""
        canonical = validate_alias_family(alias_family)
        with self._lock:
            res = self._clear_reservations.get((canonical, cooldown_key))
            if res is not None and res.status is ClearReservationStatus.ACTIVE:
                return res
            return None

    def complete_clear_reservation(self, reservation: ClearReservation) -> None:
        """Mark reservation completed and remove its key mappings."""
        reservation.complete()
        with self._lock:
            for key in reservation.cooldown_keys:
                composite = (reservation.alias_family, key)
                if self._clear_reservations.get(composite) is reservation:
                    self._clear_reservations.pop(composite, None)
            for id_hash in reservation.identity_hashes:
                composite = (reservation.alias_family, id_hash)
                if self._identity_reservations.get(composite) is reservation:
                    self._identity_reservations.pop(composite, None)

    def clear(self) -> None:
        with self._lock:
            self._intents.clear()
            self._identity_intents.clear()
            self._clear_reservations.clear()
            self._identity_reservations.clear()


class LaneIdentityIndex:
    """Bounded reverse index from opaque identity hash to lane keys (CFG-004).

    Maps credential-derived identity hashes to the set of cooldown/lane keys
    that reference them, enabling targeted cleanup without exposing raw
    credentials or hashes to external callers.  All access is through internal
    methods; raw identity hashes and lane keys are never leaked outside the
    index boundary.

    Bounded by max_identities and max_lanes_per_identity.  Capacity
    violations REJECT the registration (no silent eviction).
    """

    def __init__(
        self,
        *,
        max_identities: int = 4096,
        max_lanes_per_identity: int = 64,
    ) -> None:
        self._max_identities = max(1, int(max_identities))
        self._max_lanes_per_identity = max(1, int(max_lanes_per_identity))
        self._lock = threading.Lock()
        self._index: dict[str, set[str]] = {}

    def register(self, *, identity_hash: str, lane_key: str) -> bool:
        """Associate lane_key with identity_hash (no eviction).

        Returns True if a new mapping was added, False if the lane was
        already present (no-op) or capacity is exhausted (reject).
        Thread-safe.
        """
        with self._lock:
            lanes = self._index.get(identity_hash)
            if lanes is None:
                if len(self._index) >= self._max_identities:
                    return False  # reject: identity capacity full
                lanes = set()
                self._index[identity_hash] = lanes
            if lane_key in lanes:
                return False
            if len(lanes) >= self._max_lanes_per_identity:
                return False  # reject: lane capacity full
            lanes.add(lane_key)
            return True

    def preflight_capacity(
        self,
        *,
        identity_hash: str,
        lane_keys: Sequence[str],
    ) -> bool:
        """Return True if registering lane_keys under identity_hash
        would fit within capacity.  Does NOT mutate.  Thread-safe."""
        with self._lock:
            lanes = self._index.get(identity_hash)
            if lanes is None:
                if len(self._index) >= self._max_identities:
                    return False
                new_count = len(set(lane_keys))
                return new_count <= self._max_lanes_per_identity
            new_keys = set(lane_keys) - lanes
            return (len(lanes) + len(new_keys)) <= self._max_lanes_per_identity

    def register_batch(
        self,
        *,
        identity_hash: str,
        lane_keys: Sequence[str],
    ) -> RegisterBatchOutcome:
        """Atomically register multiple lane_keys under identity_hash.

        Preflights capacity; rejects the ENTIRE batch if any key would
        exceed capacity (no partial mutation, no eviction).  Returns
        ADDED if at least one new mapping was created, IDEMPOTENT if all
        keys were already present (repeated publication is safe), or
        CAPACITY_REJECTED if capacity is exhausted.  Thread-safe.
        """
        with self._lock:
            lanes = self._index.get(identity_hash)
            if lanes is None:
                if len(self._index) >= self._max_identities:
                    return RegisterBatchOutcome.CAPACITY_REJECTED
                unique = set(lane_keys)
                if len(unique) > self._max_lanes_per_identity:
                    return RegisterBatchOutcome.CAPACITY_REJECTED
                self._index[identity_hash] = unique
                return RegisterBatchOutcome.ADDED
            new_keys = set(lane_keys) - lanes
            if not new_keys:
                return RegisterBatchOutcome.IDEMPOTENT
            if (len(lanes) + len(new_keys)) > self._max_lanes_per_identity:
                return RegisterBatchOutcome.CAPACITY_REJECTED
            lanes.update(new_keys)
            return RegisterBatchOutcome.ADDED

    def unregister_batch(
        self,
        *,
        identity_hash: str,
        lane_keys: Sequence[str],
    ) -> int:
        """Remove multiple lane_keys from an identity.  Returns count removed.
        Thread-safe."""
        with self._lock:
            lanes = self._index.get(identity_hash)
            if lanes is None:
                return 0
            removed = 0
            for key in lane_keys:
                if key in lanes:
                    lanes.discard(key)
                    removed += 1
            if not lanes:
                self._index.pop(identity_hash, None)
            return removed

    def restore_membership(
        self,
        *,
        identity_hash: str,
        lane_keys: frozenset[str],
    ) -> bool:
        """Atomically replace the lane set for identity_hash (rollback helper).

        Used by the CFG-004 clear rollback path to restore an exact captured
        preimage after a local/postcondition failure.  An empty ``lane_keys``
        removes the identity entry entirely (matching the state produced when
        ``unregister_batch`` drains the last lane).  Returns True when the
        stored membership differs from the requested preimage (i.e. a change
        was applied).  Thread-safe.
        """
        with self._lock:
            if not lane_keys:
                return self._index.pop(identity_hash, None) is not None
            existing = self._index.get(identity_hash)
            changed = existing != lane_keys
            self._index[identity_hash] = set(lane_keys)
            return changed

    def lanes_for(self, identity_hash: str) -> frozenset[str]:
        """Return the lane keys registered for identity_hash.  Thread-safe."""
        with self._lock:
            lanes = self._index.get(identity_hash)
            if lanes is None:
                return frozenset()
            return frozenset(lanes)

    def unregister_lane(self, *, identity_hash: str, lane_key: str) -> bool:
        """Remove one lane from an identity.  Returns True if removed.  Thread-safe."""
        with self._lock:
            lanes = self._index.get(identity_hash)
            if lanes is None:
                return False
            removed = lane_key in lanes
            lanes.discard(lane_key)
            if not lanes:
                self._index.pop(identity_hash, None)
            return removed

    def remove_identity(self, identity_hash: str) -> frozenset[str]:
        """Remove an identity entirely, returning all its lane keys.  Thread-safe."""
        with self._lock:
            lanes = self._index.pop(identity_hash, None)
            if lanes is None:
                return frozenset()
            return frozenset(lanes)

    def __len__(self) -> int:
        with self._lock:
            return len(self._index)

    def clear(self) -> None:
        """Remove all identities (test-support / reset).  Thread-safe."""
        with self._lock:
            self._index.clear()


@dataclass
class MonotonicCooldownMap:
    """Generic process-local cooldown map and lock."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    until_monotonic_by_key: dict[str, float] = field(default_factory=dict)

    def extend(
        self,
        key: str,
        wait_seconds: float,
        *,
        max_size: Optional[int] = DEFAULT_MEMORY_STATE_MAX_SIZE,
    ) -> float:
        return extend_monotonic_cooldown(
            self.until_monotonic_by_key,
            key,
            wait_seconds,
            max_size=max_size,
        )

    def remaining(self, key: str) -> float:
        return remaining_cooldown_seconds(self.until_monotonic_by_key, key)

    def max_remaining(self, keys: list[str]) -> float:
        now = time.monotonic()
        if not keys:
            return 0.0
        return max(
            (remaining_cooldown_seconds(self.until_monotonic_by_key, k, now=now) for k in keys),
            default=0.0,
        )

    def clear_for_tests(self) -> None:
        """Clear the cooldown map IN PLACE (test-support only)."""
        self.until_monotonic_by_key.clear()


@dataclass
class CooldownInspectionResult:
    """Result of local cooldown inspection/absence verification (CFG-004 Wave A)."""

    alias_family: str
    cooldown_key: str
    exists: bool
    remaining_seconds: float
    generation: int
    leftover_cooldown_present: bool = False
    negative_cached: bool = False
    evidence_present: bool = False
    codex_failure_evidence_present: bool = False


def inspect_cooldown_absence(
    mgr: "AliasRoutingStateManager",
    *,
    alias_family: str,
    canonical_aliases: Sequence[str],
    cooldown_key: str,
) -> CooldownInspectionResult:
    """Verify local cooldown absence for a key (lock-free peek, no mutation).

    Checks ALL cooldown-derived process state: positive cooldown, negative
    cache, evidence events, and alias-scoped Codex failure evidence. Returns
    the current generation so callers can detect concurrent clears. Does NOT
    acquire the family lock (safe under probe lock).
    """
    family = mgr.family(alias_family)
    remaining = family.peek_cooldown_remaining(cooldown_key)
    leftover_cooldown_present = family.has_leftover_cooldown_key(cooldown_key)
    negative_cached = family.is_negative_cached(cooldown_key)
    evidence_present = cooldown_key in family.evidence_events_by_key
    canonical = canonicalize_alias_family(alias_family)
    codex_failure_evidence_present = False
    if canonical == "codex":
        codex_failure_evidence_present = any(
            mgr.codex_failure_evidence_gate.contains(
                canonical_alias=canonical_alias,
                cooldown_key=cooldown_key,
            )
            for canonical_alias in canonical_aliases
        )
    return CooldownInspectionResult(
        alias_family=canonical,
        cooldown_key=cooldown_key,
        exists=(
            remaining > 0
            or negative_cached
            or evidence_present
            or codex_failure_evidence_present
        ),
        remaining_seconds=remaining,
        generation=family.get_generation(cooldown_key),
        leftover_cooldown_present=leftover_cooldown_present,
        negative_cached=negative_cached,
        evidence_present=evidence_present,
        codex_failure_evidence_present=codex_failure_evidence_present,
    )


class AliasRoutingStateManager:
    """Single owner of alias-routing process-local maps + locks (RR-054 #1)."""

    def __init__(self, *, max_size: int = DEFAULT_MEMORY_STATE_MAX_SIZE) -> None:
        self.max_size = max_size
        self.codex = AliasFamilyState()
        self.anthropic = AliasFamilyState()
        self.lane_identity_index = LaneIdentityIndex()
        self.publication_intents = PublicationIntentRegistry()
        self.lane_state_cache_lock = asyncio.Lock()
        self.log_until_monotonic_by_key: dict[str, float] = {}
        self.candidate_probe_locks: dict[str, asyncio.Lock] = {}
        self.candidate_probe_locks_guard = asyncio.Lock()
        # CFG-004 Defect 3: per-key read/clear barrier locks.  A durable read
        # acquires the barrier lock for its key BEFORE capturing the generation
        # and holds it through hydration.  A clear acquires the same barrier
        # lock for each key BEFORE bumping the generation.  This guarantees
        # that a read which started before a clear cannot capture the new
        # generation and hydrate the old durable value, while unrelated keys
        # remain fully concurrent (each key has its own barrier lock).
        self._key_barrier_locks: dict[str, asyncio.Lock] = {}
        self._key_barrier_locks_guard = asyncio.Lock()
        self.openrouter_rate_limit = MonotonicCooldownMap()
        self.openrouter_failure_circuit = MonotonicCooldownMap()
        self.codex_failure_evidence_gate = CodexFailureEvidenceGate(
            max_aliases=max_size
        )
        # Wave 5B: per-alias round-robin rotation cursor
        self.round_robin_cursor: dict[tuple[str, str], int] = {}
        # Wave 5B: OpenRouter free-daily-quota cache (immutable tuple) + lock
        self._openrouter_free_quota_cache: Tuple[Optional[float], float] = (None, 0.0)
        self.openrouter_free_quota_lock = asyncio.Lock()
        self._normalized_quota_observations: dict[
            tuple[str, str, str, str, str], dict[str, Any]
        ] = {}
        self._normalized_quota_observations_lock = threading.Lock()
        self._cohere_local_quota_observations: dict[
            tuple[str, str], dict[str, Any]
        ] = {}
        self.codex_quota_hydration_lock = asyncio.Lock()
        self._codex_quota_hydrated_until_by_environment_account_hash: dict[
            tuple[str, str], float
        ] = {}

    async def key_barrier_lock(self, cooldown_key: str) -> asyncio.Lock:
        """Return the per-key barrier lock for read/clear serialization (Defect 3)."""
        async with self._key_barrier_locks_guard:
            lock = self._key_barrier_locks.get(cooldown_key)
            if lock is None:
                lock = asyncio.Lock()
                self._key_barrier_locks[cooldown_key] = lock
                bound_memory_map(self._key_barrier_locks, max_size=self.max_size)
            return lock

    @staticmethod
    def _resolve_family_name(alias_family: str) -> str:
        """Canonical family resolution via the shared exact mapping."""
        return canonicalize_alias_family(alias_family)

    def family(self, alias_family: str) -> AliasFamilyState:
        resolved = self._resolve_family_name(alias_family)
        return self.anthropic if resolved == "anthropic" else self.codex

    async def get_candidate_semantic_ineligibility(
        self,
        *,
        alias_family: str,
        candidate_key: str,
    ) -> Optional[dict[str, Any]]:
        """Read one finite semantic-admission marker, durable first after memory."""
        canonical = validate_alias_family(alias_family)
        family = self.family(canonical)
        local = family.get_candidate_semantic_ineligibility_memory(candidate_key)
        if local is not None:
            return local

        barrier = await self.key_barrier_lock(
            f"{canonical}:candidate_semantic_ineligibility:{candidate_key}"
        )
        async with barrier:
            local = family.get_candidate_semantic_ineligibility_memory(candidate_key)
            if local is not None:
                return local
            try:
                from . import durable

                result = await durable.read_aawm_alias_routing_state(
                    alias_family=canonical,
                    state_kind=_CANDIDATE_SEMANTIC_INELIGIBILITY_STATE_KIND,
                    state_key=candidate_key,
                )
            except Exception:
                return None
            if not isinstance(result, dict) or result.get("source") != "durable_cache":
                return None
            payload = result.get("payload")
            if not isinstance(payload, dict):
                return None
            if str(payload.get("candidate_key") or "") != candidate_key:
                return None
            reason = payload.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                return None
            try:
                expires_at_epoch = durable.parse_aawm_alias_routing_durable_expiry(
                    payload
                )
            except Exception:
                return None
            if (
                expires_at_epoch is None
                or expires_at_epoch is durable.UNBOUNDED_EXPIRY
                or not isinstance(expires_at_epoch, (int, float))
                or isinstance(expires_at_epoch, bool)
            ):
                return None
            remaining = float(expires_at_epoch) - time.time()
            if not math.isfinite(remaining) or remaining <= 0:
                return None
            hydrated = family.set_candidate_semantic_ineligibility_memory(
                candidate_key,
                reason=reason,
                ttl_seconds=remaining,
                state_source="durable_cache",
                max_size=self.max_size,
            )
            if hydrated is not None:
                hydrated["expires_at_epoch"] = float(expires_at_epoch)
            return hydrated

    async def mark_candidate_semantic_ineligibility(
        self,
        *,
        alias_family: str,
        candidate_key: str,
        reason: str,
        ttl_seconds: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Record a bounded marker and best-effort persist its finite expiry."""
        canonical = validate_alias_family(alias_family)
        try:
            ttl = (
                get_candidate_semantic_ineligibility_ttl_seconds()
                if ttl_seconds is None
                else float(ttl_seconds)
            )
        except (TypeError, ValueError):
            return None
        if not math.isfinite(ttl) or ttl <= 0:
            return None
        ttl = min(ttl, _CANDIDATE_SEMANTIC_INELIGIBILITY_MAX_TTL_SECONDS)
        family = self.family(canonical)
        barrier = await self.key_barrier_lock(
            f"{canonical}:candidate_semantic_ineligibility:{candidate_key}"
        )
        async with barrier:
            marker = family.set_candidate_semantic_ineligibility_memory(
                candidate_key,
                reason=reason,
                ttl_seconds=ttl,
                state_source="memory",
                max_size=self.max_size,
            )
            if marker is None:
                return None
            persisted = False
            try:
                from . import durable

                persisted = await durable.write_aawm_alias_routing_durable_payload(
                    alias_family=canonical,
                    state_kind=_CANDIDATE_SEMANTIC_INELIGIBILITY_STATE_KIND,
                    state_key=candidate_key,
                    payload={
                        "candidate_key": candidate_key,
                        "reason": marker["reason"],
                        "state_source": "durable_cache",
                    },
                    ttl_seconds=ttl,
                )
            except Exception:
                persisted = False
            if persisted:
                marker = family.set_candidate_semantic_ineligibility_memory(
                    candidate_key,
                    reason=marker["reason"],
                    ttl_seconds=marker["remaining_seconds"],
                    state_source="durable_cache",
                    max_size=self.max_size,
                ) or marker
            marker["durable_persisted"] = persisted
            marker["expires_at_epoch"] = time.time() + marker["remaining_seconds"]
            return marker

    async def record_candidate_semantic_ineligibility(
        self,
        **kwargs: Any,
    ) -> Optional[dict[str, Any]]:
        """Compatibility alias for callers describing the marker as admission state."""
        return await self.mark_candidate_semantic_ineligibility(**kwargs)

    def clear_cooldown_state(
        self,
        *,
        alias_family: str,
        canonical_aliases: Sequence[str],
        cooldown_keys: Sequence[str],
    ) -> CooldownClearResult:
        """Targeted removal of cooldown-derived state for named keys (CFG-004).

        Removes positive cooldown, negative cache, evidence events, and
        alias-scoped Codex failure evidence for the given explicit aliases and
        keys. Preserves session affinity and all unrelated keys. Durable/Redis
        state is NOT touched here; callers use
        ``durable.delete_aawm_alias_routing_durable_key`` for that.

        Accepts production family labels (``codex_auto_agent``,
        ``anthropic_auto_agent``) via canonicalization (Defect 4).
        Raises ``ValueError`` for labels not in the canonical map.
        """
        normalized = validate_alias_family(alias_family)
        family = self.family(normalized)
        positive, negative, evidence = family.clear_cooldown_state(
            cooldown_keys=cooldown_keys,
        )
        codex_failure_evidence_cleared: list[tuple[str, str]] = []
        if normalized == "codex":
            codex_failure_evidence_cleared = (
                self.codex_failure_evidence_gate.clear_entries(
                    canonical_aliases=canonical_aliases,
                    cooldown_keys=cooldown_keys,
                )
            )
        return CooldownClearResult(
            alias_family=normalized,
            positive_keys_cleared=positive,
            negative_keys_cleared=negative,
            evidence_keys_cleared=evidence,
            codex_failure_evidence_entries_cleared=(
                codex_failure_evidence_cleared
            ),
            affinity_keys_preserved=len(family.session_affinity_by_key),
        )

    def get_openrouter_free_quota_cache(self) -> Tuple[Optional[float], float]:
        """Return the current OpenRouter free-daily-quota cache tuple."""
        return self._openrouter_free_quota_cache

    def set_openrouter_free_quota_cache(self, value: Tuple[Optional[float], float]) -> None:
        """Replace the OpenRouter free-daily-quota cache tuple (immutable update)."""
        self._openrouter_free_quota_cache = value

    def codex_quota_hydration_due_account_hashes(
        self,
        account_hashes: Sequence[str],
        *,
        environment: str,
        now_monotonic: Optional[float] = None,
    ) -> tuple[str, ...]:
        """Return configured account hashes whose durable quota cache is due."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        normalized_environment = str(environment).strip()
        if not normalized_environment:
            return ()
        normalized = tuple(
            dict.fromkeys(
                str(account_hash).strip()
                for account_hash in account_hashes
                if str(account_hash).strip()
            )
        )
        return tuple(
            account_hash
            for account_hash in normalized
            if self._codex_quota_hydrated_until_by_environment_account_hash.get(
                (normalized_environment, account_hash),
                0.0,
            )
            <= now
        )

    def defer_codex_quota_hydration(
        self,
        account_hashes: Sequence[str],
        *,
        environment: str,
        ttl_seconds: float,
        now_monotonic: Optional[float] = None,
    ) -> None:
        """Bound durable quota reads independently for each configured account."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        normalized_environment = str(environment).strip()
        if not normalized_environment:
            return
        refresh_after = now + max(0.0, ttl_seconds)
        for account_hash in account_hashes:
            normalized = str(account_hash).strip()
            if normalized:
                key = (normalized_environment, normalized)
                self._codex_quota_hydrated_until_by_environment_account_hash[
                    key
                ] = refresh_after
        bound_memory_map(
            self._codex_quota_hydrated_until_by_environment_account_hash,
            max_size=self.max_size,
        )

    @staticmethod
    def _quota_observation_timestamp(value: Any) -> Optional[float]:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                return None
            return parsed if math.isfinite(parsed) else None
        if isinstance(value, datetime):
            resolved = value
        elif isinstance(value, str):
            try:
                resolved = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        else:
            return None
        if resolved.tzinfo is None:
            resolved = resolved.replace(tzinfo=timezone.utc)
        return resolved.timestamp()

    def record_cohere_local_quota_observations(
        self, observations: Sequence[Mapping[str, Any]]
    ) -> None:
        """Retain the latest locally-counted Cohere monthly/RPM observations."""
        prepared = [
            entry
            for observation in observations
            for _key, entry in _build_cohere_local_quota_observations(observation)
        ]
        if not prepared:
            return
        with self._normalized_quota_observations_lock:
            for observation in prepared:
                period = _cohere_period(observation) or str(
                    observation.get("quota_type") or ""
                ).strip().lower()
                model = "" if period == "monthly" else str(
                    observation.get("model") or ""
                ).strip()
                key = (period, model)
                current = self._cohere_local_quota_observations.get(key)
                if current is None or observation["observed_at"] >= current["observed_at"]:
                    self._cohere_local_quota_observations[key] = observation
            bound_memory_map(
                self._cohere_local_quota_observations,
                max_size=self.max_size,
            )

    def _resolve_cohere_local_quota_observation(
        self,
        *,
        period: str,
        model: str = "",
        max_age_seconds: float = 900.0,
        now_epoch: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        now = time.time() if now_epoch is None else float(now_epoch)
        key = (period, "" if period == "monthly" else str(model).strip())
        with self._normalized_quota_observations_lock:
            observation = self._cohere_local_quota_observations.get(key)
            if observation is None:
                return None
            resolved = dict(observation)
        observed_at = self._quota_observation_timestamp(resolved.get("observed_at"))
        reset_at = self._quota_observation_timestamp(
            resolved.get("expected_reset_at")
        )
        if (
            observed_at is None
            or now < observed_at
            or now - observed_at > max_age_seconds
            or (reset_at is not None and reset_at <= now)
        ):
            return None
        return resolved

    def resolve_cohere_monthly_observation(
        self,
        *,
        max_age_seconds: float = 900.0,
        now_epoch: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Resolve the current shared monthly Cohere observation."""
        return self._resolve_cohere_local_quota_observation(
            period="monthly",
            max_age_seconds=max_age_seconds,
            now_epoch=now_epoch,
        )

    def resolve_cohere_rpm_observation(
        self,
        *,
        model: str,
        max_age_seconds: float = 900.0,
        now_epoch: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Resolve the current exact-model Cohere RPM observation."""
        return self._resolve_cohere_local_quota_observation(
            period="rpm",
            model=model,
            max_age_seconds=max_age_seconds,
            now_epoch=now_epoch,
        )

    def record_normalized_quota_observations(
        self, observations: Sequence[Mapping[str, Any]]
    ) -> None:
        """Cache provider-normalized quota observations for routing decisions."""
        self.record_cohere_local_quota_observations(observations)
        prepared: list[tuple[tuple[str, str, str, str, str], dict[str, Any]]] = []
        for observation in observations:
            if _cohere_local_marker(observation):
                continue
            provider = str(observation.get("provider") or "").strip()
            remaining = observation.get("remaining_pct")
            observed_at = self._quota_observation_timestamp(
                observation.get("observed_at")
            )
            codex_poll = (
                provider == "openai"
                and observation.get("source") == "codex_quota_poll"
            )
            try:
                remaining_pct: Optional[float] = float(remaining)
            except (TypeError, ValueError):
                remaining_pct = None
            if remaining_pct is not None and (
                not math.isfinite(remaining_pct)
                or not 0 <= remaining_pct <= 100
                or (codex_poll and isinstance(remaining, bool))
            ):
                remaining_pct = None
            if (
                not provider
                or observed_at is None
                or (remaining_pct is None and not codex_poll)
            ):
                continue
            model = str(observation.get("model") or "").strip()
            account_hash = str(observation.get("account_hash") or "").strip()
            quota_key = str(
                observation.get("quota_key")
                or observation.get("limit_key")
                or observation.get("quota_type")
                or ""
            ).strip()
            environment = str(observation.get("environment") or "").strip()
            cache_environment = "shared" if codex_poll else environment
            expected_reset_at = self._quota_observation_timestamp(
                observation.get("expected_reset_at")
                or observation.get("provider_resets_at")
                or observation.get("billing_period_end_at")
            )
            key = (provider, model, account_hash, quota_key, cache_environment)
            prepared.append(
                (
                    key,
                    {
                        "provider": provider,
                        "client": observation.get("client"),
                        "model": model,
                        "account_hash": account_hash or None,
                        "environment": environment or None,
                        "remaining_pct": remaining_pct,
                        "observed_at": observed_at,
                        "expected_reset_at": expected_reset_at,
                        "quota_key": quota_key or None,
                        "quota_type": observation.get("quota_type"),
                        "limit_scope": observation.get("limit_scope"),
                        "quota_period": observation.get("quota_period"),
                        "window_minutes": observation.get("window_minutes"),
                        "status": observation.get("status"),
                        "exhausted": observation.get("exhausted"),
                        "source": observation.get("source"),
                        "evidence": (
                            dict(observation["evidence"])
                            if isinstance(observation.get("evidence"), Mapping)
                            else observation.get("evidence")
                        ),
                    },
                )
            )
        if not prepared:
            return
        with self._normalized_quota_observations_lock:
            for key, observation in prepared:
                current = self._normalized_quota_observations.get(key)
                if current is None or observation["observed_at"] >= current["observed_at"]:
                    self._normalized_quota_observations[key] = observation
            bound_memory_map(
                self._normalized_quota_observations,
                max_size=self.max_size,
            )

    def replace_normalized_quota_observations(
        self,
        observations: Sequence[Mapping[str, Any]],
        *,
        provider: str,
        source: str,
        account_hashes: Sequence[str],
    ) -> None:
        """Replace one durable source's current rows for the named accounts."""
        selected_account_hashes = {
            str(account_hash).strip()
            for account_hash in account_hashes
            if str(account_hash).strip()
        }
        with self._normalized_quota_observations_lock:
            for key, observation in list(
                self._normalized_quota_observations.items()
            ):
                if (
                    key[0] == provider
                    and observation.get("source") == source
                    and (
                        not selected_account_hashes
                        or key[2] in selected_account_hashes
                    )
                ):
                    self._normalized_quota_observations.pop(key, None)
        self.record_normalized_quota_observations(observations)

    def resolve_normalized_quota_observation(
        self,
        *,
        provider: str,
        model: str,
        account_hash: Optional[str] = None,
        max_age_seconds: float = 900.0,
        now_epoch: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Return one conservative fresh quota view, or ``None`` if ambiguous."""
        now = time.time() if now_epoch is None else now_epoch
        selected_account_hash = str(account_hash or "").strip()
        with self._normalized_quota_observations_lock:
            observations = [
                (key, dict(observation))
                for key, observation in self._normalized_quota_observations.items()
                for obs_provider, obs_model, obs_account, _quota, _environment in (key,)
                if obs_provider == provider and obs_model in {"", model}
                and (
                    not selected_account_hash
                    or obs_account == selected_account_hash
                )
            ]
        fresh = [
            (key, observation)
            for key, observation in observations
            if observation.get("remaining_pct") is not None
            and 0 <= now - observation["observed_at"] <= max_age_seconds
            and (
                observation.get("expected_reset_at") is None
                or observation["expected_reset_at"] > now
            )
        ]
        if not fresh:
            return None
        account_hashes = {key[2] for key, _observation in fresh if key[2]}
        environments = {key[4] for key, _observation in fresh if key[4]}
        if len(account_hashes) > 1 or len(environments) > 1:
            return None
        _selected_key, selected = min(
            fresh, key=lambda item: item[1]["remaining_pct"]
        )
        windows = [
            {
                **observation,
                "account_hash": key[2] or None,
                "environment": key[4] or None,
                "observation_age_seconds": max(
                    0.0,
                    now - observation["observed_at"],
                ),
            }
            for key, observation in sorted(
                fresh,
                key=lambda item: (
                    str(item[1].get("quota_period") or ""),
                    str(item[1].get("limit_scope") or ""),
                    str(item[1].get("quota_key") or ""),
                ),
            )
        ]
        return {
            **selected,
            "account_hash": _selected_key[2] or None,
            "environment": _selected_key[4] or None,
            "observation_age_seconds": max(0.0, now - selected["observed_at"]),
            "window_count": len(fresh),
            "windows": windows,
        }

    def resolve_normalized_quota_windows_for_account(
        self,
        *,
        provider: str,
        account_hash: str,
        max_age_seconds: float = 900.0,
        now_epoch: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Return every fresh quota-family window for one managed account."""
        now = time.time() if now_epoch is None else now_epoch
        selected_account_hash = str(account_hash or "").strip()
        if not selected_account_hash:
            return []
        with self._normalized_quota_observations_lock:
            observations = [
                (key, dict(observation))
                for key, observation in self._normalized_quota_observations.items()
                for obs_provider, _obs_model, obs_account, _quota, _environment in (key,)
                if obs_provider == provider and obs_account == selected_account_hash
            ]
        return [
            {
                **observation,
                "account_hash": key[2],
                "environment": key[4] or None,
                "observation_age_seconds": max(
                    0.0,
                    now - observation["observed_at"],
                ),
            }
            for key, observation in observations
            if 0 <= now - observation["observed_at"] <= max_age_seconds
            and (
                observation.get("expected_reset_at") is None
                or observation["expected_reset_at"] > now
            )
        ]

    def reset_for_tests(self) -> None:
        """Clear all manager-owned process-local state IN PLACE (test-support only).

        Every map is cleared with ``.clear()`` -- never reassigned -- so the
        module-global aliases in ``llm_passthrough_endpoints`` (which are bound
        to these exact dict objects) stay valid and observe the reset. The
        OpenRouter quota cache is reset by replacing its immutable tuple.
        """
        self.codex.clear_for_tests()
        self.anthropic.clear_for_tests()
        self.log_until_monotonic_by_key.clear()
        self.candidate_probe_locks.clear()
        self.openrouter_rate_limit.clear_for_tests()
        self.openrouter_failure_circuit.clear_for_tests()
        # Wave 5B: gate, cursor, quota
        self.codex_failure_evidence_gate.clear_for_tests()
        self.round_robin_cursor.clear()
        self.lane_identity_index.clear()
        self.publication_intents.clear()
        self._key_barrier_locks.clear()
        self._openrouter_free_quota_cache = (None, 0.0)
        self._codex_quota_hydrated_until_by_environment_account_hash.clear()
        with self._normalized_quota_observations_lock:
            self._normalized_quota_observations.clear()
            self._cohere_local_quota_observations.clear()

    async def candidate_probe_lock(
        self,
        *,
        alias_family: str,
        cooldown_key: str,
    ) -> asyncio.Lock:
        """Return one bounded process-local single-flight lock per candidate lane.

        The lock key uses the CANONICAL family name so production labels
        (``codex_auto_agent``, ``anthropic_auto_agent``) and bare labels
        (``codex``, ``anthropic``) share the same lock identity (Defect 4).
        """
        canonical = validate_alias_family(alias_family)
        key = f"{canonical}:{cooldown_key}"
        async with self.candidate_probe_locks_guard:
            lock = self.candidate_probe_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self.candidate_probe_locks[key] = lock
                bound_memory_map(self.candidate_probe_locks, max_size=self.max_size)
            return lock


# Process-wide singleton used by llm_passthrough_endpoints re-exports.
alias_routing_state = AliasRoutingStateManager()
