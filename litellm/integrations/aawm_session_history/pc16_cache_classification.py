"""Workload, attempt, and phase classification for PC16 cache evidence.

Pure helpers for ``metadata.pc16_cache_evidence_v1``. No database writes.
The validation header is read and not stored. Prompt text, id lists, and
UUID shape are not classification inputs. Alias and model never select
workload or provider.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Comparison convention only. Not a provider cache TTL.
TEN_MINUTE_CONVENTION_SECONDS = 600

_VALIDATION_HEADER_NAME = "x-aawm-cache-validation"

_WORKLOADS = frozenset(
    {
        "ordinary",
        "subagent",
        "auto_review",
        "memory",
        "validation",
        "synthetic",
        "unknown",
    }
)
_TRUSTED_SPECIAL_WORKLOADS = frozenset(
    {"subagent", "auto_review", "memory", "synthetic"}
)
_SOURCES = frozenset({"trusted_launch", "ingress", "inferred", "absent"})
_CONFIDENCE = frozenset({"high", "low"})
_INGRESS_FLAGS = (
    ("is_subagent", "subagent"),
    ("is_auto_review", "auto_review"),
    ("is_memory", "memory"),
    ("is_synthetic", "synthetic"),
)


def build_pc16_classification(
    *,
    headers: dict | None = None,
    launch_workload: str | None = None,
    is_subagent: bool = False,
    is_auto_review: bool = False,
    is_memory: bool = False,
    is_synthetic: bool = False,
    is_side_channel: bool = False,
    is_compaction: bool = False,
    prior_was_compaction: bool = False,
    has_predecessor: bool = False,
    append_only: bool | None = None,
    first_followup: bool | None = None,
    gap_seconds: float | None = None,
    overlap: bool = False,
    same_session: bool = True,
    scope_changed: bool = False,
    logical_request_id: str | None = None,
    attempt_id: str | None = None,
    terminal_outcome: str | None = None,
    dispatch_kind: str | None = None,
    upstream_provider: str | None = None,
    model: str | None = None,
    alias: str | None = None,
    inferred: dict | None = None,
) -> dict:
    """Classify one request. Does not persist the raw validation header."""
    marker_present = _validation_marker_present(headers)
    workload, source, reason, confidence = _classify_workload(
        marker_present=marker_present,
        launch_workload=launch_workload,
        ingress_flags=_ingress_workloads(
            is_subagent=is_subagent,
            is_auto_review=is_auto_review,
            is_memory=is_memory,
            is_synthetic=is_synthetic,
        ),
        inferred=inferred,
        attempt_id=attempt_id,
        terminal_outcome=terminal_outcome,
        is_side_channel=is_side_channel,
    )
    phase = _classify_phase(
        is_side_channel=is_side_channel,
        is_compaction=is_compaction,
        prior_was_compaction=prior_was_compaction,
        overlap=overlap,
        scope_changed=scope_changed,
        same_session=same_session,
        gap_seconds=gap_seconds,
        has_predecessor=has_predecessor,
        append_only=append_only,
    )
    # ``model`` and ``alias`` are not read. Routing text is not evidence.
    del model, alias
    return {
        "workload": workload,
        "workload_source": source,
        "workload_reason": reason,
        "workload_confidence": confidence,
        "phase": phase,
        "first_followup": _classify_first_followup(
            phase=phase,
            is_compaction=is_compaction,
            prior_was_compaction=prior_was_compaction,
            has_predecessor=has_predecessor,
            first_followup=first_followup,
        ),
        "session_relation": _classify_session_relation(
            scope_changed=scope_changed,
            same_session=same_session,
            gap_seconds=gap_seconds,
        ),
        "validation_marker": "present" if marker_present else "absent",
        "timing_only_side_channel": bool(is_side_channel),
        "logical_request_id": logical_request_id,
        "attempt_id": attempt_id,
        "dispatch_kind": dispatch_kind,
        "terminal_outcome": terminal_outcome,
        "resolved_provider": _resolved_provider(upstream_provider),
        "ten_minute_convention_seconds": TEN_MINUTE_CONVENTION_SECONDS,
    }


def classify_pc16_historical(row: dict) -> dict:
    """Keep an explicit historical label. Never invent one from timestamps."""
    if not isinstance(row, dict):
        return _insufficient_historical()
    workload = row.get("workload")
    reason = row.get("workload_reason")
    if reason is None:
        reason = row.get("reason")
    if (
        isinstance(workload, str)
        and workload in _WORKLOADS
        and isinstance(reason, str)
        and reason.strip()
    ):
        source = row.get("workload_source")
        confidence = row.get("workload_confidence")
        return {
            "workload": workload,
            "workload_source": source if source in _SOURCES else "absent",
            "workload_reason": reason,
            "workload_confidence": (
                confidence if confidence in _CONFIDENCE else None
            ),
        }
    return _insufficient_historical()


def _insufficient_historical() -> dict[str, Any]:
    return {
        "workload": "unknown",
        "workload_source": "absent",
        "workload_confidence": None,
        "workload_reason": "insufficient_evidence",
    }


def _validation_marker_present(headers: object) -> bool:
    if not isinstance(headers, Mapping):
        return False
    saw_header = False
    for key, value in headers.items():
        if not isinstance(key, str) or key.lower() != _VALIDATION_HEADER_NAME:
            continue
        saw_header = True
        if not _header_value_is_one(value):
            return False
    return saw_header


def _header_value_is_one(value: object) -> bool:
    if type(value) is int and value == 1:
        return True
    return isinstance(value, str) and value == "1"


def _ingress_workloads(
    *,
    is_subagent: bool,
    is_auto_review: bool,
    is_memory: bool,
    is_synthetic: bool,
) -> tuple[str, ...]:
    flags = {
        "is_subagent": is_subagent,
        "is_auto_review": is_auto_review,
        "is_memory": is_memory,
        "is_synthetic": is_synthetic,
    }
    return tuple(
        workload for name, workload in _INGRESS_FLAGS if flags[name]
    )


def _classify_workload(
    *,
    marker_present: bool,
    launch_workload: str | None,
    ingress_flags: tuple[str, ...],
    inferred: object,
    attempt_id: object,
    terminal_outcome: object,
    is_side_channel: bool,
) -> tuple[str, str, str | None, str | None]:
    trusted = (
        launch_workload
        if launch_workload in _WORKLOADS and launch_workload != "unknown"
        else None
    )
    if is_side_channel:
        # Timing-only. Not a cache miss and not a workload label.
        decision = ("unknown", "absent", None, None)
    elif marker_present and trusted in _TRUSTED_SPECIAL_WORKLOADS:
        decision = ("unknown", "absent", "ambiguous", None)
    elif marker_present and trusted != "validation":
        decision = ("validation", "ingress", "validation_marker", None)
    elif trusted is not None:
        decision = (trusted, "trusted_launch", None, None)
    elif len(ingress_flags) > 1:
        decision = ("unknown", "absent", "ambiguous", None)
    elif len(ingress_flags) == 1:
        decision = (ingress_flags[0], "ingress", None, None)
    else:
        inferred_decision = _inferred_decision(inferred)
        if inferred_decision is not None:
            decision = inferred_decision
        elif _is_real_generation(attempt_id, terminal_outcome):
            decision = ("ordinary", "ingress", None, None)
        else:
            decision = ("unknown", "absent", None, None)
    workload, source, reason, confidence = decision
    if source != "inferred":
        confidence = None
    return (workload, source, reason, confidence)


def _inferred_decision(
    inferred: object,
) -> tuple[str, str, str, str] | None:
    if not isinstance(inferred, Mapping):
        return None
    workload = inferred.get("workload")
    reason = inferred.get("reason")
    if reason is None:
        reason = inferred.get("workload_reason")
    confidence = inferred.get("confidence")
    if confidence is None:
        confidence = inferred.get("workload_confidence")
    if workload not in _WORKLOADS or confidence not in _CONFIDENCE:
        return None
    if not isinstance(reason, str) or not reason.strip():
        return None
    return (str(workload), "inferred", reason, str(confidence))


def _is_real_generation(attempt_id: object, terminal_outcome: object) -> bool:
    return _present(attempt_id) and _present(terminal_outcome)


def _present(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _gap_exceeds_convention(gap_seconds: object) -> bool:
    if isinstance(gap_seconds, bool) or not isinstance(gap_seconds, (int, float)):
        return False
    return float(gap_seconds) > TEN_MINUTE_CONVENTION_SECONDS


def _classify_phase(
    *,
    is_side_channel: bool,
    is_compaction: bool,
    prior_was_compaction: bool,
    overlap: bool,
    scope_changed: bool,
    same_session: bool,
    gap_seconds: object,
    has_predecessor: bool,
    append_only: object,
) -> str:
    if is_side_channel:
        return "unknown"
    if is_compaction:
        return "compaction"
    if prior_was_compaction:
        return "post_compaction"
    if overlap:
        return "overlap"
    if (
        scope_changed
        or not same_session
        or _gap_exceeds_convention(gap_seconds)
    ):
        return "cold"
    if has_predecessor and append_only is True:
        return "warm"
    if not has_predecessor:
        return "cold"
    return "unknown"


def _classify_first_followup(
    *,
    phase: str,
    is_compaction: bool,
    prior_was_compaction: bool,
    has_predecessor: bool,
    first_followup: object,
) -> bool | None:
    if is_compaction or phase == "unknown":
        return None
    if prior_was_compaction and not is_compaction:
        return False
    if phase == "warm":
        if type(first_followup) is bool:
            return first_followup
        return None
    if not has_predecessor:
        return None
    return None


def _classify_session_relation(
    *,
    scope_changed: bool,
    same_session: bool,
    gap_seconds: object,
) -> str:
    if scope_changed:
        return "scope_change"
    if not same_session:
        return "new_session"
    if _gap_exceeds_convention(gap_seconds):
        return "idle_gap"
    return "same_session"


def _resolved_provider(upstream_provider: object) -> str | None:
    """Keep the upstream provider. xAI and Grok, including grok-build, stay xai."""
    if not isinstance(upstream_provider, str) or not upstream_provider.strip():
        return None
    text = upstream_provider.strip()
    lowered = text.lower()
    if "xai" in lowered or "grok" in lowered:
        return "xai"
    return text
