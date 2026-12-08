"""Consecutive-request prompt-cache diagnosis for Kimi and Z.AI adapters.

Pure functions. No live calls, no prompt text, no cache-key values, no
session-header values, and no credentials. Prefix comparison reuses
``build_comparison`` and the existing keyed fingerprint helper.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from litellm.integrations.aawm_session_history.grok_prompt_cache import (
    compare_prefix_and_routing,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    ComparisonUnavailableReason,
    PromptCacheKeyConfig,
    SessionScope,
    build_comparison,
    build_snapshot,
)

# XAI-059 rapid-loss thresholds without the 100k input floor, so Z.AI Flash
# drops below 100k input tokens stay visible.
RAPID_LOSS_MIN_CACHED_TOKENS = 10_000
RAPID_LOSS_MAX_GAP_SECONDS = 10
RAPID_LOSS_PRIOR_SHARE_NUMERATOR = 3
RAPID_LOSS_PRIOR_SHARE_DENOMINATOR = 4
RAPID_LOSS_CURRENT_SHARE_NUMERATOR = 1
RAPID_LOSS_CURRENT_SHARE_DENOMINATOR = 10

ZCODE_SESSION_HEADER_NAMES = frozenset({"x-session-id"})


def _optional_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _optional_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    return None


def _optional_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _usage_view(usage: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Read cached/input tokens without treating a missing count as zero."""
    usage = usage or {}
    state = usage.get("cached_tokens_state")
    if state not in {"positive", "explicit_zero", "missing", "unknown"}:
        state = "unknown"
    cached = _optional_int(usage.get("cached_tokens"))
    if state == "missing":
        cached = None
    elif state == "explicit_zero":
        cached = 0
    elif state == "positive" and (cached is None or cached <= 0):
        state = "unknown"
        cached = None
    elif state == "unknown":
        cached = None
    return {
        "cached_tokens": cached,
        "cached_tokens_state": state,
        "input_tokens": _optional_int(usage.get("input_tokens")),
    }


def _share(cached: Optional[int], input_tokens: Optional[int]) -> Optional[float]:
    if cached is None or input_tokens is None or input_tokens <= 0:
        return None
    return cached / input_tokens


def _zcode_session_flags(
    prior: Mapping[str, Any],
    current: Mapping[str, Any],
) -> dict[str, Optional[bool]]:
    """Equality flags only. Header values are never copied."""
    prior_present = _optional_bool(prior.get("zcode_session_header_present"))
    current_present = _optional_bool(current.get("zcode_session_header_present"))
    stable = _optional_bool(current.get("zcode_session_header_stable"))
    if stable is None:
        stable = _optional_bool(prior.get("zcode_session_header_stable"))
    return {
        "zcode_session_header_present": current_present,
        "zcode_session_header_prior_present": prior_present,
        "zcode_session_header_stable": stable,
    }


def _string_list(value: Any) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return list(value)


def _stored_prefix_lists(
    side: Mapping[str, Any],
) -> tuple[list[str] | None, list[str] | None]:
    return (
        _string_list(side.get("prefix_item_fingerprints")),
        _string_list(side.get("prefix_item_types")),
    )


def _prefix_comparison(
    prior: Mapping[str, Any],
    current: Mapping[str, Any],
) -> dict[str, Any]:
    """Reuse the keyed fingerprint comparison when both bodies are supplied.

    Missing bodies are not a failure: the caller may diagnose from usage
    alone. Stored prefix fingerprints, when present and bodies are absent,
    reuse the Grok prefix comparison. An unbuildable body returns the
    comparison's unavailable marker. Missing lists stay ``not_supplied``.
    """
    prior_body = prior.get("prepared_body")
    current_body = current.get("prepared_body")
    if prior_body is None and current_body is None:
        prior_fingerprints, prior_types = _stored_prefix_lists(prior)
        current_fingerprints, current_types = _stored_prefix_lists(current)
        if (
            prior_fingerprints is None
            and current_fingerprints is None
            and prior_types is None
            and current_types is None
        ):
            return {"availability": "not_supplied"}
        def _digest_field(side: Mapping[str, Any], field: str) -> str | None:
            value = side.get(field)
            return value if isinstance(value, str) else None

        return compare_prefix_and_routing(
            prior_item_fingerprints=prior_fingerprints,
            current_item_fingerprints=current_fingerprints,
            prior_item_types=prior_types,
            current_item_types=current_types,
            prior_route=prior.get("route") if isinstance(prior.get("route"), str) else None,
            current_route=current.get("route") if isinstance(current.get("route"), str) else None,
            prior_model_digest=_digest_field(prior, "model_digest"),
            current_model_digest=_digest_field(current, "model_digest"),
            prior_tools_digest=_digest_field(prior, "tools_digest"),
            current_tools_digest=_digest_field(current, "tools_digest"),
            prior_reasoning_effort_digest=_digest_field(prior, "reasoning_effort_digest"),
            current_reasoning_effort_digest=_digest_field(current, "reasoning_effort_digest"),
        )
    key_config = current.get("fingerprint_key_config") or prior.get(
        "fingerprint_key_config"
    )
    scope = current.get("fingerprint_scope") or prior.get("fingerprint_scope")
    if not isinstance(key_config, PromptCacheKeyConfig) or not isinstance(
        scope, SessionScope
    ):
        return {
            "availability": "unavailable",
            "unavailable_reason": ComparisonUnavailableReason.KEY_UNAVAILABLE.value,
        }
    if not isinstance(prior_body, Mapping) or not isinstance(current_body, Mapping):
        return {
            "availability": "unavailable",
            "unavailable_reason": (
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE.value
            ),
        }
    prior_built = build_snapshot(
        prior_body,
        scope=scope,
        key_config=key_config,
        captured_at_epoch=float(prior.get("captured_at_epoch") or 0),
    )
    current_built = build_snapshot(
        current_body,
        scope=scope,
        key_config=key_config,
        captured_at_epoch=float(current.get("captured_at_epoch") or 0),
    )
    if (
        prior_built.unavailable_reason is not None
        or current_built.unavailable_reason is not None
    ):
        reason = current_built.unavailable_reason or prior_built.unavailable_reason
        return build_comparison(
            None,
            None,
            prior_unavailable_reason=reason,
        ).to_safe_dict()
    return build_comparison(prior_built.snapshot, current_built.snapshot).to_safe_dict()


def _known_token_counts(
    prior_cached: Any,
    current_cached: Any,
    prior_input: Any,
    current_input: Any,
) -> dict[str, int]:
    """Keep integer counts even when the pair cannot be classified."""
    counts: dict[str, int] = {}
    if isinstance(prior_cached, int):
        counts["prior_cached_tokens"] = prior_cached
    if isinstance(current_cached, int):
        counts["current_cached_tokens"] = current_cached
    if isinstance(prior_input, int):
        counts["prior_input_tokens"] = prior_input
    if isinstance(current_input, int):
        counts["current_input_tokens"] = current_input
    return counts


def _classify_token_change(
    prior: Mapping[str, Any],
    current: Mapping[str, Any],
) -> dict[str, Any]:
    prior_cached = prior.get("cached_tokens")
    current_cached = current.get("cached_tokens")
    prior_input = prior.get("input_tokens")
    current_input = current.get("input_tokens")
    counts = _known_token_counts(
        prior_cached, current_cached, prior_input, current_input
    )
    usable_states = {"positive", "explicit_zero"}
    if (
        prior.get("cached_tokens_state") not in usable_states
        or current.get("cached_tokens_state") not in usable_states
        or not isinstance(prior_cached, int)
        or not isinstance(current_cached, int)
        or not isinstance(prior_input, int)
        or not isinstance(current_input, int)
    ):
        return {
            "classification": "unavailable",
            "unavailable_reason": "cached_token_usage_missing",
            **counts,
        }
    prior_share = _share(prior_cached, prior_input)
    current_share = _share(current_cached, current_input)
    input_grew = current_input > prior_input
    cached_fell = current_cached < prior_cached
    share_fell = (
        prior_share is not None
        and current_share is not None
        and current_share < prior_share
    )
    if not cached_fell and share_fell and input_grew:
        classification = "prompt_growth"
    elif cached_fell:
        classification = "lost_reuse"
    else:
        classification = "retained"
    return {
        "classification": classification,
        "prior_cached_tokens": prior_cached,
        "current_cached_tokens": current_cached,
        "prior_input_tokens": prior_input,
        "current_input_tokens": current_input,
        "prior_cached_share": prior_share,
        "current_cached_share": current_share,
        "cached_tokens_fell": cached_fell,
        "input_grew": input_grew,
    }


def _rapid_loss(change: Mapping[str, Any], idle_gap_seconds: Optional[float]) -> bool:
    if change.get("classification") != "lost_reuse":
        return False
    if (
        idle_gap_seconds is None
        or idle_gap_seconds < 0
        or idle_gap_seconds > RAPID_LOSS_MAX_GAP_SECONDS
    ):
        return False
    prior_cached = change.get("prior_cached_tokens")
    current_cached = change.get("current_cached_tokens")
    prior_input = change.get("prior_input_tokens")
    current_input = change.get("current_input_tokens")
    if not all(
        isinstance(value, int)
        for value in (prior_cached, current_cached, prior_input, current_input)
    ):
        return False
    lost = prior_cached - current_cached
    if lost < RAPID_LOSS_MIN_CACHED_TOKENS:
        return False
    if (
        RAPID_LOSS_PRIOR_SHARE_DENOMINATOR * prior_cached
        <= RAPID_LOSS_PRIOR_SHARE_NUMERATOR * prior_input
    ):
        return False
    if (
        RAPID_LOSS_CURRENT_SHARE_DENOMINATOR * current_cached
        >= RAPID_LOSS_CURRENT_SHARE_NUMERATOR * current_input
    ):
        return False
    return True


def compare_adapter_prompt_cache(
    prior: Optional[Mapping[str, Any]],
    current: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Diagnose one consecutive Kimi or Z.AI request pair.

    ``prior`` and ``current`` carry usage, optional compaction, request
    order, idle gap, route/lane, retry/failover, request ids, an opaque
    account identity, and optional prepared bodies for the existing
    fingerprint comparison. Missing usage is not reported as zero.
    """
    if prior is None or current is None:
        return {
            "availability": "unavailable",
            "unavailable_reason": "comparison_input_missing",
        }
    prior_usage = _usage_view(
        prior.get("usage") if isinstance(prior.get("usage"), Mapping) else prior
    )
    current_usage = _usage_view(
        current.get("usage")
        if isinstance(current.get("usage"), Mapping)
        else current
    )
    change = _classify_token_change(prior_usage, current_usage)
    idle_gap_seconds = _optional_float(current.get("idle_gap_seconds"))
    if idle_gap_seconds is None:
        idle_gap_seconds = _optional_float(prior.get("idle_gap_seconds"))
    compaction = _optional_bool(current.get("compaction"))
    if compaction is None:
        compaction = _optional_bool(prior.get("compaction"))
    immediate_resume = _optional_bool(current.get("immediate_resume"))
    prefix = _prefix_comparison(prior, current)
    diagnosis = {
        "availability": (
            "unavailable" if change["classification"] == "unavailable" else "available"
        ),
        "unavailable_reason": change.get("unavailable_reason"),
        "classification": change["classification"],
        "compaction": compaction,
        "immediate_resume": immediate_resume,
        "request_order": _optional_int(current.get("request_order")),
        "prior_request_order": _optional_int(prior.get("request_order")),
        "idle_gap_seconds": idle_gap_seconds,
        "route": (
            current.get("route") if isinstance(current.get("route"), str) else None
        ),
        "lane": current.get("lane") if isinstance(current.get("lane"), str) else None,
        "retry": _optional_bool(current.get("retry")),
        "failover": _optional_bool(current.get("failover")),
        "request_id": (
            current.get("request_id")
            if isinstance(current.get("request_id"), str)
            else None
        ),
        "prior_request_id": (
            prior.get("request_id") if isinstance(prior.get("request_id"), str) else None
        ),
        "account_identity": (
            current.get("account_identity") if isinstance(current.get("account_identity"), str) else None
        ),
        "token_change": {
            key: value
            for key, value in change.items()
            if key != "unavailable_reason"
        },
        "rapid_cached_token_loss": _rapid_loss(change, idle_gap_seconds),
        "prefix_comparison": prefix,
        **_zcode_session_flags(prior, current),
    }
    if compaction is True or immediate_resume is True:
        diagnosis["compaction_tokens_visible"] = True
        diagnosis["uncached_compaction_tokens_hidden"] = False
    return diagnosis


__all__ = [
    "RAPID_LOSS_MAX_GAP_SECONDS",
    "RAPID_LOSS_MIN_CACHED_TOKENS",
    "ZCODE_SESSION_HEADER_NAMES",
    "compare_adapter_prompt_cache",
]
