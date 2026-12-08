"""Native Grok Build prompt-cache continuity, drops, and reuse shares.

XAI-059 traces a native Grok Build Responses request after LiteLLM finishes
request shaping and header forwarding. Continuity of ``x-grok-conv-id``,
``x-grok-session-id``, ``x-grok-turn-idx``, and the requested cache key is
recorded as equality flags or keyed digests only. Prefix and routing
comparison reuses D1-802 ``build_comparison`` / ``compare_snapshots``;
this module does not implement a second comparison algorithm.

The Grok drop predicate is separate from the Codex 100k predicate in
``codex_prompt_cache_drops.py``. A drop is a loss of at least 10,000
previously cached tokens within 10 seconds, from above 75% reuse to below
10%, with no input-token floor. Side-channel records (``grok_side_channel``)
are excluded. Missing telemetry stays ``None`` and is never labeled a
reported miss.

D1-806 reporting is computed here without redefining stored
``provider_cache_miss`` or partial-hit cost math. A partial hit
(``provider_cache_miss`` with reason ``partial_cache_hit`` and a positive
cache read) is a request with a cache read, not a request-level miss.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping, Sequence
from typing import Any

from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.comparison import (
    build_comparison,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.types import (
    PROMPT_CACHE_METADATA_VERSION,
    PROVIDER_DIAGNOSTIC_VALUES,
    ComparisonAvailability,
    ComparisonUnavailableReason,
    FingerprintDomain,
    InputItemType,
    PromptSnapshot,
    SessionScope,
    classify_input_item_type,
    comparison_from_safe_dict,
)

GROK_PROMPT_CACHE_METADATA_KEY = "grok_prompt_cache_v1"
GROK_PROMPT_CACHE_SUPPORTED_VERSION = PROMPT_CACHE_METADATA_VERSION

# Keyed digest domain. Not a secret and not a credential; it only stops a
# raw session id or cache key from being recoverable by a naked SHA-256.
_DIGEST_DOMAIN = b"aawm.grok_prompt_cache.v1"
_PREFIX_ITEM_CAP = 512
_ITEM_TYPE_VALUES = frozenset(item.value for item in InputItemType if item is not InputItemType.END_OF_INPUT)

CONTINUITY_FIELDS: tuple[str, ...] = (
    "x-grok-conv-id",
    "x-grok-session-id",
    "x-grok-turn-idx",
    "requested_cache_key",
)

# XAI-059. Integer arithmetic matches the Codex share boundaries so a value
# sitting exactly on 75% or 10% does not qualify. There is no input floor.
GROK_DROP_MIN_CACHED_TOKEN_LOSS_INCLUSIVE = 10_000
GROK_DROP_MAX_GAP_SECONDS_INCLUSIVE = 10

CACHE_READ_STATE_POSITIVE = "positive"
CACHE_READ_STATE_EXPLICIT_ZERO = "explicit_zero"
CACHE_READ_STATE_ABSENT = "absent"
PARTIAL_HIT_REASON = "partial_cache_hit"

_ROUTE_SETTING_DOMAINS: tuple[FingerprintDomain, ...] = (
    FingerprintDomain.MODEL,
    FingerprintDomain.SERVICE_TIER,
    FingerprintDomain.CACHE_SETTINGS,
)
_PLACEHOLDER_SCOPE = SessionScope(
    environment="grok-build",
    tenant="grok-build",
    principal="grok-build",
    session_id="grok-build",
)


def _digest(value: str | None) -> str | None:
    """Keyed digest of one continuity value. ``None`` means the value was absent."""
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        return None
    return hmac.new(_DIGEST_DOMAIN, value.encode("utf-8"), hashlib.sha256).hexdigest()


def _prefix_evidence(body: Mapping[str, Any] | None) -> dict[str, Any]:
    """Closed prefix types and keyed item digests. Item text is not stored.

    Absent input omits the lists. An empty list is a real empty prefix and
    is stored. Input longer than 512 items keeps the first 512 and sets
    ``prefix_truncated``.
    """
    if not isinstance(body, Mapping) or not isinstance(body.get("input"), list):
        return {}
    items = body["input"]
    truncated = len(items) > _PREFIX_ITEM_CAP
    types: list[str] = []
    fingerprints: list[str] = []
    for item in items[:_PREFIX_ITEM_CAP]:
        types.append(classify_input_item_type(item).value)
        canonical = json.dumps(item, sort_keys=True, separators=(",", ":"), default=str)
        digest = _digest(canonical)
        fingerprints.append(digest if digest is not None else _digest(repr(item)) or "")
    evidence: dict[str, Any] = {
        "prefix_item_types": types,
        "prefix_item_fingerprints": fingerprints,
        "prefix_truncated": truncated,
    }
    # Outbound tools and model are part of the final request. Digests only.
    # A tool change must not leave the message fingerprints identical.
    model_digest = _digest(_model_name(body))
    tools_digest = _digest(_tools_canonical(body))
    effort_digest = _digest(_reasoning_effort_name(body))
    if model_digest is not None:
        evidence["model_digest"] = model_digest
    if tools_digest is not None:
        evidence["tools_digest"] = tools_digest
    if effort_digest is not None:
        evidence["reasoning_effort_digest"] = effort_digest
    return evidence


def _header_value(headers: Mapping[str, Any] | None, name: str) -> str | None:
    if not isinstance(headers, Mapping):
        return None
    wanted = name.lower()
    for key, value in headers.items():
        if str(key).lower() != wanted or value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _model_name(body: Mapping[str, Any] | None) -> str | None:
    """Shaped-body model. Absent or blank is ``None`` so the digest stays absent."""
    if not isinstance(body, Mapping):
        return None
    model = body.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return None


def _reasoning_effort_name(body: Mapping[str, Any] | None) -> str | None:
    """Effective outbound effort. Absent effort stays absent."""
    if not isinstance(body, Mapping):
        return None
    effort = body.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return effort.strip()
    return None


def _tools_canonical(body: Mapping[str, Any] | None) -> str | None:
    """Canonical JSON of a non-empty tools list. The schema text is not stored.

    Absent or empty tools return ``None``. The caller digests this string
    and discards it.
    """
    if not isinstance(body, Mapping):
        return None
    tools = body.get("tools")
    if not isinstance(tools, list) or not tools:
        return None
    return json.dumps(tools, sort_keys=True, separators=(",", ":"), default=str)


def _requested_cache_key(body: Mapping[str, Any] | None) -> str | None:
    """Read the cache key from the shaped body. Never returns the raw key."""
    if not isinstance(body, Mapping):
        return None
    direct = body.get("prompt_cache_key")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    metadata = body.get("litellm_metadata")
    if isinstance(metadata, Mapping):
        for field in ("prompt_cache_key", "grok_prompt_cache_key"):
            value = metadata.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _selected_route(body: Mapping[str, Any] | None, *, endpoint: str | None) -> str | None:
    if isinstance(body, Mapping):
        metadata = body.get("litellm_metadata")
        if isinstance(metadata, Mapping):
            for field in ("passthrough_route_family", "route_family"):
                value = metadata.get(field)
                if isinstance(value, str) and value.strip():
                    return value.strip()[:128]
        model = body.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()[:128]
    if isinstance(endpoint, str) and endpoint.strip():
        return endpoint.strip()[:128]
    return None


def _bounded_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 128:
        return None
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in text):
        return None
    return text


def _provider_diagnostic(value: Any) -> str | None:
    if isinstance(value, str) and value in PROVIDER_DIAGNOSTIC_VALUES:
        return value
    return None


def record_forwarded_continuity(
    *,
    forwarded_headers: Mapping[str, Any] | None,
    shaped_body: Mapping[str, Any] | None = None,
    endpoint: str | None = None,
    upstream_request_id: Any = None,
    provider_response_id: Any = None,
    side_channel: bool = False,
) -> dict[str, Any]:
    """Safe continuity record taken after header forwarding.

    Digests and equality inputs are derived from the headers that were
    actually forwarded and from the shaped body. Raw prompt text, tool
    results, credentials, and session identifier values are omitted.
    Request IDs are retained in the clear. When the caller does not pass
    ``upstream_request_id``, the first present of ``x-grok-req-id`` and
    ``x-request-id`` is used. No other header is stored.
    """
    conv_id = _header_value(forwarded_headers, "x-grok-conv-id")
    session_id = _header_value(forwarded_headers, "x-grok-session-id")
    turn_idx = _header_value(forwarded_headers, "x-grok-turn-idx")
    cache_key = _requested_cache_key(shaped_body)
    model_digest = _digest(_model_name(shaped_body))
    tools_digest = _digest(_tools_canonical(shaped_body))
    if upstream_request_id is None:
        upstream_request_id = _header_value(forwarded_headers, "x-grok-req-id") or _header_value(
            forwarded_headers, "x-request-id"
        )
    present = {
        "x-grok-conv-id": conv_id is not None,
        "x-grok-session-id": session_id is not None,
        "x-grok-turn-idx": turn_idx is not None,
        "requested_cache_key": cache_key is not None,
    }
    digests = {
        "x-grok-conv-id": _digest(conv_id),
        "x-grok-session-id": _digest(session_id),
        "x-grok-turn-idx": _digest(turn_idx),
        "requested_cache_key": _digest(cache_key),
    }
    recorded = {
        "version": GROK_PROMPT_CACHE_SUPPORTED_VERSION,
        "side_channel": side_channel is True,
        "selected_route": _selected_route(shaped_body, endpoint=endpoint),
        "upstream_request_id": _bounded_id(upstream_request_id),
        "provider_response_id": _bounded_id(provider_response_id),
        "continuity_present": present,
        "continuity_digests": digests,
        "model_digest": model_digest,
        "tools_digest": tools_digest,
        "provider_diagnostic": None,
    }
    recorded.update(_prefix_evidence(shaped_body))
    return recorded


def compare_continuity(
    prior: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Equality flags for forwarded continuity. Absent values are not equal.

    A missing baseline is ``unavailable`` / ``no_baseline`` and carries no
    equality flags, matching D1-802 cold comparison.
    """
    if prior is None or current is None:
        return {
            "availability": ComparisonAvailability.MISSING.value
            if current is not None
            else ComparisonAvailability.UNAVAILABLE.value,
            "unavailable_reason": ComparisonUnavailableReason.NO_BASELINE.value,
            "equal": None,
        }
    prior_digests = prior.get("continuity_digests")
    current_digests = current.get("continuity_digests")
    if not isinstance(prior_digests, Mapping) or not isinstance(current_digests, Mapping):
        return {
            "availability": ComparisonAvailability.UNAVAILABLE.value,
            "unavailable_reason": ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE.value,
            "equal": None,
        }
    equal: dict[str, bool | None] = {}
    for field in CONTINUITY_FIELDS:
        prior_digest = prior_digests.get(field)
        current_digest = current_digests.get(field)
        if prior_digest is None or current_digest is None:
            equal[field] = None
        else:
            equal[field] = prior_digest == current_digest
    return {
        "availability": ComparisonAvailability.AVAILABLE.value,
        "unavailable_reason": None,
        "equal": equal,
    }


def _fingerprint(label: str) -> bytes:
    return hashlib.sha256(label.encode("utf-8")).digest()


def _snapshot_from_prefix(
    *,
    item_fingerprints: Sequence[str],
    item_types: Sequence[str],
    route: str | None,
    affinity_digest: str | None,
    model_digest: str | None = None,
    tools_digest: str | None = None,
    reasoning_effort_digest: str | None = None,
) -> PromptSnapshot | None:
    """Project a Grok prefix onto the D1-802 snapshot shape.

    Item fingerprints are already keyed digests (hex), never raw prompt
    text. The model digest and the route stay separate domains: the model
    digest is ``MODEL`` and the route is ``SERVICE_TIER``. Tools occupy
    ``TOOLS``. Affinity stays ``CACHE_SETTINGS``. A digest present on only
    one side differs from a missing digest; both missing is not a change.
    """
    if len(item_fingerprints) != len(item_types):
        return None
    typed: list[InputItemType] = []
    fingerprints: list[bytes] = []
    for raw_type, raw_fingerprint in zip(item_types, item_fingerprints, strict=False):
        try:
            item_type = InputItemType(raw_type)
        except ValueError:
            item_type = InputItemType.OTHER
        if item_type is InputItemType.END_OF_INPUT:
            return None
        if not isinstance(raw_fingerprint, str) or not raw_fingerprint:
            return None
        typed.append(item_type)
        fingerprints.append(_fingerprint(raw_fingerprint))
    settings: list[tuple[FingerprintDomain, bytes]] = []
    if model_digest is not None:
        settings.append((FingerprintDomain.MODEL, _fingerprint(model_digest)))
    if route is not None:
        settings.append((FingerprintDomain.SERVICE_TIER, _fingerprint(route)))
    if tools_digest is not None:
        settings.append((FingerprintDomain.TOOLS, _fingerprint(tools_digest)))
    if reasoning_effort_digest is not None:
        settings.append((FingerprintDomain.REASONING_EFFORT, _fingerprint(reasoning_effort_digest)))
    if affinity_digest is not None:
        settings.append((FingerprintDomain.CACHE_SETTINGS, _fingerprint(affinity_digest)))
    return PromptSnapshot(
        scope=_PLACEHOLDER_SCOPE,
        item_fingerprints=tuple(fingerprints),
        item_types=tuple(typed),
        settings=tuple(settings),
        captured_at_epoch=0.0,
        encoding_version=1,
        key_epoch="grok-prompt-cache-v1",
    )


def compare_prefix_and_routing(
    *,
    prior_item_fingerprints: Sequence[str] | None,
    current_item_fingerprints: Sequence[str] | None,
    prior_item_types: Sequence[str] | None = None,
    current_item_types: Sequence[str] | None = None,
    prior_route: str | None = None,
    current_route: str | None = None,
    prior_affinity_digest: str | None = None,
    current_affinity_digest: str | None = None,
    prior_model_digest: str | None = None,
    current_model_digest: str | None = None,
    prior_tools_digest: str | None = None,
    current_tools_digest: str | None = None,
    prior_reasoning_effort_digest: str | None = None,
    current_reasoning_effort_digest: str | None = None,
    prior_unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Compare prefix and routing through D1-802 ``build_comparison``.

    No baseline yields the shared cold comparison (``missing`` /
    ``no_baseline``). A snapshot that cannot be built is ``unavailable``.
    """
    reason: ComparisonUnavailableReason | None = None
    if prior_unavailable_reason is not None:
        try:
            reason = ComparisonUnavailableReason(prior_unavailable_reason)
        except ValueError:
            reason = ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE
    if prior_item_fingerprints is None and reason is None:
        reason = ComparisonUnavailableReason.NO_BASELINE
    prior = None
    current = None
    if reason is None:
        prior = _snapshot_from_prefix(
            item_fingerprints=prior_item_fingerprints or (),
            item_types=prior_item_types or ("message",) * len(prior_item_fingerprints or ()),
            route=prior_route,
            affinity_digest=prior_affinity_digest,
            model_digest=prior_model_digest,
            tools_digest=prior_tools_digest,
            reasoning_effort_digest=prior_reasoning_effort_digest,
        )
        current = _snapshot_from_prefix(
            item_fingerprints=current_item_fingerprints or (),
            item_types=current_item_types or ("message",) * len(current_item_fingerprints or ()),
            route=current_route,
            affinity_digest=current_affinity_digest,
            model_digest=current_model_digest,
            tools_digest=current_tools_digest,
            reasoning_effort_digest=current_reasoning_effort_digest,
        )
        if prior is None or current is None:
            reason = ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE
            prior = None
            current = None
    comparison = build_comparison(prior, current, prior_unavailable_reason=reason)
    return comparison.to_safe_dict()


def _reported_int(value: Any) -> int | None:
    """Presence-bearing integer. ``None`` is missing; ``0`` is reported."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _usage_value(usage: Any) -> int | None:
    """Read a ``{state, value}`` usage object or a bare integer.

    ``absent`` and ``invalid`` stay ``None``. A reported ``0`` stays ``0``.
    """
    if isinstance(usage, Mapping):
        state = usage.get("state")
        if state == "reported":
            return _reported_int(usage.get("value"))
        if state in {"absent", "invalid"}:
            return None
        if "value" in usage and state is None:
            return _reported_int(usage.get("value"))
        return None
    return _reported_int(usage)


def evaluate_grok_drop_predicate(
    *,
    prior_input: int | None,
    prior_cached: int | None,
    current_input: int | None,
    current_cached: int | None,
    gap_seconds: float | None,
    side_channel: bool = False,
) -> tuple[bool, list[str]]:
    """Return ``(matches, failed_predicates)`` for the XAI-059 Grok drop.

    Missing telemetry (``None``) does not match and is not a reported miss.
    Side-channel traffic does not match. There is no 100,000 input floor.
    """
    failures: list[str] = []
    if side_channel:
        failures.append("side_channel_excluded")
    if current_input is None or current_cached is None:
        failures.append("current_usage_missing")
    if prior_input is None or prior_cached is None:
        failures.append("predecessor_usage_missing")
    if gap_seconds is None:
        failures.append("gap_unavailable")
    if failures:
        return False, failures
    assert current_input is not None and current_cached is not None
    assert prior_input is not None and prior_cached is not None
    assert gap_seconds is not None
    if gap_seconds < 0 or gap_seconds > GROK_DROP_MAX_GAP_SECONDS_INCLUSIVE:
        failures.append("gap_outside_0_to_10_seconds")
    if prior_input <= 0:
        failures.append("prior_input_tokens_not_positive")
    if current_input <= 0:
        failures.append("current_input_tokens_not_positive")
    if prior_cached - current_cached < GROK_DROP_MIN_CACHED_TOKEN_LOSS_INCLUSIVE:
        failures.append("cached_token_loss_below_10000")
    if 4 * prior_cached <= 3 * prior_input:
        failures.append("prior_cached_share_not_above_75_percent")
    if 10 * current_cached >= current_input:
        failures.append("current_cached_share_not_below_10_percent")
    return not failures, failures


def classify_grok_drop(
    *,
    comparison: Mapping[str, Any] | None,
    provider_diagnostic: str | None,
    continuity: Mapping[str, Any] | None = None,
) -> str:
    """Reuse the D1-802 changed / unexplained / unavailable classes.

    A changed affinity (session, conversation, or cache key) or a
    non-append-only prefix is ``changed``. Missing comparison evidence is
    ``unavailable`` and is not relabeled as a reported miss.

    The classifier import is local so this module can load without the
    session-history writer that the drop query imports.
    """
    from litellm.integrations.aawm_session_history.codex_prompt_cache_drops import (
        classify_drop,
    )

    safe_comparison: dict[str, Any] | None = None
    if comparison is not None:
        try:
            safe_comparison = comparison_from_safe_dict(dict(comparison)).to_safe_dict()
        except (TypeError, ValueError):
            safe_comparison = None
    classification = classify_drop(
        comparison=safe_comparison,
        provider_diagnostic=_provider_diagnostic(provider_diagnostic),
    )
    if classification != "unchanged_unexplained" or not isinstance(continuity, Mapping):
        return classification
    equal = continuity.get("equal")
    if not isinstance(equal, Mapping):
        return classification
    for field in ("x-grok-conv-id", "x-grok-session-id", "requested_cache_key"):
        if equal.get(field) is False:
            return "changed"
    return classification


def project_grok_drop(
    *,
    prior_input: Any,
    prior_cached: Any,
    current_input: Any,
    current_cached: Any,
    gap_seconds: float | None,
    side_channel: bool = False,
    comparison: Mapping[str, Any] | None = None,
    continuity: Mapping[str, Any] | None = None,
    provider_diagnostic: str | None = None,
    upstream_request_id: str | None = None,
    predecessor_upstream_request_id: str | None = None,
    provider_response_id: str | None = None,
    selected_route: str | None = None,
) -> dict[str, Any]:
    """Allowlisted drop projection. Raw prompts and identifier values stay out.

    Counts keep the presence distinction: a missing usage projects as
    ``None``, a reported zero projects as ``0``.
    """
    prior_input_value = _usage_value(prior_input)
    prior_cached_value = _usage_value(prior_cached)
    current_input_value = _usage_value(current_input)
    current_cached_value = _usage_value(current_cached)
    matches, failures = evaluate_grok_drop_predicate(
        prior_input=prior_input_value,
        prior_cached=prior_cached_value,
        current_input=current_input_value,
        current_cached=current_cached_value,
        gap_seconds=gap_seconds,
        side_channel=side_channel,
    )
    safe_comparison = None
    if comparison is not None:
        try:
            safe_comparison = comparison_from_safe_dict(dict(comparison)).to_safe_dict()
        except (TypeError, ValueError):
            safe_comparison = {
                "availability": ComparisonAvailability.UNAVAILABLE.value,
                "unavailable_reason": ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE.value,
            }
    diagnostic = _provider_diagnostic(provider_diagnostic)
    return {
        "matches": matches,
        "failures": failures,
        "side_channel": side_channel is True,
        "selected_route": selected_route if isinstance(selected_route, str) else None,
        "upstream_request_id": _bounded_id(upstream_request_id),
        "predecessor_upstream_request_id": _bounded_id(predecessor_upstream_request_id),
        "provider_response_id": _bounded_id(provider_response_id),
        "prior_input_tokens": prior_input_value,
        "prior_cached_tokens": prior_cached_value,
        "current_input_tokens": current_input_value,
        "current_cached_tokens": current_cached_value,
        "cached_token_loss": (
            prior_cached_value - current_cached_value
            if prior_cached_value is not None and current_cached_value is not None
            else None
        ),
        "gap_seconds": gap_seconds,
        "comparison": safe_comparison,
        "continuity": dict(continuity) if isinstance(continuity, Mapping) else None,
        "provider_diagnostic": diagnostic,
        "classification": classify_grok_drop(
            comparison=safe_comparison if isinstance(safe_comparison, Mapping) else None,
            provider_diagnostic=diagnostic,
            continuity=continuity,
        )
        if matches
        else None,
        "missing_telemetry": prior_cached_value is None or current_cached_value is None,
        "reported_miss": False if prior_cached_value is None or current_cached_value is None else None,
    }


def classify_cache_read(
    cached_tokens: int | None,
    *,
    usage_present: bool,
) -> str:
    """Distinguish a positive read, an explicit zero, and missing usage.

    ``cached_tokens is None`` is missing telemetry even when the caller
    claims usage was present. A reported ``0`` requires ``usage_present``.
    """
    if not usage_present or cached_tokens is None:
        return CACHE_READ_STATE_ABSENT
    if cached_tokens > 0:
        return CACHE_READ_STATE_POSITIVE
    return CACHE_READ_STATE_EXPLICIT_ZERO


def is_request_level_cache_miss(
    *,
    cache_read_state: str,
    provider_cache_miss: bool | None = None,
    provider_cache_miss_reason: str | None = None,
) -> bool | None:
    """Request-level miss, without redefining the stored miss flag.

    A partial hit is a request with a cache read, so it is not a
    request-level miss even when the stored flag is true. Missing usage
    returns ``None`` rather than a reported miss.
    """
    if cache_read_state == CACHE_READ_STATE_ABSENT:
        return None
    if cache_read_state == CACHE_READ_STATE_POSITIVE:
        return False
    if provider_cache_miss_reason == PARTIAL_HIT_REASON:
        return False
    if provider_cache_miss is True:
        return True
    return cache_read_state == CACHE_READ_STATE_EXPLICIT_ZERO


def summarize_cache_reuse(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """D1-806 shares over inference requests.

    Each row may carry ``cached_tokens`` (``None`` when usage is missing),
    ``input_tokens``, ``side_channel``, ``provider_cache_miss``, and
    ``provider_cache_miss_reason``. Side-channel rows are excluded from
    both shares. Token totals are the measured sums, not rescaled.

    A row whose ``input_tokens`` is not a positive ``int`` is not an
    inference request. Zero-input and missing-input rows are counted only
    as ``excluded_non_inference`` and do not enter either share
    denominator. A positive input with an explicit cached zero remains a
    request-level miss. A positive input with a positive cache read,
    including ``partial_cache_hit``, remains a hit.

    ``requests_with_cache_read_share`` is positive reads over inference
    requests that reported usage. ``eligible_input_tokens_read_share`` is
    cached tokens over input tokens on those same reported rows. A
    comparison with no baseline is not computed here; callers use
    :func:`compare_prefix_and_routing` and keep ``no_baseline``.
    """
    inference_requests = 0
    reported_requests = 0
    positive_reads = 0
    explicit_zeros = 0
    absent_usage = 0
    partial_hits = 0
    request_level_misses = 0
    input_tokens = 0
    cached_tokens = 0
    excluded_side_channel = 0
    excluded_non_inference = 0
    for row in rows:
        if row.get("side_channel") is True or row.get("grok_side_channel") is True:
            excluded_side_channel += 1
            continue
        raw_input = row.get("input_tokens")
        if type(raw_input) is not int or raw_input <= 0:
            excluded_non_inference += 1
            continue
        inference_requests += 1
        raw_cached = row.get("cached_tokens", row.get("cache_read_input_tokens"))
        usage_present = row.get("usage_present")
        if usage_present is None:
            usage_present = raw_cached is not None or row.get("usage_state") == "reported"
        cached_value = _reported_int(raw_cached) if usage_present else None
        if row.get("usage_state") in {"absent", "invalid"}:
            cached_value = None
            usage_present = False
        state = classify_cache_read(cached_value, usage_present=bool(usage_present))
        if state == CACHE_READ_STATE_ABSENT:
            absent_usage += 1
            continue
        reported_requests += 1
        input_value = _reported_int(row.get("input_tokens")) or 0
        assert cached_value is not None
        input_tokens += input_value
        cached_tokens += cached_value
        reason = row.get("provider_cache_miss_reason")
        if state == CACHE_READ_STATE_POSITIVE:
            positive_reads += 1
            if reason == PARTIAL_HIT_REASON:
                partial_hits += 1
        else:
            explicit_zeros += 1
        miss = row.get("provider_cache_miss")
        request_miss = is_request_level_cache_miss(
            cache_read_state=state,
            provider_cache_miss=miss if isinstance(miss, bool) else None,
            provider_cache_miss_reason=reason if isinstance(reason, str) else None,
        )
        if request_miss is True:
            request_level_misses += 1
    return {
        "inference_requests": inference_requests,
        "reported_usage_requests": reported_requests,
        "positive_cache_reads": positive_reads,
        "explicit_zero_cache_reads": explicit_zeros,
        "absent_usage": absent_usage,
        "partial_hits": partial_hits,
        "request_level_misses": request_level_misses,
        "excluded_side_channel": excluded_side_channel,
        "excluded_non_inference": excluded_non_inference,
        "requests_with_cache_read_share": (positive_reads / reported_requests if reported_requests else None),
        "eligible_input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "eligible_input_tokens_read_share": (cached_tokens / input_tokens if input_tokens else None),
    }


def sanitize_grok_prompt_cache_namespace(value: Any) -> dict[str, Any] | None:
    """Rebuild one namespace from the closed field set.

    Any other key, including a raw header or session identifier smuggled
    into the blob, is dropped. Returns ``None`` when the value is not an
    object that can be sanitized.
    """
    if not isinstance(value, Mapping):
        return None
    present = value.get("continuity_present")
    digests = value.get("continuity_digests")
    safe_present = (
        {field: present.get(field) is True for field in CONTINUITY_FIELDS} if isinstance(present, Mapping) else {}
    )
    safe_digests: dict[str, str | None] = {}
    if isinstance(digests, Mapping):
        for field in CONTINUITY_FIELDS:
            digest = digests.get(field)
            if isinstance(digest, str) and len(digest) == 64 and all(char in "0123456789abcdef" for char in digest):
                safe_digests[field] = digest
            else:
                safe_digests[field] = None
    route = value.get("selected_route")
    sanitized = {
        "version": value.get("version")
        if value.get("version") == GROK_PROMPT_CACHE_SUPPORTED_VERSION
        else GROK_PROMPT_CACHE_SUPPORTED_VERSION,
        "side_channel": value.get("side_channel") is True,
        "selected_route": route.strip()[:128] if isinstance(route, str) and route.strip() else None,
        "upstream_request_id": _bounded_id(value.get("upstream_request_id")),
        "provider_response_id": _bounded_id(value.get("provider_response_id")),
        "continuity_present": safe_present,
        "continuity_digests": safe_digests,
        "model_digest": _hex_digest(value.get("model_digest")),
        "tools_digest": _hex_digest(value.get("tools_digest")),
        "provider_diagnostic": _provider_diagnostic(value.get("provider_diagnostic")),
    }
    prefix = _sanitized_prefix(value)
    if prefix is not None:
        sanitized.update(prefix)
    return sanitized


def _hex_digest(value: Any) -> str | None:
    if isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value):
        return value
    return None


def _sanitized_prefix(value: Mapping[str, Any]) -> dict[str, Any] | None:
    """Keep prefix lists only when both are present and each entry is closed.

    A raw prompt string is not a 64-hex digest and is dropped. Types outside
    the D1-802 item vocabulary, including ``end_of_input``, are dropped.
    Order of surviving pairs is preserved. Absent lists stay omitted.
    """
    raw_types = value.get("prefix_item_types")
    raw_fingerprints = value.get("prefix_item_fingerprints")
    if not isinstance(raw_types, list) or not isinstance(raw_fingerprints, list):
        return None
    types: list[str] = []
    fingerprints: list[str] = []
    for raw_type, raw_fingerprint in zip(raw_types, raw_fingerprints, strict=False):
        digest = _hex_digest(raw_fingerprint)
        if digest is None or not isinstance(raw_type, str) or raw_type not in _ITEM_TYPE_VALUES:
            continue
        types.append(raw_type)
        fingerprints.append(digest)
    sanitized: dict[str, Any] = {
        "prefix_item_types": types,
        "prefix_item_fingerprints": fingerprints,
    }
    if value.get("prefix_truncated") is True:
        sanitized["prefix_truncated"] = True
    return sanitized


def attach_continuity_metadata(
    metadata: Mapping[str, Any] | None,
    continuity: Mapping[str, Any],
) -> dict[str, Any]:
    """Copy metadata and attach the safe continuity namespace.

    Raw header values are not accepted here. Callers pass the record from
    :func:`record_forwarded_continuity`.
    """
    updated = dict(metadata) if isinstance(metadata, Mapping) else {}
    sanitized = sanitize_grok_prompt_cache_namespace(continuity)
    if sanitized is None:
        return updated
    updated[GROK_PROMPT_CACHE_METADATA_KEY] = sanitized
    return updated


def sanitized_grok_prompt_cache_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a copy of metadata whose Grok namespace is the sanitized form.

    The input mapping is not mutated. A missing namespace is returned
    unchanged. A present but unsanitizable namespace is removed so a
    partial blob cannot reach the session-history merge.
    """
    updated = dict(metadata) if isinstance(metadata, Mapping) else {}
    if GROK_PROMPT_CACHE_METADATA_KEY not in updated:
        return updated
    sanitized = sanitize_grok_prompt_cache_namespace(updated.get(GROK_PROMPT_CACHE_METADATA_KEY))
    if sanitized is None:
        updated.pop(GROK_PROMPT_CACHE_METADATA_KEY, None)
        return updated
    updated[GROK_PROMPT_CACHE_METADATA_KEY] = sanitized
    return updated


__all__ = [
    "CACHE_READ_STATE_ABSENT",
    "CACHE_READ_STATE_EXPLICIT_ZERO",
    "CACHE_READ_STATE_POSITIVE",
    "CONTINUITY_FIELDS",
    "GROK_DROP_MAX_GAP_SECONDS_INCLUSIVE",
    "GROK_DROP_MIN_CACHED_TOKEN_LOSS_INCLUSIVE",
    "GROK_PROMPT_CACHE_METADATA_KEY",
    "PARTIAL_HIT_REASON",
    "attach_continuity_metadata",
    "classify_cache_read",
    "classify_grok_drop",
    "compare_continuity",
    "compare_prefix_and_routing",
    "evaluate_grok_drop_predicate",
    "is_request_level_cache_miss",
    "project_grok_drop",
    "record_forwarded_continuity",
    "sanitize_grok_prompt_cache_namespace",
    "sanitized_grok_prompt_cache_metadata",
    "summarize_cache_reuse",
]
