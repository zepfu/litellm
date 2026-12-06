"""Pure comparison of an ordered fingerprint vector against a baseline.

Comparison is deterministic, performs no I/O, and produces only closed safe
metadata. Equality evidence describes the submitted prefix; it never claims
knowledge of provider-internal cache decisions.
"""

from __future__ import annotations

from typing import Optional

from .types import (
    SETTING_DOMAINS,
    ComparisonAvailability,
    ComparisonRelation,
    ComparisonUnavailableReason,
    FingerprintDomain,
    InputItemType,
    PromptComparison,
    PromptSnapshot,
)

# Whole-body domains always change when ordered items change. They are
# reported for completeness but are not cache-affecting settings, so they
# never by themselves make a request non-append-only.
_NON_CACHE_SETTING_DOMAINS = frozenset(
    {FingerprintDomain.RESIDUAL_ENVELOPE, FingerprintDomain.PREPARED_BODY}
)


def cold_comparison(
    availability: ComparisonAvailability,
    reason: ComparisonUnavailableReason,
) -> PromptComparison:
    """Build an explicit cold-state comparison (no relation, no match count)."""
    return PromptComparison(
        availability=availability,
        unavailable_reason=reason,
        matched_prior_item_count=None,
        relation=None,
        append_only=None,
        first_changed_index=None,
        prior_item_type=None,
        current_item_type=None,
        settings_changed=(),
    )


def _changed_domains(
    prior: PromptSnapshot, current: PromptSnapshot
) -> tuple[FingerprintDomain, ...]:
    prior_settings = prior.settings_map
    current_settings = current.settings_map
    return tuple(
        domain
        for domain in SETTING_DOMAINS
        if prior_settings.get(domain) != current_settings.get(domain)
    )


def _cache_affecting_changed(
    changed: tuple[FingerprintDomain, ...]
) -> tuple[FingerprintDomain, ...]:
    return tuple(
        domain for domain in changed if domain not in _NON_CACHE_SETTING_DOMAINS
    )


def compare_snapshots(prior: PromptSnapshot, current: PromptSnapshot) -> PromptComparison:
    """Compare the current ordered items against a baseline snapshot.

    Both snapshots must come from the same scope and key epoch. Callers own
    those checks (see :func:`build_comparison`); this function only performs
    the prefix comparison once they hold.
    """
    matched = 0
    for prior_fp, current_fp in zip(prior.item_fingerprints, current.item_fingerprints):
        if prior_fp != current_fp:
            break
        matched += 1

    prior_len = len(prior.item_fingerprints)
    current_len = len(current.item_fingerprints)
    # ``settings_changed`` reports every changed domain including the
    # whole-body domains so operators can see that the submitted body
    # differs. ``append_only`` below considers only cache-affecting settings.
    settings_changed = _changed_domains(prior, current)

    if matched == prior_len and matched == current_len:
        relation = ComparisonRelation.IDENTICAL
    elif matched == prior_len and current_len > prior_len:
        relation = ComparisonRelation.APPENDED
    elif matched == current_len and prior_len > current_len:
        relation = ComparisonRelation.TRUNCATED
    else:
        relation = ComparisonRelation.CHANGED

    first_changed_index: Optional[int] = None
    prior_item_type: Optional[InputItemType] = None
    current_item_type: Optional[InputItemType] = None
    if relation is ComparisonRelation.CHANGED:
        first_changed_index = matched
        prior_item_type = prior.item_types[matched]
        current_item_type = current.item_types[matched]
    # ``truncated`` and ``appended`` are pure prefix relations with no
    # differing item position; their first-change position is null.

    # ``append_only`` reports whether every prior item still matches at the
    # same zero-based position and no cache-affecting setting changed. It is
    # ``True`` for identical and appended bodies with unchanged settings, and
    # ``False`` for changed/truncated relations or any settings change.
    append_only = (
        matched == prior_len
        and current_len >= prior_len
        and not _cache_affecting_changed(settings_changed)
    )

    return PromptComparison(
        availability=ComparisonAvailability.AVAILABLE,
        unavailable_reason=None,
        matched_prior_item_count=matched,
        relation=relation,
        append_only=append_only,
        first_changed_index=first_changed_index,
        prior_item_type=prior_item_type,
        current_item_type=current_item_type,
        settings_changed=settings_changed,
    )


def build_comparison(
    prior: Optional[PromptSnapshot],
    current: Optional[PromptSnapshot],
    *,
    prior_unavailable_reason: Optional[ComparisonUnavailableReason] = None,
) -> PromptComparison:
    """Compare two snapshots, degrading to an explicit cold state.

    ``prior`` is the stored baseline; ``current`` is the freshly built
    snapshot. ``prior_unavailable_reason`` carries a coordinator-reported
    cold reason (for example ``no_baseline`` or ``overlapping_candidates``)
    when there is no comparable baseline.
    """
    if prior_unavailable_reason is not None:
        return cold_comparison(
            _availability_for_reason(prior_unavailable_reason),
            prior_unavailable_reason,
        )
    if current is None:
        return cold_comparison(
            ComparisonAvailability.UNAVAILABLE,
            ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
        )
    if prior is None:
        return cold_comparison(
            ComparisonAvailability.MISSING,
            ComparisonUnavailableReason.NO_BASELINE,
        )
    if (
        prior.encoding_version != current.encoding_version
        or prior.key_epoch != current.key_epoch
    ):
        return cold_comparison(
            ComparisonAvailability.INCOMPATIBLE,
            ComparisonUnavailableReason.KEY_EPOCH_MISMATCH,
        )
    if prior.scope != current.scope:
        return cold_comparison(
            ComparisonAvailability.INCOMPATIBLE,
            ComparisonUnavailableReason.KEY_EPOCH_MISMATCH,
        )
    return compare_snapshots(prior, current)


def _availability_for_reason(
    reason: ComparisonUnavailableReason,
) -> ComparisonAvailability:
    if reason in {
        ComparisonUnavailableReason.NO_BASELINE,
        ComparisonUnavailableReason.PREDECESSOR_FENCED,
    }:
        return ComparisonAvailability.MISSING
    if reason is ComparisonUnavailableReason.OVERLAPPING_CANDIDATES:
        return ComparisonAvailability.AMBIGUOUS
    if reason in {
        ComparisonUnavailableReason.KEY_EPOCH_MISMATCH,
        ComparisonUnavailableReason.ENCODING_MISMATCH,
    }:
        return ComparisonAvailability.INCOMPATIBLE
    return ComparisonAvailability.UNAVAILABLE
