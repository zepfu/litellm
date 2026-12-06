"""Pure comparison of an ordered fingerprint vector against a baseline.

Comparison is deterministic, performs no I/O, and produces only closed safe
metadata. Equality evidence describes the submitted prefix; it never claims
knowledge of provider-internal cache decisions.
"""

from __future__ import annotations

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


def _changed_domains(prior: PromptSnapshot, current: PromptSnapshot) -> tuple[FingerprintDomain, ...]:
    prior_settings = prior.settings_map
    current_settings = current.settings_map
    return tuple(domain for domain in SETTING_DOMAINS if prior_settings.get(domain) != current_settings.get(domain))


def compare_snapshots(prior: PromptSnapshot, current: PromptSnapshot) -> PromptComparison:
    """Compare the current ordered items against a baseline snapshot.

    Both snapshots must come from the same scope and key epoch. Callers own
    those checks (see :func:`build_comparison`); this function only performs
    the prefix comparison once they hold.
    """
    matched = 0
    for prior_fp, current_fp in zip(
        prior.item_fingerprints,
        current.item_fingerprints,
        strict=False,
    ):
        if prior_fp != current_fp:
            break
        matched += 1

    prior_len = len(prior.item_fingerprints)
    current_len = len(current.item_fingerprints)
    # ``settings_changed`` reports every changed domain including the
    # whole-body domains so operators can see that the submitted body
    # differs. ``append_only`` describes the ordered input independently.
    settings_changed = _changed_domains(prior, current)

    if matched == prior_len and matched == current_len:
        relation = ComparisonRelation.IDENTICAL
    elif matched == prior_len and current_len > prior_len:
        relation = ComparisonRelation.APPENDED
    elif matched == current_len and prior_len > current_len:
        relation = ComparisonRelation.TRUNCATED
    else:
        relation = ComparisonRelation.CHANGED

    first_changed_index: int | None = None
    prior_item_type: InputItemType | None = None
    current_item_type: InputItemType | None = None
    if relation is ComparisonRelation.CHANGED:
        first_changed_index = matched
        prior_item_type = prior.item_types[matched]
        current_item_type = current.item_types[matched]
    elif relation is ComparisonRelation.APPENDED:
        first_changed_index = matched
        prior_item_type = InputItemType.END_OF_INPUT
        current_item_type = current.item_types[matched]
    elif relation is ComparisonRelation.TRUNCATED:
        first_changed_index = matched
        prior_item_type = prior.item_types[matched]
        current_item_type = InputItemType.END_OF_INPUT

    # ``append_only`` describes ordered input reuse only. Settings changes are
    # reported independently through ``settings_changed``.
    append_only = matched == prior_len and current_len >= prior_len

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
    prior: PromptSnapshot | None,
    current: PromptSnapshot | None,
    *,
    prior_unavailable_reason: ComparisonUnavailableReason | None = None,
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
    if prior.encoding_version != current.encoding_version:
        return cold_comparison(
            ComparisonAvailability.INCOMPATIBLE,
            ComparisonUnavailableReason.ENCODING_MISMATCH,
        )
    if prior.key_epoch != current.key_epoch:
        return cold_comparison(
            ComparisonAvailability.INCOMPATIBLE,
            ComparisonUnavailableReason.KEY_EPOCH_MISMATCH,
        )
    if prior.scope != current.scope:
        return cold_comparison(
            ComparisonAvailability.INCOMPATIBLE,
            ComparisonUnavailableReason.SCOPE_MISMATCH,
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
        ComparisonUnavailableReason.SCOPE_MISMATCH,
    }:
        return ComparisonAvailability.INCOMPATIBLE
    return ComparisonAvailability.UNAVAILABLE
