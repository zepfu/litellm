import json
import threading

from litellm.integrations.aawm_session_history import pc16_cache_comparison
from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
    bound_pc16_request,
    build_pc16_comparison,
    clear_pc16_predecessor_registry,
    digest_pc16_text,
    lookup_pc16_registered_predecessor,
    record_pc16_durable_acceptance,
    select_pc16_predecessor,
)

_RAW_MESSAGE = "RAW-PC16-MESSAGE-do-not-store-this-user-text"
_RAW_TOKEN = "Bearer pc16-raw-token-should-not-appear"
_RAW_API_KEY = "sk-pc16-raw-api-key-should-not-appear"
_RAW_USER = "pc16-user-label-alice@example.com"


def _attempt(attempt_id, *, messages, completed_at=100.0, **overrides):
    attempt = {
        "attempt_id": attempt_id,
        "accepted": True,
        "dispatch_kind": "primary",
        "terminal_outcome": "completed",
        "provider": "muse",
        "model": "muse-direct",
        "principal_digest": "principal-a",
        "account_scope_digest": "account-a",
        "environment": "alpha",
        "session_digest": "session-a",
        "instruction_digest": "instructions-a",
        "tools_digest": "tools-a",
        "cache_key_digest": "cache-a",
        "session_headers_digest": "headers-a",
        "settings_digest": "settings-a",
        "retention_digest": "retention-a",
        "message_fingerprint": list(messages),
        "completed_at": completed_at,
        "compaction": False,
        "ingress_fingerprint": None,
        "outbound_fingerprint": None,
    }
    attempt.update(overrides)
    return attempt


def test_matching_prefix_is_append_only_without_a_changed_position():
    prior = _attempt("prior", messages=["m0", "m1"], started_at=900.0, completed_at=1_000.0)
    current = _attempt(
        "current",
        messages=["m0", "m1", "m2"],
        started_at=6_000.0,
        completed_at=6_100.0,
        provider_reported_cause="provider_cache_debug",
    )

    comparison = build_pc16_comparison(current=current, predecessor=prior)

    assert comparison["availability"] == "available"
    assert comparison["reason"] is None
    assert comparison["predecessor_attempt_id"] == "prior"
    assert comparison["append_only"] is True
    assert comparison["first_changed_position"] is None
    assert comparison["matched_prior_length"] == 2
    assert comparison["gap_seconds"] == 5_000.0
    assert comparison["observed_difference"] is None
    assert comparison["provider_reported_cause"] == "provider_cache_debug"
    assert comparison["backend_placement"] == "unknown"
    assert comparison["ten_minute_convention_seconds"] == 600
    assert comparison["fields"]["instructions"] == "equal"
    assert comparison["fields"]["provider"] == "equal"


def test_changed_prefix_reports_the_first_changed_position():
    prior = _attempt("prior", messages=["m0", "m1", "m2"])
    current = _attempt("current", messages=["m0", "mx", "m2", "m3"])

    comparison = build_pc16_comparison(current=current, predecessor=prior)

    assert comparison["availability"] == "available"
    assert comparison["append_only"] is False
    assert comparison["first_changed_position"] == 1
    assert comparison["matched_prior_length"] == 1
    assert comparison["observed_difference"] == "prefix_changed"


def test_tool_cache_key_and_identity_differences():
    prior = _attempt("prior", messages=["m0"])
    tools = _attempt("tools", messages=["m0", "m1"], tools_digest="tools-b")
    cache_key = _attempt("cache", messages=["m0", "m1"], cache_key_digest="cache-b")
    provider = _attempt("provider", messages=["m0", "m1"], provider="nous")
    account = _attempt(
        "account",
        messages=["m0", "m1"],
        account_scope_digest="account-b",
    )
    settings = _attempt("settings", messages=["m0", "m1"], settings_digest="settings-b")

    tools_comparison = build_pc16_comparison(current=tools, predecessor=prior)
    cache_comparison = build_pc16_comparison(current=cache_key, predecessor=prior)
    provider_comparison = build_pc16_comparison(current=provider, predecessor=prior)
    account_comparison = build_pc16_comparison(current=account, predecessor=prior)
    settings_comparison = build_pc16_comparison(current=settings, predecessor=prior)

    assert tools_comparison["fields"]["tools"] == "changed"
    assert tools_comparison["observed_difference"] == "tool_or_key_changed"
    assert tools_comparison["append_only"] is True
    assert cache_comparison["fields"]["cache_key"] == "changed"
    assert cache_comparison["observed_difference"] == "tool_or_key_changed"
    assert provider_comparison["fields"]["provider"] == "changed"
    assert provider_comparison["fields"]["account"] == "equal"
    assert provider_comparison["observed_difference"] == "identity_changed"
    assert account_comparison["fields"]["account"] == "changed"
    assert account_comparison["observed_difference"] == "identity_changed"
    assert settings_comparison["fields"]["settings"] == "changed"
    assert settings_comparison["observed_difference"] == "settings_changed"
    assert (
        build_pc16_comparison(
            current=_attempt("added", messages=["m0"], session_headers_digest=None),
            predecessor=prior,
        )["fields"]["session_headers"]
        == "removed"
    )
    assert (
        build_pc16_comparison(
            current=_attempt("fresh", messages=["m0"], cache_key_digest="cache-new"),
            predecessor=_attempt("old", messages=["m0"], cache_key_digest=None),
        )["fields"]["cache_key"]
        == "new"
    )


def test_unavailable_scope_does_not_false_match_a_different_account_or_session():
    prior = _attempt("prior", messages=["m0", "m1"])
    other_account = _attempt(
        "other-account",
        messages=["m0", "m1", "m2"],
        account_scope_digest="account-b",
    )
    other_session = _attempt(
        "other-session",
        messages=["m0", "m1", "m2"],
        session_digest="session-b",
    )

    assert select_pc16_predecessor([prior, other_account], "other-account") is None
    assert select_pc16_predecessor([prior, other_session], "other-session") is None
    assert select_pc16_predecessor([prior, other_account], "missing") is None

    comparison = build_pc16_comparison(
        current=other_account,
        predecessor=prior,
        scope_ok=False,
    )

    assert comparison["availability"] == "unavailable"
    assert comparison["reason"] == "scope_mismatch"
    assert comparison["predecessor_attempt_id"] is None
    assert comparison["append_only"] is None
    assert comparison["first_changed_position"] is None
    assert comparison["matched_prior_length"] is None
    assert comparison["observed_difference"] is None
    assert comparison["gap_seconds"] is None


def test_retry_does_not_use_the_failed_attempt_as_predecessor():
    primary = _attempt("primary", messages=["m0"], completed_at=10.0)
    failed = _attempt(
        "failed",
        messages=["m0", "failed-body"],
        terminal_outcome="failed",
        completed_at=20.0,
    )
    completed_retry = _attempt(
        "completed-retry",
        messages=["m0", "retry-body"],
        dispatch_kind="retry",
        completed_at=30.0,
    )
    parallel = _attempt(
        "parallel",
        messages=["m0", "branch-body"],
        dispatch_kind="parallel_branch",
        completed_at=40.0,
    )
    current = _attempt(
        "current-retry",
        messages=["m0", "m1"],
        dispatch_kind="retry",
        completed_at=50.0,
    )
    attempts = [primary, failed, completed_retry, parallel, current]

    predecessor = select_pc16_predecessor(attempts, "current-retry")

    assert predecessor is not None
    assert predecessor["attempt_id"] == "primary"
    comparison = build_pc16_comparison(current=current, predecessor=predecessor)
    assert comparison["predecessor_attempt_id"] == "primary"
    assert comparison["append_only"] is True
    assert comparison["first_changed_position"] is None
    assert comparison["availability"] == "available"


def test_compaction_boundary():
    primary = _attempt("primary", messages=["m0"])
    compaction = _attempt(
        "compaction",
        messages=["summary"],
        compaction=True,
        completed_at=20.0,
    )
    current = _attempt("current", messages=["summary", "m1"], completed_at=30.0)

    assert select_pc16_predecessor([primary, compaction, current], "current") is None
    assert select_pc16_predecessor([primary, compaction], "compaction") is None

    from_nearer_prior = build_pc16_comparison(
        current=current,
        predecessor=None,
        nearer_rejected_reason="compaction_boundary",
    )
    current_compaction = build_pc16_comparison(
        current=compaction,
        predecessor=primary,
    )

    assert from_nearer_prior["availability"] == "unavailable"
    assert from_nearer_prior["reason"] == "compaction_boundary"
    assert from_nearer_prior["append_only"] is None
    assert current_compaction["availability"] == "unavailable"
    assert current_compaction["reason"] == "compaction_boundary"
    assert current_compaction["predecessor_attempt_id"] is None
    assert current_compaction["append_only"] is None


def test_ingress_versus_outbound_change():
    changed = _attempt(
        "changed",
        messages=["m0"],
        ingress_fingerprint=["in0", "in1", "in2"],
        outbound_fingerprint=["in0", "in1", "out2"],
    )
    identical = _attempt(
        "identical",
        messages=["m0"],
        ingress_fingerprint=["in0", "in1"],
        outbound_fingerprint=["in0", "in1"],
    )
    missing_outbound = _attempt(
        "missing-outbound",
        messages=["m0"],
        ingress_fingerprint=["in0"],
        outbound_fingerprint=None,
    )

    changed_comparison = build_pc16_comparison(
        current=changed,
        predecessor=_attempt("prior", messages=["m0"]),
    )
    identical_comparison = build_pc16_comparison(
        current=identical,
        predecessor=_attempt("prior", messages=["m0"]),
    )
    missing_comparison = build_pc16_comparison(
        current=missing_outbound,
        predecessor=_attempt("prior", messages=["m0"]),
    )

    assert changed_comparison["ingress_outbound"] == {
        "relation": "changed",
        "first_changed_position": 2,
    }
    assert identical_comparison["ingress_outbound"] == {
        "relation": "identical",
        "first_changed_position": None,
    }
    assert missing_comparison["ingress_outbound"] is None


def test_digest_output_contains_no_raw_message():
    digest = digest_pc16_text(_RAW_MESSAGE, scope="message")
    other_scope = digest_pc16_text(_RAW_MESSAGE, scope="instructions")
    bounded = bound_pc16_request(
        {
            "attempt_id": "bounded",
            "accepted": True,
            "dispatch_kind": "primary",
            "terminal_outcome": "completed",
            "provider": "muse",
            "model": "muse-direct",
            "environment": "alpha",
            "session": "session-raw-id",
            "account_scope": "account-raw-id",
            "messages": [{"role": "user", "content": _RAW_MESSAGE}],
            "tool_schemas": [{"name": "bash", "description": _RAW_MESSAGE}],
            "authorization": _RAW_TOKEN,
            "api_key": _RAW_API_KEY,
            "user_label": _RAW_USER,
            "session_headers": {"authorization": _RAW_TOKEN, "x-request": "keep"},
            "completed_at": 10,
        }
    )
    rendered = json.dumps(bounded, sort_keys=True)

    assert digest != _RAW_MESSAGE
    assert _RAW_MESSAGE not in digest
    assert len(digest) == 64
    assert digest != other_scope
    assert all(character in "0123456789abcdef" for character in digest)
    for secret in (_RAW_MESSAGE, _RAW_TOKEN, _RAW_API_KEY, _RAW_USER, "session-raw-id"):
        assert secret not in rendered
    assert "authorization" not in bounded
    assert "messages" not in bounded
    assert "tool_schemas" not in bounded
    assert "user_label" not in bounded
    assert bounded["message_fingerprint"]
    assert bounded["tools_digest"]
    assert _RAW_MESSAGE not in "".join(bounded["message_fingerprint"])


def test_diagnostic_error_does_not_raise():
    comparison = build_pc16_comparison(
        current=None,
        predecessor={"attempt_id": "prior", "message_fingerprint": ["m0"]},
        diagnostic_error="db down",
    )
    caused = build_pc16_comparison(
        current={"provider_reported_cause": "upstream said cache miss"},
        predecessor=None,
        diagnostic_error="comparison failed",
    )

    assert comparison["availability"] == "unavailable"
    assert comparison["reason"] == "diagnostic_failure"
    assert comparison["observed_difference"] is None
    assert comparison["append_only"] is None
    assert caused["reason"] == "diagnostic_failure"
    assert caused["provider_reported_cause"] == "upstream said cache miss"
    assert caused["observed_difference"] is None


def test_ingress_and_outbound_use_one_digest_domain():
    body = [{"role": "user", "content": _RAW_MESSAGE}]
    same = bound_pc16_request(
        {
            "attempt_id": "same-domain",
            "messages": body,
            "ingress": body,
            "outbound": body,
        }
    )
    changed = bound_pc16_request(
        {
            "attempt_id": "changed-domain",
            "messages": body,
            "ingress": body,
            "outbound": [{"role": "user", "content": "other-body"}],
        }
    )

    assert same["ingress_fingerprint"] == same["outbound_fingerprint"]
    assert changed["ingress_fingerprint"] != changed["outbound_fingerprint"]
    assert _RAW_MESSAGE not in json.dumps(same)


def test_fingerprint_over_the_retained_bound_is_unavailable():
    messages = [f"m{index}" for index in range(41)]
    comparison = build_pc16_comparison(
        current=_attempt("current", messages=messages),
        predecessor=_attempt("prior", messages=["m0"]),
    )

    assert comparison["availability"] == "unavailable"
    assert comparison["reason"] == "comparison_exceeded_bound"
    assert comparison["append_only"] is None
    assert comparison["predecessor_attempt_id"] is None
    assert comparison["matched_prior_length"] is None


def test_retention_expiry_stops_the_walk_before_an_older_candidate():
    expired = _attempt("expired", messages=["m0"], started_at=9.0, completed_at=10.0)
    expired["retention_expired"] = True
    current = _attempt("current", messages=["m0", "m1"], started_at=19.0, completed_at=20.0)
    older = _attempt("older", messages=["m0"], started_at=4.0, completed_at=5.0)

    assert select_pc16_predecessor([expired, current], "current") is None
    assert select_pc16_predecessor([older, expired, current], "current") is None
    comparison = build_pc16_comparison(
        current=current,
        predecessor=None,
        nearer_rejected_reason="retention_expired",
    )
    assert comparison["availability"] == "unavailable"
    assert comparison["reason"] == "retention_expired"
    assert comparison["append_only"] is None
    assert comparison["ten_minute_convention_seconds"] == 600


def _acceptance_record(
    attempt_id,
    *,
    start,
    end,
    messages,
    compaction=False,
    retention_expired=False,
    session="session-a",
):
    bounded = _attempt(
        attempt_id,
        messages=messages,
        started_at=start,
        completed_at=end,
        compaction=compaction,
        session_digest=session,
    )
    bounded["final_wire"] = True
    if retention_expired:
        bounded["retention_expired"] = True
    record = {
        "start_time": start,
        "metadata": {
            "pc16_cache_evidence_v1": {
                "terminal_outcome": "completed",
                "dispatch_kind": "primary",
                "bounded_attempt": bounded,
            }
        },
    }
    if end is not None:
        record["end_time"] = end
    return record


def test_removed_instruction_or_tool_is_material_and_missing_both_is_not():
    prior = _attempt("prior", messages=["m0"], started_at=1.0, completed_at=2.0)
    removed_instructions = _attempt(
        "removed-instructions",
        messages=["m0"],
        started_at=3.0,
        completed_at=4.0,
        instruction_digest=None,
    )
    removed_tools = _attempt(
        "removed-tools",
        messages=["m0"],
        started_at=3.0,
        completed_at=4.0,
        tools_digest=None,
    )
    removed_cache_key = _attempt(
        "removed-cache-key",
        messages=["m0"],
        started_at=3.0,
        completed_at=4.0,
        cache_key_digest=None,
    )
    both_missing = build_pc16_comparison(
        current=_attempt(
            "current-missing",
            messages=["m0"],
            started_at=3.0,
            completed_at=4.0,
            instruction_digest=None,
        ),
        predecessor=_attempt(
            "prior-missing",
            messages=["m0"],
            started_at=1.0,
            completed_at=2.0,
            instruction_digest=None,
        ),
    )

    instructions = build_pc16_comparison(current=removed_instructions, predecessor=prior)
    tools = build_pc16_comparison(current=removed_tools, predecessor=prior)
    cache_key = build_pc16_comparison(current=removed_cache_key, predecessor=prior)

    assert instructions["fields"]["instructions"] == "removed"
    assert instructions["observed_difference"] == "prefix_changed"
    assert tools["fields"]["tools"] == "removed"
    assert tools["observed_difference"] == "tool_or_key_changed"
    assert cache_key["fields"]["cache_key"] == "removed"
    assert cache_key["observed_difference"] == "tool_or_key_changed"
    assert both_missing["fields"]["instructions"] == "missing"
    assert both_missing["observed_difference"] is None


def test_gap_is_dispatch_start_minus_predecessor_completion():
    prior = _attempt("prior", messages=["m0"], started_at=10.0, completed_at=1_000.0)
    current = _attempt("current", messages=["m0", "m1"], started_at=1_100.0, completed_at=5_000.0)
    comparison = build_pc16_comparison(current=current, predecessor=prior)

    assert comparison["gap_seconds"] == 100.0
    assert comparison["availability"] == "available"

    no_completion = _attempt("open", messages=["m0"], started_at=30.0, completed_at=None)
    missing_completion = build_pc16_comparison(
        current=_attempt("later", messages=["m0", "m1"], started_at=40.0, completed_at=50.0),
        predecessor=no_completion,
    )
    assert missing_completion["gap_seconds"] is None

    wide_gap = build_pc16_comparison(
        current=_attempt("late", messages=["m0", "m1"], started_at=601.0, completed_at=700.0),
        predecessor=_attempt("early", messages=["m0"], started_at=0.0, completed_at=0.0),
    )
    assert select_pc16_predecessor(
        [
            _attempt("early", messages=["m0"], started_at=0.0, completed_at=0.0),
            _attempt("late", messages=["m0", "m1"], started_at=601.0, completed_at=700.0),
        ],
        "late",
    )["attempt_id"] == "early"
    assert wide_gap["availability"] == "available"
    assert wide_gap["gap_seconds"] == 601.0
    assert wide_gap["ten_minute_convention_seconds"] == 600


def test_missing_completion_is_not_a_warm_content_predecessor():
    clear_pc16_predecessor_registry()
    try:
        record_pc16_durable_acceptance(
            [
                _acceptance_record("older", start=10, end=20, messages=["m0"]),
                _acceptance_record("open", start=30, end=None, messages=["m0", "open"]),
            ]
        )
        current = _attempt("current", messages=["m0", "m1"], started_at=40.0, completed_at=50.0)
        chosen, reason = lookup_pc16_registered_predecessor(current)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "older"
        comparison = build_pc16_comparison(current=current, predecessor=chosen)
        assert comparison["predecessor_attempt_id"] == "older"
        assert comparison["gap_seconds"] == 20.0

        clear_pc16_predecessor_registry()
        record_pc16_durable_acceptance(
            [_acceptance_record("only-open", start=30, end=None, messages=["m0"])]
        )
        alone, alone_reason = lookup_pc16_registered_predecessor(current)
        assert alone is None
        assert alone_reason is None
        unavailable = build_pc16_comparison(current=current, predecessor=alone, nearer_rejected_reason=alone_reason)
        assert unavailable["availability"] == "unavailable"
        assert unavailable["reason"] == "missing_baseline"
        assert unavailable["gap_seconds"] is None
    finally:
        clear_pc16_predecessor_registry()


def _session_chain():
    return pc16_cache_comparison._PREDECESSOR_REGISTRY[("principal-a", "alpha", "session-a")]


def test_callback_end_does_not_replace_a_bounded_completion():
    clear_pc16_predecessor_registry()
    try:
        late_end = _acceptance_record("bounded", start=10, end=20, messages=["m0"])
        late_end["end_time"] = 40
        record_pc16_durable_acceptance([late_end])
        stored = next(item for item in _session_chain() if item.get("attempt_id") == "bounded")
        assert stored["started_at"] == 10.0
        assert stored["completed_at"] == 20.0
        at_30 = _attempt("lookup-30", messages=["m0", "now"], started_at=30.0, completed_at=31.0)
        chosen, reason = lookup_pc16_registered_predecessor(at_30)
        assert reason is None
        assert chosen is not None and chosen["attempt_id"] == "bounded"
        assert chosen["completed_at"] == 20.0
        compared = build_pc16_comparison(current=at_30, predecessor=chosen, nearer_rejected_reason=reason)
        assert compared["availability"] == "available"
        assert compared["predecessor_attempt_id"] == "bounded"
        assert compared["gap_seconds"] == 10.0
    finally:
        clear_pc16_predecessor_registry()


def test_explicit_null_completion_is_not_filled_from_the_callback_end():
    clear_pc16_predecessor_registry()
    try:
        explicit_null = _acceptance_record("open", start=10, end=None, messages=["m0"])
        explicit_null["end_time"] = 15
        bounded = explicit_null["metadata"]["pc16_cache_evidence_v1"]["bounded_attempt"]
        assert bounded["completed_at"] is None
        record_pc16_durable_acceptance([explicit_null])
        assert ("principal-a", "alpha", "session-a") not in pc16_cache_comparison._PREDECESSOR_REGISTRY
        after_open = _attempt("after-open", messages=["m0", "now"], started_at=20.0, completed_at=21.0)
        chosen, reason = lookup_pc16_registered_predecessor(after_open)
        assert chosen is None
        assert reason is None
    finally:
        clear_pc16_predecessor_registry()


def test_matching_bounded_and_record_clocks_select_that_predecessor():
    clear_pc16_predecessor_registry()
    try:
        matched = _acceptance_record("matched", start=10, end=20, messages=["m0"])
        record_pc16_durable_acceptance([matched])
        current = _attempt("lookup-matched", messages=["m0", "now"], started_at=30.0, completed_at=31.0)
        chosen, reason = lookup_pc16_registered_predecessor(current)
        assert reason is None
        assert chosen is not None and chosen["attempt_id"] == "matched"
        assert chosen["started_at"] == 10.0
        assert chosen["completed_at"] == 20.0
    finally:
        clear_pc16_predecessor_registry()


def test_absent_bounded_clocks_use_the_record_times():
    clear_pc16_predecessor_registry()
    try:
        absent = _acceptance_record("filled", start=10, end=20, messages=["m0"])
        absent_bounded = absent["metadata"]["pc16_cache_evidence_v1"]["bounded_attempt"]
        absent_bounded.pop("started_at")
        absent_bounded.pop("completed_at")
        record_pc16_durable_acceptance([absent])
        stored = next(item for item in _session_chain() if item.get("attempt_id") == "filled")
        assert stored["started_at"] == 10.0
        assert stored["completed_at"] == 20.0
        filled_lookup = _attempt("lookup-filled", messages=["m0", "now"], started_at=30.0, completed_at=31.0)
        chosen, reason = lookup_pc16_registered_predecessor(filled_lookup)
        assert reason is None
        assert chosen is not None and chosen["attempt_id"] == "filled"
    finally:
        clear_pc16_predecessor_registry()


def test_explicit_null_start_is_not_filled_from_the_record_start():
    clear_pc16_predecessor_registry()
    try:
        null_start = _acceptance_record("null-start", start=None, end=20, messages=["m0"])
        null_start["start_time"] = 50
        null_start["end_time"] = 40
        record_pc16_durable_acceptance([null_start])
        stored = next(item for item in _session_chain() if item.get("attempt_id") == "null-start")
        assert stored["started_at"] is None
        assert stored["completed_at"] == 20.0
        at_30 = _attempt("lookup-null-start", messages=["m0", "now"], started_at=30.0, completed_at=31.0)
        chosen, reason = lookup_pc16_registered_predecessor(at_30)
        assert reason is None
        assert chosen is not None and chosen["attempt_id"] == "null-start"
        assert chosen["completed_at"] == 20.0
    finally:
        clear_pc16_predecessor_registry()


def test_retention_expired_registry_predecessor_stops_before_an_older_attempt():
    clear_pc16_predecessor_registry()
    try:
        record_pc16_durable_acceptance(
            [
                _acceptance_record("older", start=1, end=5, messages=["m0"]),
                _acceptance_record("expired", start=6, end=10, messages=["m0"], retention_expired=True),
            ]
        )
        current = _attempt("current", messages=["m0", "m1"], started_at=20.0, completed_at=21.0)
        chosen, reason = lookup_pc16_registered_predecessor(current)
        assert chosen is None
        assert reason == "retention_expired"
        comparison = build_pc16_comparison(
            current=current,
            predecessor=chosen,
            nearer_rejected_reason=reason,
        )
        assert comparison["reason"] == "retention_expired"
        assert comparison["predecessor_attempt_id"] is None
        assert comparison["gap_seconds"] is None
    finally:
        clear_pc16_predecessor_registry()


def test_predecessor_chain_keeps_newest_eligible_and_compaction_boundary():
    clear_pc16_predecessor_registry()
    try:
        record_pc16_durable_acceptance(
            [
                _acceptance_record("old", start=1, end=2, messages=["old"]),
                _acceptance_record("compact", start=3, end=4, messages=["summary"], compaction=True),
            ]
        )
        bound = pc16_cache_comparison._PREDECESSOR_CHAIN_BOUND
        newest_id = None
        for index in range(bound + 5):
            newest_id = f"new-{index}"
            record_pc16_durable_acceptance(
                [
                    _acceptance_record(
                        newest_id,
                        start=10 + index,
                        end=11 + index,
                        messages=["m0", str(index)],
                    )
                ]
            )
        chain = pc16_cache_comparison._PREDECESSOR_REGISTRY[("principal-a", "alpha", "session-a")]
        eligible = [item for item in chain if item.get("compaction") is not True]
        assert len(eligible) <= bound
        assert len(chain) <= bound + 1
        assert any(item.get("attempt_id") == "compact" for item in chain)
        assert all(item.get("attempt_id") != "old" for item in chain)
        assert all(item.get("attempt_id") != "new-0" for item in chain)
        current = _attempt("now", messages=["m0", "tail"], started_at=10_000.0, completed_at=10_001.0)
        chosen, reason = lookup_pc16_registered_predecessor(current)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == newest_id
        comparison = build_pc16_comparison(current=current, predecessor=chosen)
        assert comparison["predecessor_attempt_id"] == newest_id
        assert comparison["gap_seconds"] == 10_000.0 - (11 + bound + 4)
        assert comparison["ten_minute_convention_seconds"] == 600
    finally:
        clear_pc16_predecessor_registry()


def test_unstamped_compaction_keeps_later_stamped_predecessors():
    clear_pc16_predecessor_registry()
    try:
        record_pc16_durable_acceptance(
            [
                _acceptance_record("s1", start=10, end=11, messages=["m0"]),
                _acceptance_record("s2", start=20, end=21, messages=["m0", "m1"]),
                _acceptance_record(
                    "compact",
                    start=None,
                    end=None,
                    messages=["summary"],
                    compaction=True,
                ),
                _acceptance_record("p1", start=30, end=31, messages=["m0", "m1", "p1"]),
                _acceptance_record("p2", start=40, end=41, messages=["m0", "m1", "p1", "p2"]),
                _acceptance_record("p3", start=50, end=51, messages=["m0", "m1", "p1", "p2", "p3"]),
            ]
        )
        first_later = _attempt("after-compact", messages=["m0", "m1", "p1", "x"], started_at=30.0, completed_at=31.0)
        chosen, reason = lookup_pc16_registered_predecessor(first_later)
        assert chosen is None
        assert reason == "compaction_boundary"
        comparison = build_pc16_comparison(
            current=first_later,
            predecessor=chosen,
            nearer_rejected_reason=reason,
        )
        assert comparison["reason"] == "compaction_boundary"

        second = _attempt("read-p2", messages=["m0", "m1", "p1", "p2", "x"], started_at=40.0, completed_at=41.0)
        chosen, reason = lookup_pc16_registered_predecessor(second)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "p1"
        assert build_pc16_comparison(current=second, predecessor=chosen)["predecessor_attempt_id"] == "p1"

        third = _attempt("read-p3", messages=["m0", "tail"], started_at=50.0, completed_at=51.0)
        chosen, reason = lookup_pc16_registered_predecessor(third)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "p2"

        fourth = _attempt("read-after-p3", messages=["m0", "tail"], started_at=60.0, completed_at=61.0)
        chosen, reason = lookup_pc16_registered_predecessor(fourth)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "p3"
        assert build_pc16_comparison(current=fourth, predecessor=chosen)["reason"] is None

        record_pc16_durable_acceptance(
            [_acceptance_record("late-older", start=15, end=16, messages=["m0", "late"])]
        )
        blocked = _attempt("between", messages=["m0", "between"], started_at=25.0, completed_at=26.0)
        chosen, reason = lookup_pc16_registered_predecessor(blocked)
        assert chosen is None
        assert reason == "compaction_boundary"

        clear_pc16_predecessor_registry()
        record_pc16_durable_acceptance(
            [
                _acceptance_record("newer-stamped", start=20, end=21, messages=["m0", "new"]),
                _acceptance_record("older-stamped", start=10, end=11, messages=["m0", "old"]),
            ]
        )
        current = _attempt("after-both", messages=["m0", "current"], started_at=30.0, completed_at=31.0)
        chosen, reason = lookup_pc16_registered_predecessor(current)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "newer-stamped"
    finally:
        clear_pc16_predecessor_registry()


def test_unstamped_compaction_on_empty_chain_does_not_cross_to_a_delayed_send():
    clear_pc16_predecessor_registry()
    try:
        record_pc16_durable_acceptance(
            [
                _acceptance_record(
                    "compact",
                    start=None,
                    end=None,
                    messages=["summary"],
                    compaction=True,
                )
            ]
        )
        record_pc16_durable_acceptance(
            [_acceptance_record("pre-boundary", start=10, end=11, messages=["m0", "late"])]
        )
        current = _attempt("later", messages=["m0", "late", "now"], started_at=900.0, completed_at=901.0)
        chosen, reason = lookup_pc16_registered_predecessor(current)
        assert chosen is None
        assert reason == "compaction_boundary"
        comparison = build_pc16_comparison(
            current=current,
            predecessor=chosen,
            nearer_rejected_reason=reason,
        )
        assert comparison["availability"] == "unavailable"
        assert comparison["reason"] == "compaction_boundary"
        assert comparison["predecessor_attempt_id"] is None
        assert comparison["reason"] != "retention_expired"

        record_pc16_durable_acceptance(
            [
                _acceptance_record(
                    "stamped-boundary",
                    start=30,
                    end=31,
                    messages=["summary", "stamped"],
                    compaction=True,
                ),
                _acceptance_record("post-a", start=40, end=41, messages=["m0", "post-a"]),
                _acceptance_record("post-b", start=60, end=61, messages=["m0", "post-a", "post-b"]),
            ]
        )
        chain = pc16_cache_comparison._PREDECESSOR_REGISTRY[("principal-a", "alpha", "session-a")]
        ordered_ids = [
            item.get("attempt_id")
            for item in sorted(chain, key=pc16_cache_comparison._attempt_sort_key)
            if isinstance(item, dict)
        ]
        post_a_index = ordered_ids.index("post-a")
        assert ordered_ids.index("post-b") > post_a_index
        assert "compact" not in ordered_ids[post_a_index:]
        assert "pre-boundary" not in ordered_ids[post_a_index:]

        at_50 = _attempt("lookup-50", messages=["m0", "post-a", "now"], started_at=50.0, completed_at=51.0)
        chosen, reason = lookup_pc16_registered_predecessor(at_50)
        assert reason is None and chosen is not None and chosen["attempt_id"] == "post-a"
        compared = build_pc16_comparison(current=at_50, predecessor=chosen, nearer_rejected_reason=reason)
        assert compared["availability"] == "available" and compared["reason"] is None
        assert compared["predecessor_attempt_id"] == "post-a"

        at_70 = _attempt(
            "lookup-70",
            messages=["m0", "post-a", "post-b", "now"],
            started_at=70.0,
            completed_at=71.0,
        )
        chosen, reason = lookup_pc16_registered_predecessor(at_70)
        assert reason is None and chosen is not None and chosen["attempt_id"] == "post-b"
        compared = build_pc16_comparison(current=at_70, predecessor=chosen, nearer_rejected_reason=reason)
        assert compared["availability"] == "available" and compared["reason"] is None
        assert compared["predecessor_attempt_id"] == "post-b"

        clear_pc16_predecessor_registry()
        record_pc16_durable_acceptance(
            [
                _acceptance_record("anchor", start=10, end=11, messages=["m0"]),
                _acceptance_record(
                    "compact-after-stamp",
                    start=None,
                    end=None,
                    messages=["summary"],
                    compaction=True,
                ),
                _acceptance_record("post-a", start=100, end=101, messages=["m0", "a"]),
                _acceptance_record("post-b", start=200, end=201, messages=["m0", "a", "b"]),
            ]
        )
        post_current = _attempt(
            "post-current",
            messages=["m0", "a", "b", "c"],
            started_at=300.0,
            completed_at=301.0,
        )
        chosen, reason = lookup_pc16_registered_predecessor(post_current)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "post-b"
        matched = build_pc16_comparison(current=post_current, predecessor=chosen, nearer_rejected_reason=reason)
        assert matched["availability"] == "available"
        assert matched["predecessor_attempt_id"] == "post-b"
        assert matched["reason"] is None
    finally:
        clear_pc16_predecessor_registry()


def test_truncated_prefix_makes_oldest_retained_followup_unknown():
    clear_pc16_predecessor_registry()
    try:
        record_pc16_durable_acceptance([_acceptance_record("only", start=1, end=2, messages=["m0"])])
        first = _attempt("second", messages=["m0", "m1"], started_at=3.0, completed_at=4.0)
        chosen, reason = lookup_pc16_registered_predecessor(first)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "only"
        assert first["_pc16_first_followup"] is True
        assert first["_pc16_chain_truncated"] is False

        clear_pc16_predecessor_registry()
        total = pc16_cache_comparison._PREDECESSOR_CHAIN_BOUND + 6
        for index in range(total):
            record_pc16_durable_acceptance(
                [
                    _acceptance_record(
                        f"a{index}",
                        start=100 + (index * 10),
                        end=105 + (index * 10),
                        messages=["m0", str(index)],
                    )
                ]
            )
        chain = pc16_cache_comparison._PREDECESSOR_REGISTRY[("principal-a", "alpha", "session-a")]
        assert len(chain) == pc16_cache_comparison._PREDECESSOR_CHAIN_BOUND
        assert all(item.get("attempt_id") != "a0" for item in chain)
        assert any(item.get("attempt_id") == "a6" for item in chain)
        assert any(item.get("_pc16_chain_truncated") is True for item in chain)

        oldest = _attempt("select-a6", messages=["m0", "select"], started_at=165.0, completed_at=166.0)
        chosen, reason = lookup_pc16_registered_predecessor(oldest)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "a6"
        assert oldest["_pc16_first_followup"] is None
        assert oldest["_pc16_chain_truncated"] is True

        latest = _attempt(
            "select-newest",
            messages=["m0", "newest"],
            started_at=100 + (total * 10),
            completed_at=101 + (total * 10),
        )
        chosen, reason = lookup_pc16_registered_predecessor(latest)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == f"a{total - 1}"
        assert latest["_pc16_first_followup"] is False
        assert latest["_pc16_chain_truncated"] is True
    finally:
        clear_pc16_predecessor_registry()


def test_registry_key_bound_evicts_oldest_acceptance_not_newest_clock():
    clear_pc16_predecessor_registry()
    try:
        bound = pc16_cache_comparison._PREDECESSOR_REGISTRY_KEY_BOUND
        record_pc16_durable_acceptance(
            [_acceptance_record("fresh", start=50_000, end=50_001, messages=["m0"], session="fresh-clock")]
        )
        for index in range(bound - 1):
            record_pc16_durable_acceptance(
                [
                    _acceptance_record(
                        f"old-{index}",
                        start=1 + index,
                        end=1.5 + index,
                        messages=["m0"],
                        session=f"old-clock-{index}",
                    )
                ]
            )
        assert len(pc16_cache_comparison._PREDECESSOR_REGISTRY) == bound
        record_pc16_durable_acceptance(
            [_acceptance_record("newcomer", start=2, end=2.5, messages=["m0"], session="newcomer")]
        )
        registry = pc16_cache_comparison._PREDECESSOR_REGISTRY
        assert len(registry) == bound
        assert ("principal-a", "alpha", "fresh-clock") not in registry
        assert ("principal-a", "alpha", "old-clock-0") in registry
        assert ("principal-a", "alpha", "newcomer") in registry

        record_pc16_durable_acceptance(
            [_acceptance_record("old-refresh", start=3, end=3.5, messages=["m0", "again"], session="old-clock-0")]
        )
        record_pc16_durable_acceptance(
            [_acceptance_record("newer", start=4, end=4.5, messages=["m0"], session="newer")]
        )
        registry = pc16_cache_comparison._PREDECESSOR_REGISTRY
        assert ("principal-a", "alpha", "old-clock-0") in registry
        assert ("principal-a", "alpha", "old-clock-1") not in registry
        assert ("principal-a", "alpha", "newer") in registry
        assert len(registry) == bound

        evicted = _attempt(
            "evicted-current",
            messages=["m0", "x"],
            started_at=60_000.0,
            completed_at=60_001.0,
            session_digest="fresh-clock",
        )
        chosen, reason = lookup_pc16_registered_predecessor(evicted)
        assert chosen is None
        assert reason is None
        assert (
            build_pc16_comparison(current=evicted, predecessor=chosen, nearer_rejected_reason=reason)["reason"]
            == "missing_baseline"
        )

        retained = _attempt(
            "retained-current",
            messages=["m0", "x"],
            started_at=10.0,
            completed_at=11.0,
            session_digest="old-clock-0",
        )
        chosen, reason = lookup_pc16_registered_predecessor(retained)
        assert reason is None
        assert chosen is not None
        assert chosen["attempt_id"] == "old-refresh"
    finally:
        clear_pc16_predecessor_registry()


def test_concurrent_fallback_hmac_key_is_shared(monkeypatch):
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    previous_key = pc16_cache_comparison._hmac_key_cache
    previous_pid = pc16_cache_comparison._hmac_key_pid
    pc16_cache_comparison._hmac_key_cache = None
    pc16_cache_comparison._hmac_key_pid = None
    minted = []
    minted_lock = threading.Lock()
    started = threading.Barrier(2)
    real_token_bytes = pc16_cache_comparison.secrets.token_bytes

    def slow_token_bytes(nbytes):
        key = real_token_bytes(nbytes)
        with minted_lock:
            minted.append(key)
        threading.Event().wait(0.05)
        return key

    monkeypatch.setattr(pc16_cache_comparison.secrets, "token_bytes", slow_token_bytes)
    digests = []
    digest_lock = threading.Lock()

    def worker():
        started.wait(timeout=5)
        digest = digest_pc16_text("same-pc16-text", scope="message")
        with digest_lock:
            digests.append(digest)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert all(not thread.is_alive() for thread in threads)
        assert len(minted) == 1
        assert len(digests) == 2
        assert digests[0] == digests[1]
    finally:
        pc16_cache_comparison._hmac_key_cache = previous_key
        pc16_cache_comparison._hmac_key_pid = previous_pid
