import json

from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
    bound_pc16_request,
    build_pc16_comparison,
    digest_pc16_text,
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
    prior = _attempt("prior", messages=["m0", "m1"], completed_at=1_000.0)
    current = _attempt(
        "current",
        messages=["m0", "m1", "m2"],
        completed_at=6_000.0,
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
        == "missing"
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


def test_retention_expiry_is_not_the_content_predecessor_when_it_is_the_only_candidate():
    expired = _attempt("expired", messages=["m0"], completed_at=10.0)
    expired["retention_expired"] = True
    current = _attempt("current", messages=["m0", "m1"], completed_at=20.0)
    older = _attempt("older", messages=["m0"], completed_at=5.0)

    assert select_pc16_predecessor([expired, current], "current") is None
    kept = select_pc16_predecessor([older, expired, current], "current")
    assert kept is not None
    assert kept["attempt_id"] == "older"
    comparison = build_pc16_comparison(
        current=current,
        predecessor=None,
        nearer_rejected_reason="retention_expired",
    )
    assert comparison["availability"] == "unavailable"
    assert comparison["reason"] == "retention_expired"
    assert comparison["append_only"] is None
