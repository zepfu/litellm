"""PC16 workload, attempt, and phase classification."""

from __future__ import annotations

import pytest

from litellm.integrations.aawm_session_history.pc16_cache_classification import (
    build_pc16_classification,
    classify_pc16_historical,
)


def _generation(**overrides: object) -> dict:
    base: dict = {
        "attempt_id": "attempt-1",
        "terminal_outcome": "completed",
        "logical_request_id": "logical-1",
    }
    base.update(overrides)
    return build_pc16_classification(**base)


@pytest.mark.parametrize("header_value", ["1", 1])
def test_should_classify_exact_validation_header_as_validation(header_value: object) -> None:
    result = _generation(headers={"x-aawm-cache-validation": header_value})
    assert result["validation_marker"] == "present"
    assert result["workload"] == "validation"
    assert result["workload_source"] == "ingress"
    assert result["workload_reason"] == "validation_marker"
    assert result["workload_confidence"] is None
    assert "x-aawm-cache-validation" not in result


def test_should_let_validation_marker_win_over_ordinary_launch() -> None:
    result = build_pc16_classification(
        headers={"X-AAWM-Cache-Validation": "1"},
        launch_workload="ordinary",
        attempt_id="attempt-1",
        terminal_outcome="completed",
    )
    assert result["workload"] == "validation"
    assert result["workload_source"] == "ingress"
    assert result["validation_marker"] == "present"
    assert result["workload_confidence"] is None


@pytest.mark.parametrize(
    "headers",
    [
        None,
        {},
        {"x-aawm-cache-validation": "0"},
        {"x-aawm-cache-validation": 0},
        {"x-aawm-cache-validation": True},
        {"x-aawm-cache-validation": "01"},
        {"authorization": "1"},
    ],
)
def test_should_treat_absent_or_other_header_as_unmodified_client(headers: object) -> None:
    result = _generation(headers=headers)
    assert result["validation_marker"] == "absent"
    assert result["workload"] == "unknown"
    assert result["workload_source"] == "absent"
    assert result["workload"] != "validation"


def test_should_not_store_the_raw_validation_header() -> None:
    result = build_pc16_classification(
        headers={
            "x-aawm-cache-validation": "1",
            "authorization": "secret-token",
        }
    )
    rendered = repr(result)
    assert "secret-token" not in rendered
    assert "authorization" not in rendered
    assert "x-aawm-cache-validation" not in rendered


def test_should_require_explicit_ordinary_and_not_infer_it_from_attempt_id() -> None:
    from_launch = build_pc16_classification(
        launch_workload="ordinary",
        attempt_id="attempt-1",
        terminal_outcome="completed",
    )
    from_flag = build_pc16_classification(
        is_ordinary=True,
        attempt_id="attempt-1",
        terminal_outcome="completed",
    )
    attempt_only = build_pc16_classification(
        attempt_id="attempt-1",
        terminal_outcome="completed",
        logical_request_id="logical-1",
    )
    assert from_launch["workload"] == "ordinary"
    assert from_launch["workload_source"] == "trusted_launch"
    assert from_launch["workload_reason"] is None
    assert from_launch["workload_confidence"] is None
    assert from_flag["workload"] == "ordinary"
    assert from_flag["workload_source"] == "ingress"
    assert from_flag["workload_reason"] is None
    assert from_flag["workload_confidence"] is None
    assert attempt_only["workload"] == "unknown"
    assert attempt_only["workload_source"] == "absent"
    assert attempt_only["attempt_id"] == "attempt-1"
    assert attempt_only["logical_request_id"] == "logical-1"


def test_should_classify_memory_including_consolidation_from_is_memory() -> None:
    result = build_pc16_classification(is_memory=True)
    assert result["workload"] == "memory"
    assert result["workload_source"] == "ingress"
    assert result["workload_reason"] is None
    assert result["workload_confidence"] is None


def test_should_mark_conflicting_ordinary_and_memory_unknown() -> None:
    result = build_pc16_classification(is_ordinary=True, is_memory=True)
    assert result["workload"] == "unknown"
    assert result["workload_source"] == "absent"
    assert result["workload_reason"] == "ambiguous"
    assert result["workload_confidence"] is None


def test_should_mark_conflicting_subagent_and_review_unknown() -> None:
    result = build_pc16_classification(is_subagent=True, is_auto_review=True)
    assert result["workload"] == "unknown"
    assert result["workload_source"] == "absent"
    assert result["workload_reason"] == "ambiguous"
    assert result["workload_confidence"] is None
    assert result["validation_marker"] == "absent"


def test_should_keep_trusted_validation_launch_when_marker_agrees() -> None:
    result = build_pc16_classification(
        headers={"x-aawm-cache-validation": "1"},
        launch_workload="validation",
    )
    assert result["validation_marker"] == "present"
    assert result["workload"] == "validation"
    assert result["workload_source"] == "trusted_launch"
    assert result["workload_reason"] is None
    assert result["workload_confidence"] is None


def test_should_mark_validation_marker_and_trusted_subagent_ambiguous() -> None:
    result = build_pc16_classification(
        headers={"x-aawm-cache-validation": "1"},
        launch_workload="subagent",
    )
    assert result["validation_marker"] == "present"
    assert result["workload"] == "unknown"
    assert result["workload_reason"] == "ambiguous"
    assert result["workload_confidence"] is None


def test_should_classify_compaction_without_changing_workload() -> None:
    result = _generation(
        launch_workload="ordinary",
        is_compaction=True,
        has_predecessor=True,
        append_only=True,
        first_followup=True,
    )
    assert result["workload"] == "ordinary"
    assert result["workload_source"] == "trusted_launch"
    assert result["phase"] == "compaction"
    assert result["first_followup"] is None


def test_should_classify_first_post_compaction_request_separately() -> None:
    result = _generation(
        launch_workload="ordinary",
        prior_was_compaction=True,
        has_predecessor=True,
        append_only=True,
        first_followup=True,
        same_session=True,
        gap_seconds=1,
    )
    assert result["phase"] == "post_compaction"
    assert result["first_followup"] is False
    assert result["workload"] == "ordinary"
    assert result["session_relation"] == "same_session"


def test_should_distinguish_first_warm_followup_from_later() -> None:
    first = _generation(
        has_predecessor=True,
        append_only=True,
        same_session=True,
        gap_seconds=1,
        first_followup=True,
    )
    later = _generation(
        has_predecessor=True,
        append_only=True,
        same_session=True,
        gap_seconds=1,
        first_followup=False,
        attempt_id="attempt-2",
    )
    omitted = _generation(
        has_predecessor=True,
        append_only=True,
        same_session=True,
        gap_seconds=1,
        attempt_id="attempt-3",
    )
    assert first["phase"] == "warm"
    assert first["first_followup"] is True
    assert first["workload"] == "unknown"
    assert first["workload_source"] == "absent"
    assert first["session_relation"] == "same_session"
    assert later["phase"] == "warm"
    assert later["first_followup"] is False
    assert omitted["phase"] == "warm"
    assert omitted["first_followup"] is None


def test_should_classify_idle_gap_and_scope_change_as_cold() -> None:
    idle = _generation(
        has_predecessor=True,
        append_only=True,
        same_session=True,
        gap_seconds=600.1,
        first_followup=True,
    )
    boundary = _generation(
        has_predecessor=True,
        append_only=True,
        same_session=True,
        gap_seconds=600,
        first_followup=False,
        attempt_id="attempt-boundary",
    )
    unproven_session = _generation(
        has_predecessor=True,
        append_only=True,
        same_session=False,
        gap_seconds=1,
        attempt_id="attempt-new",
    )
    scope_change = _generation(
        has_predecessor=True,
        append_only=True,
        same_session=True,
        scope_changed=True,
        gap_seconds=1,
        attempt_id="attempt-scope",
    )
    assert idle["session_relation"] == "idle_gap"
    assert idle["phase"] == "cold"
    assert idle["first_followup"] is None
    assert idle["ten_minute_convention_seconds"] == 600
    assert boundary["session_relation"] == "same_session"
    assert boundary["phase"] == "warm"
    assert unproven_session["session_relation"] == "unknown"
    assert unproven_session["session_relation"] != "new_session"
    assert unproven_session["phase"] == "unknown"
    assert scope_change["session_relation"] == "scope_change"
    assert scope_change["phase"] == "cold"


def test_should_classify_overlap_without_calling_it_warm() -> None:
    result = _generation(
        overlap=True,
        has_predecessor=True,
        append_only=True,
        same_session=True,
        gap_seconds=1,
        first_followup=True,
    )
    assert result["phase"] == "overlap"
    assert result["session_relation"] == "same_session"
    assert result["first_followup"] is None


def test_should_exclude_timing_only_side_channel() -> None:
    result = _generation(
        is_side_channel=True,
        headers={"x-aawm-cache-validation": "1"},
        has_predecessor=False,
        launch_workload="ordinary",
    )
    assert result["timing_only_side_channel"] is True
    assert result["workload"] == "unknown"
    assert result["phase"] == "unknown"
    assert result["validation_marker"] == "present"
    assert result["workload_confidence"] is None
    assert result["first_followup"] is None


@pytest.mark.parametrize(
    ("upstream", "alias"),
    [
        ("xai", "openai/gpt-5.4"),
        ("grok", "openai/codex"),
        ("grok-build", "openai/gpt-5.4"),
        ("xai/grok-build", "openai"),
    ],
)
def test_should_keep_grok_build_upstream_as_xai(upstream: str, alias: str) -> None:
    result = build_pc16_classification(
        upstream_provider=upstream,
        alias=alias,
        model="gpt-5.4",
        attempt_id="attempt-1",
        terminal_outcome="completed",
    )
    assert result["resolved_provider"] == "xai"
    assert result["workload"] == "unknown"
    assert result["workload_source"] == "absent"


def test_should_not_let_nous_alias_override_a_different_upstream() -> None:
    routed = build_pc16_classification(
        upstream_provider="openrouter",
        alias="nous",
        model="nous-research/hermes",
    )
    direct = build_pc16_classification(
        upstream_provider="nous",
        alias="openai/gpt-5.4",
    )
    assert routed["resolved_provider"] == "openrouter"
    assert direct["resolved_provider"] == "nous"


def test_should_not_classify_workload_from_alias_or_model_text() -> None:
    result = _generation(model="validation-probe", alias="subagent")
    assert result["workload"] == "unknown"
    assert result["workload_source"] == "absent"
    assert result["validation_marker"] == "absent"
    assert result["resolved_provider"] is None


def test_should_keep_inferred_reason_and_confidence() -> None:
    result = build_pc16_classification(
        inferred={
            "workload": "memory",
            "reason": "caller_note",
            "confidence": "low",
        }
    )
    assert result["workload"] == "memory"
    assert result["workload_source"] == "inferred"
    assert result["workload_reason"] == "caller_note"
    assert result["workload_confidence"] == "low"


def test_should_leave_missing_evidence_unknown() -> None:
    incomplete = build_pc16_classification(inferred={"workload": "memory", "reason": "caller_note"})
    empty = build_pc16_classification()
    assert incomplete["workload"] == "unknown"
    assert incomplete["workload_source"] == "absent"
    assert incomplete["workload_confidence"] is None
    assert incomplete["workload_reason"] is None
    assert empty["workload"] == "unknown"
    assert empty["workload_source"] == "absent"
    assert empty["phase"] == "cold"
    assert empty["first_followup"] is None


@pytest.mark.parametrize("outcome", ["overlap", "failed", "cancelled", "unsent"])
def test_should_keep_logical_request_id_distinct_from_attempt_id(outcome: str) -> None:
    result = build_pc16_classification(
        logical_request_id="logical-1",
        attempt_id="attempt-9",
        dispatch_kind="unsent",
        terminal_outcome=outcome,
    )
    assert result["logical_request_id"] == "logical-1"
    assert result["attempt_id"] == "attempt-9"
    assert result["logical_request_id"] != result["attempt_id"]
    assert result["dispatch_kind"] == "unsent"
    assert result["terminal_outcome"] == outcome
    assert result["phase"] != outcome
    assert result["workload"] == "unknown"
    assert result["workload_source"] == "absent"


def test_should_keep_explicit_historical_label_and_reason() -> None:
    result = classify_pc16_historical(
        {
            "workload": "memory",
            "workload_reason": "stored_label",
            "workload_source": "trusted_launch",
            "gap_seconds": 5,
            "utc": "2026-12-16T00:00:00Z",
            "cached_tokens": 0,
        }
    )
    assert result == {
        "workload": "memory",
        "workload_source": "trusted_launch",
        "workload_reason": "stored_label",
        "workload_confidence": None,
    }


def test_should_not_invent_historical_workload_from_timestamps() -> None:
    result = classify_pc16_historical(
        {
            "utc": "2026-12-16T00:00:00Z",
            "gap_seconds": 1,
            "cached_tokens": 0,
            "session_id_digest": "019ec2fdebab2d31",
            "workload": "ordinary",
        }
    )
    assert result == {
        "workload": "unknown",
        "workload_source": "absent",
        "workload_confidence": None,
        "workload_reason": "insufficient_evidence",
    }
