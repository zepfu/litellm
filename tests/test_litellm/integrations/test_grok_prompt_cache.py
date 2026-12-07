"""XAI-059 / D1-806 coverage for native Grok cache continuity and reuse shares.

Tests call the shipped functions. They do not reimplement the predicate.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from litellm.integrations.aawm_agent_identity import _build_session_history_record
from litellm.integrations.aawm_session_history import grok_prompt_cache as grok
from litellm.integrations.aawm_session_history.grok_cache_reuse import (
    row_to_reuse_summary_input,
    rows_to_reuse_summary,
)
from litellm.integrations.aawm_session_history.grok_prompt_cache_drops import (
    GROK_PROMPT_CACHE_RECENT_DROPS_SQL,
    project_grok_drop_row,
)

# Below the Codex 100k floor. Prior reuse is 90/100 = 90% (>75%).
# Current reuse is 4/50 = 8% (<10%). Cached-token loss is 86,000 (>=10,000).
_PRIOR_INPUT = 100_000
_PRIOR_CACHED = 90_000
_CURRENT_INPUT = 50_000
_CURRENT_CACHED = 4_000


def _comparison(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "availability": "available",
        "unavailable_reason": None,
        "matched_prior_item_count": 2,
        "relation": "identical",
        "append_only": True,
        "first_changed_index": None,
        "prior_item_type": None,
        "current_item_type": None,
        "settings_changed": [],
    }
    base.update(overrides)
    return base


def test_should_reuse_d1_802_comparison_for_append_only_prefix() -> None:
    projected = grok.compare_prefix_and_routing(
        prior_item_fingerprints=("fp-a", "fp-b"),
        current_item_fingerprints=("fp-a", "fp-b", "fp-c"),
        prior_item_types=("message", "message"),
        current_item_types=("message", "message", "function_call"),
        prior_route="grok-build",
        current_route="grok-build",
        prior_affinity_digest="aff-1",
        current_affinity_digest="aff-1",
    )
    assert projected["availability"] == "available"
    assert projected["relation"] == "appended"
    assert projected["append_only"] is True
    assert projected["settings_changed"] == []


def test_should_classify_changed_prefix_through_shared_comparison() -> None:
    projected = grok.compare_prefix_and_routing(
        prior_item_fingerprints=("fp-a", "fp-b"),
        current_item_fingerprints=("fp-a", "fp-CHANGED"),
        prior_item_types=("message", "message"),
        current_item_types=("message", "reasoning"),
    )
    assert projected["relation"] == "changed"
    assert projected["append_only"] is False
    assert projected["first_changed_index"] == 1
    assert projected["prior_item_type"] == "message"
    assert projected["current_item_type"] == "reasoning"


def test_should_classify_changed_affinity_as_cache_settings_change() -> None:
    projected = grok.compare_prefix_and_routing(
        prior_item_fingerprints=("fp-a",),
        current_item_fingerprints=("fp-a",),
        prior_affinity_digest="session-a",
        current_affinity_digest="session-b",
        prior_route="grok-build",
        current_route="grok-build",
    )
    assert projected["relation"] == "identical"
    assert projected["append_only"] is True
    assert projected["settings_changed"] == ["cache_settings"]


def test_should_mark_comparison_without_baseline_unavailable() -> None:
    projected = grok.compare_prefix_and_routing(
        prior_item_fingerprints=None,
        current_item_fingerprints=("fp-a",),
    )
    assert projected["availability"] == "missing"
    assert projected["unavailable_reason"] == "no_baseline"
    assert projected["relation"] is None
    assert projected["append_only"] is None
    assert projected["matched_prior_item_count"] is None


def test_should_record_continuity_as_digests_and_equality_flags_only() -> None:
    secret_conv = "conv-SECRET-value"
    secret_session = "session-SECRET-value"
    prior = grok.record_forwarded_continuity(
        forwarded_headers={
            "x-grok-conv-id": secret_conv,
            "x-grok-session-id": secret_session,
            "x-grok-turn-idx": "3",
        },
        shaped_body={
            "model": "grok-build",
            "prompt_cache_key": "cache-key-SECRET",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [{"type": "message", "content": "RAW PROMPT SECRET"}],
        },
        endpoint="/v1/responses",
        upstream_request_id="req_123",
        provider_response_id="resp_123",
    )
    current = grok.record_forwarded_continuity(
        forwarded_headers={
            "x-grok-conv-id": secret_conv,
            "x-grok-session-id": "other-session",
            "x-grok-turn-idx": "4",
            "x-grok-req-id": "req_forwarded",
            "x-request-id": "req_fallback_not_used",
        },
        shaped_body={
            "prompt_cache_key": "cache-key-SECRET",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
        },
    )
    serialized = json.dumps({"prior": prior, "current": current})
    for secret in (secret_conv, secret_session, "cache-key-SECRET", "RAW PROMPT SECRET", "other-session"):
        assert secret not in serialized
    equality = grok.compare_continuity(prior, current)
    assert equality["availability"] == "available"
    assert equality["equal"]["x-grok-conv-id"] is True
    assert equality["equal"]["x-grok-session-id"] is False
    assert equality["equal"]["x-grok-turn-idx"] is False
    assert equality["equal"]["requested_cache_key"] is True
    assert prior["selected_route"] == "grok_cli_chat_proxy"
    assert prior["upstream_request_id"] == "req_123"
    assert prior["provider_response_id"] == "resp_123"
    assert current["upstream_request_id"] == "req_forwarded"
    assert "other-session" not in json.dumps(current)
    assert "req_fallback_not_used" not in json.dumps(current)


def test_should_treat_absent_continuity_as_not_equal_and_missing_baseline_as_unavailable() -> None:
    current = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-conv-id": "conv-1"},
        shaped_body={"prompt_cache_key": "key-1"},
    )
    missing_peer = grok.record_forwarded_continuity(
        forwarded_headers={},
        shaped_body={},
    )
    equality = grok.compare_continuity(missing_peer, current)
    assert equality["equal"]["x-grok-conv-id"] is None
    assert equality["equal"]["requested_cache_key"] is None
    cold = grok.compare_continuity(None, current)
    assert cold["availability"] == "missing"
    assert cold["unavailable_reason"] == "no_baseline"
    assert cold["equal"] is None


def test_should_match_grok_drop_below_codex_input_floor() -> None:
    matches, failures = grok.evaluate_grok_drop_predicate(
        prior_input=_PRIOR_INPUT,
        prior_cached=_PRIOR_CACHED,
        current_input=_CURRENT_INPUT,
        current_cached=_CURRENT_CACHED,
        gap_seconds=10,
        side_channel=False,
    )
    assert matches is True
    assert failures == []
    assert _CURRENT_INPUT < 100_000


def test_should_reject_same_numbers_when_side_channel() -> None:
    matches, failures = grok.evaluate_grok_drop_predicate(
        prior_input=_PRIOR_INPUT,
        prior_cached=_PRIOR_CACHED,
        current_input=_CURRENT_INPUT,
        current_cached=_CURRENT_CACHED,
        gap_seconds=10,
        side_channel=True,
    )
    assert matches is False
    assert "side_channel_excluded" in failures


def test_should_not_match_or_label_missing_telemetry_as_reported_miss() -> None:
    matches, failures = grok.evaluate_grok_drop_predicate(
        prior_input=_PRIOR_INPUT,
        prior_cached=None,
        current_input=_CURRENT_INPUT,
        current_cached=None,
        gap_seconds=5,
    )
    assert matches is False
    assert "current_usage_missing" in failures
    assert "predecessor_usage_missing" in failures
    projected = grok.project_grok_drop(
        prior_input={"state": "reported", "value": _PRIOR_INPUT},
        prior_cached={"state": "absent", "value": None},
        current_input={"state": "reported", "value": _CURRENT_INPUT},
        current_cached={"state": "invalid", "value": None},
        gap_seconds=5,
    )
    assert projected["matches"] is False
    assert projected["prior_cached_tokens"] is None
    assert projected["current_cached_tokens"] is None
    assert projected["missing_telemetry"] is True
    assert projected["reported_miss"] is False
    explicit_zero = grok.project_grok_drop(
        prior_input=_PRIOR_INPUT,
        prior_cached=0,
        current_input=_CURRENT_INPUT,
        current_cached=0,
        gap_seconds=5,
    )
    assert explicit_zero["prior_cached_tokens"] == 0
    assert explicit_zero["current_cached_tokens"] == 0
    assert explicit_zero["missing_telemetry"] is False
    assert explicit_zero["reported_miss"] is None


def test_should_keep_reported_zero_distinct_from_absence_in_cache_read_state() -> None:
    assert grok.classify_cache_read(12, usage_present=True) == grok.CACHE_READ_STATE_POSITIVE
    assert grok.classify_cache_read(0, usage_present=True) == grok.CACHE_READ_STATE_EXPLICIT_ZERO
    assert grok.classify_cache_read(None, usage_present=False) == grok.CACHE_READ_STATE_ABSENT
    assert grok.classify_cache_read(None, usage_present=True) == grok.CACHE_READ_STATE_ABSENT


def test_should_count_partial_hit_as_cache_read_and_not_request_level_miss() -> None:
    summary = grok.summarize_cache_reuse(
        [
            {
                "input_tokens": 100,
                "cached_tokens": 40,
                "provider_cache_miss": True,
                "provider_cache_miss_reason": "partial_cache_hit",
            },
            {
                "input_tokens": 100,
                "cached_tokens": 0,
                "usage_present": True,
                "provider_cache_miss": True,
                "provider_cache_miss_reason": "prompt_cache_key_requested_without_hit",
            },
            {
                "input_tokens": None,
                "cached_tokens": None,
                "usage_present": False,
                "usage_state": "absent",
            },
            {
                "input_tokens": 10_000,
                "cached_tokens": 10_000,
                "side_channel": True,
                "provider_cache_miss": True,
            },
        ]
    )
    assert summary["excluded_side_channel"] == 1
    assert summary["excluded_non_inference"] == 1
    assert summary["inference_requests"] == 2
    assert summary["positive_cache_reads"] == 1
    assert summary["partial_hits"] == 1
    assert summary["explicit_zero_cache_reads"] == 1
    assert summary["absent_usage"] == 0
    assert summary["reported_usage_requests"] == 2
    assert summary["requests_with_cache_read_share"] == 0.5
    assert summary["eligible_input_tokens"] == 200
    assert summary["cached_input_tokens"] == 40
    assert summary["eligible_input_tokens_read_share"] == 40 / 200
    assert summary["request_level_misses"] == 1
    assert (
        grok.is_request_level_cache_miss(
            cache_read_state=grok.CACHE_READ_STATE_POSITIVE,
            provider_cache_miss=True,
            provider_cache_miss_reason="partial_cache_hit",
        )
        is False
    )
    assert grok.is_request_level_cache_miss(cache_read_state=grok.CACHE_READ_STATE_ABSENT) is None


def test_should_project_matching_drop_without_raw_identifiers() -> None:
    prior = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-session-id": "session-SECRET", "x-grok-conv-id": "conv-1"},
        shaped_body={
            "prompt_cache_key": "key-1",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
        },
    )
    current = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-session-id": "session-SECRET", "x-grok-conv-id": "conv-1"},
        shaped_body={"prompt_cache_key": "key-1"},
    )
    row = {
        "litellm_call_id": "call-1",
        "session_id": "session-SECRET",
        "model": "grok-build",
        "litellm_environment": "litellm-dev",
        "provider_response_id": "resp_1",
        "input_tokens": _CURRENT_INPUT,
        "cache_read_input_tokens": _CURRENT_CACHED,
        "prior_input_tokens": _PRIOR_INPUT,
        "prior_cached_tokens": _PRIOR_CACHED,
        "gap_seconds": 9.5,
        "selected_route": "grok_cli_chat_proxy",
        "upstream_request_id": "req_1",
        "provider_diagnostic": "other",
        "provider_cache_status": "hit",
        "provider_cache_miss_reason": "partial_cache_hit",
        "continuity": current,
        "prior_continuity": prior,
        "comparison": _comparison(),
    }
    projected = project_grok_drop_row(row)
    assert projected is not None
    assert projected["matches"] is True
    assert projected["cached_token_loss"] == _PRIOR_CACHED - _CURRENT_CACHED
    assert projected["classification"] == "changed"
    assert projected["provider_response_id"] == "resp_1"
    assert projected["continuity"]["equal"]["x-grok-session-id"] is True
    serialized = json.dumps(projected)
    assert "session-SECRET" not in serialized
    assert "session_id" not in projected


def _drop_row_from_continuity(
    *,
    prior: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    return {
        "litellm_call_id": "call-prefix",
        "model": "grok-build",
        "litellm_environment": "litellm-dev",
        "provider_response_id": "resp_prefix",
        "input_tokens": _CURRENT_INPUT,
        "cache_read_input_tokens": _CURRENT_CACHED,
        "prior_input_tokens": _PRIOR_INPUT,
        "prior_cached_tokens": _PRIOR_CACHED,
        "gap_seconds": 4,
        "selected_route": "grok_cli_chat_proxy",
        "continuity": current,
        "prior_continuity": prior,
    }


def test_should_classify_append_only_prefix_without_a_supplied_comparison() -> None:
    shared = {"type": "message", "role": "user", "content": "same first item"}
    prior = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-conv-id": "conv-1"},
        shaped_body={
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [shared],
        },
    )
    current = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-conv-id": "conv-1"},
        shaped_body={
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [shared, {"type": "message", "role": "user", "content": "added"}],
        },
    )
    assert "same first item" not in json.dumps(prior)
    assert "prefix_item_fingerprints" in prior
    projected = project_grok_drop_row(_drop_row_from_continuity(prior=prior, current=current))
    assert projected is not None
    assert "comparison" not in _drop_row_from_continuity(prior=prior, current=current)
    assert projected["classification"] == "unchanged_unexplained"
    assert projected["comparison"]["relation"] == "appended"
    assert projected["comparison"]["append_only"] is True


def test_should_classify_model_and_tools_change_without_a_supplied_comparison() -> None:
    shared = {"type": "message", "role": "user", "content": "same first item"}
    tool_schema = {
        "type": "function",
        "name": "run_secret_tool",
        "parameters": {"secret_field": "RAW TOOL SCHEMA"},
    }
    other_tool = {
        "type": "function",
        "name": "other_tool",
        "parameters": {"secret_field": "OTHER RAW TOOL SCHEMA"},
    }
    prior = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-conv-id": "conv-1"},
        shaped_body={
            "model": "grok-4",
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [shared],
            "tools": [tool_schema],
        },
    )
    current = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-conv-id": "conv-1"},
        shaped_body={
            "model": "grok-4-fast",
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [shared],
            "tools": [other_tool],
        },
    )
    serialized = json.dumps({"prior": prior, "current": current})
    assert "RAW TOOL SCHEMA" not in serialized
    assert "OTHER RAW TOOL SCHEMA" not in serialized
    assert "run_secret_tool" not in serialized
    assert prior["model_digest"] != current["model_digest"]
    assert prior["tools_digest"] != current["tools_digest"]
    assert prior["selected_route"] == current["selected_route"] == "grok_cli_chat_proxy"
    projected = project_grok_drop_row(_drop_row_from_continuity(prior=prior, current=current))
    assert projected is not None
    assert projected["classification"] == "changed"
    assert projected["comparison"]["settings_changed"] == ["model", "tools"]
    append_only_current = grok.record_forwarded_continuity(
        forwarded_headers={"x-grok-conv-id": "conv-1"},
        shaped_body={
            "model": "grok-4",
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [shared, {"type": "message", "role": "user", "content": "added"}],
            "tools": [tool_schema],
        },
    )
    unchanged = project_grok_drop_row(_drop_row_from_continuity(prior=prior, current=append_only_current))
    assert unchanged is not None
    assert unchanged["classification"] == "unchanged_unexplained"
    assert unchanged["comparison"]["relation"] == "appended"
    assert unchanged["comparison"]["settings_changed"] == []
    absent_model = grok.record_forwarded_continuity(
        forwarded_headers={},
        shaped_body={
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [shared],
        },
    )
    assert absent_model["model_digest"] is None
    assert absent_model["tools_digest"] is None
    sanitized = grok.sanitize_grok_prompt_cache_namespace(
        {**prior, "model_digest": "not-hex", "tools_digest": "RAW TOOL SCHEMA"}
    )
    assert sanitized is not None
    assert sanitized["model_digest"] is None
    assert sanitized["tools_digest"] is None


def test_should_classify_changed_prefix_without_a_supplied_comparison() -> None:
    prior = grok.record_forwarded_continuity(
        forwarded_headers={},
        shaped_body={
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [{"type": "message", "content": "original first item"}],
        },
    )
    current = grok.record_forwarded_continuity(
        forwarded_headers={},
        shaped_body={
            "prompt_cache_key": "same-key",
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
            "input": [{"type": "message", "content": "different first item"}],
        },
    )
    projected = project_grok_drop_row(_drop_row_from_continuity(prior=prior, current=current))
    assert projected is not None
    assert projected["classification"] == "changed"
    assert projected["comparison"]["relation"] == "changed"
    assert "original first item" not in json.dumps(projected)
    assert "different first item" not in json.dumps(projected)


def test_should_keep_grok_sql_free_of_codex_input_floor() -> None:
    sql = GROK_PROMPT_CACHE_RECENT_DROPS_SQL
    assert "prior_cached_tokens - cache_read_input_tokens >= 10000" in sql
    assert "INTERVAL '10 seconds'" in sql
    assert "4 * prior_cached_tokens > 3 * prior_input_tokens" in sql
    assert "10 * cache_read_input_tokens < input_tokens" in sql
    assert "current_input > $7::int" not in sql
    assert "100000" not in sql
    assert "grok_side_channel" in sql
    assert "LIMIT $4::int" in sql
    before_window = sql[: sql.index("LAG(")]
    assert "start_time >= $1::timestamptz - INTERVAL '10 seconds'" in before_window
    assert "end_time >=" not in before_window
    # The session seed is not the only eligibility gate. Rows that enter
    # LAG must repeat the Grok and side-channel checks, or a non-Grok or
    # side-channel neighbor in the same session becomes the predecessor.
    ordered_where = sql.split("WHERE sh.session_id IN (SELECT session_id FROM session_ids)", 1)[1]
    ordered_where = ordered_where.split("SELECT", 1)[0]
    assert "grok_side_channel" in ordered_where
    assert "grok_cli_chat_proxy" in ordered_where
    assert "client_name = 'grok-build'" in ordered_where
    assert "INTERVAL '30 minutes'" in sql
    _, _, outer = sql.partition("FROM ordered")
    assert "start_time >= $1::timestamptz" in outer
    assert "start_time <= prior_end_time + INTERVAL '10 seconds'" in outer


def test_should_persist_sanitized_namespace_through_session_history_allowlist() -> None:
    """The metadata allowlist drops unknown keys. The builder must copy Grok back."""
    secret_session = "session-SECRET-allowlist"
    secret_cache_key = "cache-key-SECRET-allowlist"
    continuity = grok.record_forwarded_continuity(
        forwarded_headers={
            "x-grok-conv-id": "conv-1",
            "x-grok-session-id": secret_session,
            "x-grok-turn-idx": "2",
        },
        shaped_body={
            "prompt_cache_key": secret_cache_key,
            "litellm_metadata": {"passthrough_route_family": "grok_cli_chat_proxy"},
        },
        upstream_request_id="req_allowlist",
    )
    continuity["raw_header_smuggled"] = secret_session
    continuity["prompt_cache_key"] = secret_cache_key
    kwargs = {
        "litellm_call_id": "call-grok-continuity",
        "model": "grok-build",
        "custom_llm_provider": "xai",
        "call_type": "pass_through_endpoint",
        "litellm_params": {
            "metadata": {
                "trace_name": "grok-build",
                "session_id": "session-row",
                "passthrough_route_family": "grok_cli_chat_proxy",
                "client_name": "grok-build",
                grok.GROK_PROMPT_CACHE_METADATA_KEY: continuity,
            }
        },
        "standard_logging_object": {"metadata": {}, "request_tags": []},
        "passthrough_logging_payload": {"request_body": {"model": "grok-build"}},
    }
    result = {
        "id": "resp-grok-continuity",
        "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
        "choices": [{"message": {"role": "assistant", "content": "ack"}}],
    }
    record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time="2026-12-07T12:00:00Z",
        end_time="2026-12-07T12:00:01Z",
    )
    assert record is not None
    namespace = record["metadata"][grok.GROK_PROMPT_CACHE_METADATA_KEY]
    assert namespace["continuity_digests"]["x-grok-session-id"]
    assert namespace["continuity_present"]["requested_cache_key"] is True
    assert namespace["selected_route"] == "grok_cli_chat_proxy"
    assert namespace["upstream_request_id"] == "req_allowlist"
    assert namespace["provider_response_id"] == "resp-grok-continuity"
    assert "raw_header_smuggled" not in namespace
    assert "prompt_cache_key" not in namespace
    serialized = json.dumps(record["metadata"])
    assert secret_session not in serialized
    assert secret_cache_key not in serialized


def test_should_count_select_shaped_rows_through_the_reuse_adapter() -> None:
    rows = [
        {
            "input_tokens": 100,
            "cache_read_input_tokens": 40,
            "provider_cache_miss": True,
            "provider_cache_miss_reason": "partial_cache_hit",
            "side_channel": False,
        },
        {
            "input_tokens": 100,
            "cache_read_input_tokens": 0,
            "provider_cache_miss": True,
            "provider_cache_miss_reason": "prompt_cache_key_requested_without_hit",
            "side_channel": False,
        },
        {
            "input_tokens": None,
            "cache_read_input_tokens": None,
            "provider_cache_miss": None,
            "provider_cache_miss_reason": None,
            "side_channel": False,
        },
        {
            "input_tokens": 10_000,
            "cache_read_input_tokens": 10_000,
            "provider_cache_miss": True,
            "provider_cache_miss_reason": None,
            "side_channel": True,
        },
    ]
    adapted = [row_to_reuse_summary_input(row) for row in rows]
    assert adapted[0]["cached_tokens"] == 40
    assert adapted[0]["usage_present"] is True
    assert adapted[1]["cached_tokens"] == 0
    assert adapted[2]["usage_present"] is False
    assert adapted[3]["side_channel"] is True
    summary = rows_to_reuse_summary(rows)
    direct = grok.summarize_cache_reuse(adapted)
    assert summary == direct
    assert summary["excluded_side_channel"] == 1
    assert summary["excluded_non_inference"] == 1
    assert summary["inference_requests"] == 2
    assert summary["positive_cache_reads"] == 1
    assert summary["partial_hits"] == 1
    assert summary["explicit_zero_cache_reads"] == 1
    assert summary["absent_usage"] == 0
    assert summary["reported_usage_requests"] == 2
    assert summary["request_level_misses"] == 1


def test_should_match_decimal_gap_from_extract_epoch() -> None:
    """PostgreSQL EXTRACT(EPOCH) arrives through asyncpg as Decimal."""
    prior_input = 77366
    prior_cached = 77056
    current_input = 77736
    current_cached = 1152
    row = {
        "litellm_call_id": "call-decimal-gap",
        "model": "grok-build",
        "litellm_environment": "litellm-dev",
        "provider_response_id": "resp-decimal-gap",
        "input_tokens": current_input,
        "cache_read_input_tokens": current_cached,
        "prior_input_tokens": prior_input,
        "prior_cached_tokens": prior_cached,
        "gap_seconds": Decimal("6.372242"),
        "selected_route": "grok_cli_chat_proxy",
        "continuity": {},
        "prior_continuity": {},
        "comparison": _comparison(relation="changed", append_only=False, settings_changed=["prefix"]),
    }
    projected = project_grok_drop_row(row)
    assert projected is not None
    assert projected["matches"] is True
    assert projected["gap_seconds"] == float(Decimal("6.372242"))
    assert projected["cached_token_loss"] == prior_cached - current_cached


def test_should_exclude_zero_input_rows_from_reuse_share() -> None:
    rows = [
        {
            "input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
        {
            "input_tokens": 100,
            "cache_read_input_tokens": 40,
            "provider_cache_miss": True,
            "provider_cache_miss_reason": "partial_cache_hit",
        },
    ]
    adapted = [row_to_reuse_summary_input(row) for row in rows]
    assert adapted[0]["input_tokens"] == 0
    assert adapted[0]["cached_tokens"] == 0
    summary = rows_to_reuse_summary(rows)
    assert summary == grok.summarize_cache_reuse(adapted)
    assert summary["excluded_non_inference"] == 1
    assert summary["inference_requests"] == 1
    assert summary["reported_usage_requests"] == 1
    assert summary["positive_cache_reads"] == 1
    assert summary["partial_hits"] == 1
    assert summary["request_level_misses"] == 0
    assert summary["requests_with_cache_read_share"] == 1.0
    assert summary["eligible_input_tokens"] == 100
    assert summary["cached_input_tokens"] == 40


def test_should_attach_continuity_without_copying_raw_headers() -> None:
    record = grok.record_forwarded_continuity(
        forwarded_headers={"Authorization": "Bearer SECRET", "x-grok-conv-id": "conv-SECRET"},
        shaped_body={"prompt_cache_key": "key-SECRET"},
        side_channel=False,
    )
    attached = grok.attach_continuity_metadata({"client_name": "grok-build"}, record)
    blob = json.dumps(attached)
    assert "SECRET" not in blob
    assert attached["client_name"] == "grok-build"
    assert attached[grok.GROK_PROMPT_CACHE_METADATA_KEY]["continuity_present"]["x-grok-conv-id"] is True
