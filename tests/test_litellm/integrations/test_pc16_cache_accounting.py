"""Native PC16 cache-count and attempt-identity tests."""

from types import SimpleNamespace

import pytest

from litellm.integrations.aawm_agent_identity.constants import (
    _AAWM_SESSION_HISTORY_METADATA_KEYS,
)
from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    attach_pc16_cache_evidence,
    attach_pc16_generation_evidence,
    build_pc16_attempt_evidence,
    build_pc16_attempt_identity,
    generation_route_inventory,
    normalize_pc16_native_counts,
    resolve_pc16_provider,
)


def _details(cached_tokens, *, present=True):
    return SimpleNamespace(
        cached_tokens=cached_tokens,
        cached_tokens_field_present=present,
    )


def test_explicit_zero_cached_tokens_and_cache_read_stay_explicit() -> None:
    openai = normalize_pc16_native_counts(
        SimpleNamespace(prompt_tokens=11, prompt_tokens_details=_details(0))
    )
    anthropic = normalize_pc16_native_counts(
        {"input_tokens": 4, "cache_read_input_tokens": 0}
    )

    assert openai["input_normalized"] is True
    assert openai["cached_read"] == {
        "count": 0,
        "presence": "present",
        "semantic_source": "provider_usage",
        "state": "explicit_zero",
    }
    assert anthropic["cached_read"]["state"] == "explicit_zero"
    assert anthropic["cached_read"]["count"] == 0
    assert anthropic["cached_read"]["presence"] == "present"


def test_missing_terminal_usage_and_unset_counter_are_missing() -> None:
    missing = normalize_pc16_native_counts(None)
    unset = normalize_pc16_native_counts({"prompt_tokens": 12, "completion_tokens": 1})

    assert missing["input"]["state"] == "missing"
    assert missing["cached_read"]["state"] == "missing"
    assert missing["cache_write"]["state"] == "missing"
    assert missing["input_normalized"] is True
    assert unset["input"]["state"] == "positive"
    assert unset["input"]["count"] == 12
    assert unset["cached_read"]["state"] == "missing"
    assert unset["cached_read"]["count"] is None


def test_historical_cached_tokens_zero_without_presence_is_unknown() -> None:
    historical = normalize_pc16_native_counts(
        {"prompt_tokens": 8, "cached_tokens": 0}
    )
    detail_without_flag = normalize_pc16_native_counts(
        {"prompt_tokens": 8, "prompt_tokens_details": {"cached_tokens": 0}}
    )

    assert historical["cached_read"]["state"] == "unknown"
    assert historical["cached_read"]["count"] is None
    assert historical["cached_read"]["presence"] == "missing"
    assert detail_without_flag["cached_read"]["state"] == "unknown"


def test_cache_creation_and_cache_write_are_not_reads() -> None:
    created = normalize_pc16_native_counts(
        {"input_tokens": 20, "cache_creation_input_tokens": 6}
    )
    written = normalize_pc16_native_counts(
        {"prompt_tokens": 20, "cache_write_tokens": 3}
    )

    assert created["cached_read"]["state"] == "missing"
    assert created["cache_write"] == {
        "count": 6,
        "presence": "present",
        "semantic_source": "provider_usage",
        "state": "cache_creation",
    }
    assert written["cached_read"]["state"] == "missing"
    assert written["cache_write"]["state"] == "cache_creation"
    assert written["cache_write"]["count"] == 3


def test_proxy_response_cache_is_not_a_provider_read() -> None:
    counted = normalize_pc16_native_counts(
        SimpleNamespace(prompt_tokens=10, prompt_tokens_details=_details(7)),
        proxy_response_cache=True,
    )

    assert counted["cached_read"]["state"] == "proxy_response_cache"
    assert counted["cached_read"]["state"] != "positive"
    assert counted["cached_read"]["semantic_source"] == "absent"
    assert counted["cached_read"]["count"] is None
    assert counted["input"]["count"] == 10


def test_positive_read_is_normalized_once_across_provider_shapes() -> None:
    openai = normalize_pc16_native_counts(
        SimpleNamespace(prompt_tokens=20, prompt_tokens_details=_details(5))
    )
    anthropic = normalize_pc16_native_counts(
        {"input_tokens": 20, "cache_read_input_tokens": 5}
    )
    normalized = normalize_pc16_native_counts(
        {
            "prompt_tokens": 20,
            "cache_read_input_tokens": 5,
            "prompt_tokens_details": {
                "cached_tokens": 5,
                "cached_tokens_field_present": True,
            },
        }
    )

    assert openai["cached_read"]["state"] == "positive"
    assert openai["cached_read"]["count"] == 5
    assert openai["cached_read"]["semantic_source"] == "provider_usage"
    assert anthropic["cached_read"]["count"] == 5
    assert anthropic["cached_read"]["semantic_source"] == "provider_usage"
    assert normalized["cached_read"]["count"] == 5
    assert normalized["cached_read"]["semantic_source"] == "normalized_litellm"
    assert normalized["input"]["count"] == 20
    assert normalized["input_normalized"] is True


def test_non_integer_cache_counter_is_invalid() -> None:
    invalid = normalize_pc16_native_counts(
        {"input_tokens": 3, "cache_read_input_tokens": "nope"}
    )

    assert invalid["cached_read"]["state"] == "invalid"
    assert invalid["cached_read"]["presence"] == "invalid"
    assert invalid["cached_read"]["count"] is None
    assert invalid["input"]["count"] == 3


def test_grok_side_channel_is_excluded_from_measured_reads() -> None:
    flagged = normalize_pc16_native_counts(
        {"prompt_tokens": 15},
        metadata={
            "grok_side_channel": True,
            "cached_tokens": 40,
            "grok_prompt_cache_v1": {"side_channel": True, "cached_tokens": 40},
        },
    )
    namespace_only = normalize_pc16_native_counts(
        None,
        metadata={"grok_prompt_cache_v1": {"side_channel": True, "cached_tokens": 9}},
    )

    assert flagged["cached_read"]["state"] == "missing"
    assert flagged["cached_read"]["count"] is None
    assert flagged["cached_read"]["state"] != "positive"
    assert namespace_only["cached_read"]["count"] is None


def test_solar_mini_compatibility_adapter_uses_actual_upstream() -> None:
    assert (
        resolve_pc16_provider(
            "openai_like",
            "solar-mini",
            "compatibility_adapter",
            "nous_basic",
        )
        == "openai_like"
    )
    assert (
        resolve_pc16_provider(
            None,
            "upstage/solar-mini-4-5:free",
            "compatibility_adapter",
            "nous_basic",
        )
        == "unknown"
    )
    assert (
        resolve_pc16_provider(
            "nous",
            "upstage/solar-mini-4-5:free",
            "codex_nous_chat_completions_adapter",
            "nous_basic",
        )
        == "nous"
    )
    assert resolve_pc16_provider("openai", "grok-build", "codex_responses", None) == "xai"
    assert (
        resolve_pc16_provider("openai", "grok-4.7", "codex_xai_oauth_responses_adapter", "sota-xai")
        == "xai"
    )


def test_attempt_evidence_keeps_sibling_keys_and_strips_secrets() -> None:
    evidence = build_pc16_attempt_evidence(
        identity={
            "logical_call_id": "logical-1",
            "attempt_id": "attempt-1",
            "attempt_ordinal": 2,
            "resolved_provider": "xai",
            "wire_model": "grok-4.7",
            "endpoint": "/v1/responses",
            "alias": None,
            "environment": "dev",
            "deployed_revision": "abc123",
            "terminal_outcome": "completed",
            "dispatch_kind": "retry",
            "mirrored_observation": False,
            "account_scope": {
                "status": "trustworthy",
                "scope_digest": "ab" * 16,
                "account_id": "acct_raw",
            },
            "api_key": "sk-secret",
            "prompt": "do not store",
            "lane": "kept",
        },
        usage={"input_tokens": 2, "cache_read_input_tokens": 0},
        comparison={
            "availability": "available",
            "reason": "ok",
            "gap_seconds": 3,
            "fields": {"model": "equal"},
            "api_key": "sk-other",
        },
        classification={"workload": "ordinary", "phase": "warm", "messages": ["secret"]},
    )

    assert evidence["schema_version"] == 1
    assert evidence["lane"] == "kept"
    assert evidence["dispatch_kind"] == "retry"
    assert evidence["attempt_ordinal"] == 2
    assert "api_key" not in evidence
    assert "prompt" not in evidence
    assert evidence["account_scope"] == {
        "status": "trustworthy",
        "scope_digest": "ab" * 16,
    }
    assert "account_id" not in evidence["account_scope"]
    assert evidence["comparison"]["gap_seconds"] == 3
    assert evidence["comparison"]["fields"] == {"model": "equal"}
    assert "api_key" not in evidence["comparison"]
    assert evidence["classification"]["workload"] == "ordinary"
    assert "messages" not in evidence["classification"]
    assert evidence["cached_read"]["state"] == "explicit_zero"


def test_identity_distinguishes_retry_fallback_reservation_and_mirror() -> None:
    retry = build_pc16_attempt_identity(
        metadata={"logical_call_id": "logical-9", "attempted_retries": 1},
        kwargs={"litellm_call_id": "logical-9"},
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        route="codex_responses",
    )
    fallback = build_pc16_attempt_identity(
        metadata={"logical_call_id": "logical-9", "is_fallback": True},
        kwargs={"litellm_call_id": "logical-9"},
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        route="codex_responses",
    )
    reservation = build_pc16_attempt_identity(
        metadata={"logical_call_id": "logical-9", "unsent_reservation": True},
        kwargs={"litellm_call_id": "logical-9"},
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    mirrored = build_pc16_attempt_identity(
        metadata={
            "logical_call_id": "logical-9",
            "attempt_id": "attempt-original",
            "mirrored_observation": True,
            "attempted_retries": 4,
        },
        kwargs={"litellm_call_id": "mirrored-copy"},
        resolved_provider="xai",
        wire_model="grok-build",
        route="codex_responses",
    )

    assert retry["dispatch_kind"] == "retry"
    assert retry["attempt_ordinal"] == 2
    assert retry["attempt_id"] == "logical-9:retry:2"
    assert retry["logical_call_id"] == "logical-9"
    assert fallback["dispatch_kind"] == "fallback"
    assert fallback["attempt_id"] != retry["attempt_id"]
    assert reservation["dispatch_kind"] == "reservation"
    assert reservation["terminal_outcome"] == "unsent"
    assert mirrored["mirrored_observation"] is True
    assert mirrored["attempt_id"] == "attempt-original"
    assert mirrored["logical_call_id"] == "logical-9"
    assert mirrored["resolved_provider"] == "xai"
    assert mirrored["alias"] is None


def test_extension_failure_does_not_raise_from_attach(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    comparison = types.ModuleType(
        "litellm.integrations.aawm_session_history.pc16_cache_comparison"
    )

    def build_pc16_comparison(_context):
        raise RuntimeError("comparison failed")

    comparison.build_pc16_comparison = build_pc16_comparison
    classification = types.ModuleType(
        "litellm.integrations.aawm_session_history.pc16_cache_classification"
    )

    def build_pc16_classification(_context):
        raise RuntimeError("classification failed")

    classification.build_pc16_classification = build_pc16_classification
    monkeypatch.setitem(
        sys.modules,
        "litellm.integrations.aawm_session_history.pc16_cache_comparison",
        comparison,
    )
    monkeypatch.setitem(
        sys.modules,
        "litellm.integrations.aawm_session_history.pc16_cache_classification",
        classification,
    )
    metadata: dict = {}
    evidence = attach_pc16_cache_evidence(
        metadata,
        identity={
            "logical_call_id": "logical-2",
            "attempt_id": "attempt-2",
            "attempt_ordinal": 1,
            "resolved_provider": "openai",
            "wire_model": "gpt-6-luna",
            "endpoint": "/v1/responses",
            "alias": None,
            "environment": "dev",
            "deployed_revision": "rev",
            "terminal_outcome": "completed",
            "dispatch_kind": "primary",
            "mirrored_observation": False,
            "account_scope": {"status": "unavailable", "scope_digest": None},
            "api_key": "sk-secret",
        },
        usage={"prompt_tokens": 1},
        comparison_context={"api_key": "sk-secret", "logical_call_id": "logical-2"},
        classification_context={"prompt": "hidden", "logical_call_id": "logical-2"},
    )

    assert evidence is not None
    assert evidence["comparison"] == {
        "availability": "unavailable",
        "reason": "diagnostic_failure",
    }
    assert evidence["classification"]["workload"] == "unknown"
    assert metadata["pc16_cache_evidence_v1"]["attempt_id"] == "attempt-2"
    assert "api_key" not in metadata["pc16_cache_evidence_v1"]


def test_session_history_record_keeps_allowlisted_evidence() -> None:
    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    assert "pc16_cache_evidence_v1" in _AAWM_SESSION_HISTORY_METADATA_KEYS
    kwargs = {
        "litellm_call_id": "call-pc16",
        "custom_llm_provider": "openai",
        "call_type": "responses",
        "model": "gpt-6-luna",
        "litellm_params": {
            "metadata": {
                "session_id": "pc16-session",
                "logical_call_id": "logical-pc16",
                "attempted_retries": 1,
                "requested_model_alias": "basic",
                "provider_account_hash": "cd" * 16,
                "user_api_key_request_route": "/openai_passthrough/responses",
                "passthrough_route_family": "codex_responses",
            }
        },
        "standard_logging_object": {"metadata": {}, "request_tags": []},
        "passthrough_logging_payload": {"request_body": {}},
    }
    record = _build_session_history_record(
        kwargs=kwargs,
        result={
            "id": "resp-pc16",
            "model": "gpt-6-luna",
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 1,
                "total_tokens": 10,
                "prompt_tokens_details": {
                    "cached_tokens": 0,
                    "cached_tokens_field_present": True,
                },
            },
        },
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )

    assert record is not None
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["schema_version"] == 1
    assert evidence["logical_call_id"] == "logical-pc16"
    assert evidence["dispatch_kind"] == "retry"
    assert evidence["attempt_ordinal"] == 2
    assert evidence["attempt_id"] == "call-pc16"
    assert evidence["attempt_id"] != evidence["logical_call_id"]
    assert evidence["resolved_provider"] == "openai"
    assert evidence["wire_model"] == "gpt-6-luna"
    assert evidence["alias"] == "basic"
    assert evidence["endpoint"] == "/openai_passthrough/responses"
    assert evidence["cached_read"]["state"] == "explicit_zero"
    assert evidence["account_scope"]["status"] == "trustworthy"
    assert evidence["input_normalized"] is True


def test_grok_side_channel_record_does_not_measure_a_read() -> None:
    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    kwargs = {
        "model": "unknown",
        "custom_llm_provider": "xai",
        "call_type": "pass_through_endpoint",
        "litellm_call_id": "call-grok-side-channel",
        "litellm_params": {
            "metadata": {
                "session_id": "grok-side-channel-session-123",
                "client_name": "grok-build",
                "passthrough_route_family": "grok_cli_chat_proxy",
                "grok_prompt_cache_v1": {"side_channel": True, "cached_tokens": 15},
            }
        },
        "standard_logging_object": {"metadata": {}, "request_tags": []},
        "passthrough_logging_payload": {"request_body": {}, "request_headers": {}},
    }
    record = _build_session_history_record(
        kwargs=kwargs,
        result={"id": "grok-side-channel", "model": "unknown"},
        start_time="2026-06-12T02:00:00Z",
        end_time="2026-06-12T02:00:01Z",
    )

    assert record is not None
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["resolved_provider"] == "xai"
    assert evidence["cached_read"]["count"] is None
    assert evidence["cached_read"]["state"] != "positive"
    assert evidence["mirrored_observation"] is False


def test_generation_route_inventory_covers_enabled_families() -> None:
    rows = generation_route_inventory()
    families = {row["provider_family"] for row in rows}
    for family in (
        "openai",
        "xai",
        "muse",
        "nous",
        "alibaba_token_plan",
        "kimi_code",
        "zai_coding_plan",
        "cohere",
    ):
        assert family in families
    assert {"direct", "managed_alias"} <= {row["route_kind"] for row in rows}
    assert {row["cache_usage"] for row in rows} <= {"supported", "unsupported", "unobserved"}
    assert {row["tier"] for row in rows} <= {"paid", "free", "subscription", "unknown"}
    grok_notes = " ".join(row["note"] for row in rows if row["provider_family"] == "xai")
    assert "grok_side_channel" in grok_notes
    assert "side_channel" in grok_notes
    muse_alias = [
        row
        for row in rows
        if row["provider_family"] == "muse" and row["route_kind"] == "managed_alias"
    ]
    assert muse_alias and "sota-meta" in muse_alias[0]["note"]
    assert any(row["cache_usage"] == "unobserved" for row in rows)


def test_attach_generation_evidence_swallows_identity_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.pc16_cache_accounting.build_pc16_attempt_identity",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("identity failed")),
    )
    metadata = {"session_id": "kept"}
    assert (
        attach_pc16_generation_evidence(
            metadata=metadata,
            kwargs={},
            usage=None,
            resolved_provider="openai",
            wire_model="gpt-6-luna",
        )
        is None
    )
    assert "pc16_cache_evidence_v1" not in metadata
