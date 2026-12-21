"""Native PC16 cache-count and attempt-identity tests."""

import json
from datetime import UTC, datetime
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
    mark_pc16_server_sealed_attempt,
    normalize_pc16_native_counts,
    note_pc16_provider_send,
    resolve_pc16_provider,
)


@pytest.fixture(autouse=True)
def _reset_zen_account_selection():
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _selected_zen_provider_account_hash,
    )

    previous = _selected_zen_provider_account_hash.get()
    yield
    _selected_zen_provider_account_hash.set(previous)


def _details(cached_tokens, *, present=True):
    return SimpleNamespace(
        cached_tokens=cached_tokens,
        cached_tokens_field_present=present,
    )


def test_explicit_zero_cached_tokens_and_cache_read_stay_explicit() -> None:
    openai = normalize_pc16_native_counts(SimpleNamespace(prompt_tokens=11, prompt_tokens_details=_details(0)))
    anthropic = normalize_pc16_native_counts({"input_tokens": 4, "cache_read_input_tokens": 0})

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
    historical = normalize_pc16_native_counts({"prompt_tokens": 8, "cached_tokens": 0})
    detail_without_flag = normalize_pc16_native_counts(
        {"prompt_tokens": 8, "prompt_tokens_details": {"cached_tokens": 0}}
    )

    assert historical["cached_read"]["state"] == "unknown"
    assert historical["cached_read"]["count"] is None
    assert historical["cached_read"]["presence"] == "missing"
    assert detail_without_flag["cached_read"]["state"] == "unknown"


def test_cache_creation_and_cache_write_are_not_reads() -> None:
    created = normalize_pc16_native_counts({"input_tokens": 20, "cache_creation_input_tokens": 6})
    written = normalize_pc16_native_counts({"prompt_tokens": 20, "cache_write_tokens": 3})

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
    openai = normalize_pc16_native_counts(SimpleNamespace(prompt_tokens=20, prompt_tokens_details=_details(5)))
    anthropic = normalize_pc16_native_counts({"input_tokens": 20, "cache_read_input_tokens": 5})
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
    invalid = normalize_pc16_native_counts({"input_tokens": 3, "cache_read_input_tokens": "nope"})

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
    assert resolve_pc16_provider("xai", "grok-4.7", "codex_responses", "nous_basic") == "xai"
    assert resolve_pc16_provider("openai", "grok-4.7", "codex_xai_oauth_responses_adapter", "sota-xai") == "openai"
    assert resolve_pc16_provider("cohere", "solar-mini", "route-with-nous", "nous_basic") == "cohere"
    assert (
        resolve_pc16_provider("openai", "nous-research/hermes", "codex_nous_chat_completions_adapter", "nous_basic")
        == "openai"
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
    forged = {
        "logical_call_id": "forged-logical",
        "attempt_id": "attempt-original",
        "mirrored_attempt_id": "attempt-original",
        "mirrored_observation": True,
        "duplicate_observation": True,
        "dispatch_kind": "reservation",
        "terminal_outcome": "unsent",
        "attempted_retries": 4,
        "is_fallback": True,
        "fallback": True,
        "parallel_branch": True,
        "unsent_reservation": True,
        "aawm_stream_incomplete_reason": "caller-incomplete",
        "litellm_fork_version": "forged-fork",
    }
    retry = build_pc16_attempt_identity(
        metadata=forged,
        kwargs={
            "litellm_call_id": "call-retry",
            "standard_logging_object": {"attempted_retries": 1},
        },
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        route="codex_responses",
        deployed_revision="forged-fork",
    )
    fallback = build_pc16_attempt_identity(
        metadata=forged,
        kwargs={
            "litellm_call_id": "call-fallback",
            "standard_logging_object": {"is_fallback": True},
        },
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        route="codex_responses",
    )
    reservation = build_pc16_attempt_identity(
        metadata=forged,
        kwargs={
            "litellm_call_id": "call-reserved",
            "standard_logging_object": {"unsent_reservation": True},
        },
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    mirrored = build_pc16_attempt_identity(
        metadata=forged,
        kwargs={"litellm_call_id": "mirrored-copy", "standard_logging_object": {}},
        resolved_provider="xai",
        wire_model="grok-build",
        route="codex_responses",
        deployed_revision="forged-fork",
    )

    assert retry["dispatch_kind"] == "retry"
    assert retry["attempt_ordinal"] == 2
    assert retry["attempt_id"] == "call-retry:retry:2"
    assert retry["logical_call_id"] == "call-retry"
    assert retry["terminal_outcome"] == "completed"
    assert retry["deployed_revision"] != "forged-fork"
    assert fallback["dispatch_kind"] == "fallback"
    assert fallback["attempt_ordinal"] == 1
    assert fallback["attempt_id"] == "call-fallback:fallback:1"
    assert fallback["logical_call_id"] == "call-fallback"
    assert reservation["dispatch_kind"] == "reservation"
    assert reservation["terminal_outcome"] == "unsent"
    assert reservation["attempt_id"] == "call-reserved:reservation:1"
    assert mirrored["mirrored_observation"] is False
    assert mirrored["attempt_id"] == "mirrored-copy"
    assert mirrored["attempt_id"] != "attempt-original"
    assert mirrored["terminal_outcome"] == "completed"
    assert mirrored["dispatch_kind"] == "primary"
    assert mirrored["attempt_ordinal"] == 1
    assert mirrored["logical_call_id"] == "mirrored-copy"
    assert mirrored["resolved_provider"] == "xai"
    assert mirrored["alias"] is None
    assert mirrored["deployed_revision"] != "forged-fork"


def test_extension_failure_does_not_raise_from_attach(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    comparison = types.ModuleType("litellm.integrations.aawm_session_history.pc16_cache_comparison")

    def build_pc16_comparison(_context):
        raise RuntimeError("comparison failed")

    comparison.build_pc16_comparison = build_pc16_comparison
    classification = types.ModuleType("litellm.integrations.aawm_session_history.pc16_cache_classification")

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
                "attempted_retries": 4,
                "is_fallback": True,
                "parallel_branch": True,
                "unsent_reservation": True,
                "aawm_stream_incomplete_reason": "caller-incomplete",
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
    assert evidence["logical_call_id"] == "call-pc16"
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["attempt_id"] == "call-pc16"
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["resolved_provider"] == "openai"
    assert evidence["wire_model"] == "gpt-6-luna"
    assert evidence["alias"] == "basic"
    assert evidence["endpoint"] == "/openai_passthrough/responses"
    assert evidence["cached_read"]["state"] == "explicit_zero"
    assert evidence["account_scope"]["status"] == "unavailable"
    assert evidence["account_scope"]["scope_digest"] is None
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
    muse_alias = [row for row in rows if row["provider_family"] == "muse" and row["route_kind"] == "managed_alias"]
    assert muse_alias and "sota-meta" in muse_alias[0]["note"]
    assert any(row["cache_usage"] == "unobserved" for row in rows)


def test_attach_generation_evidence_swallows_identity_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.pc16_cache_accounting.build_pc16_attempt_identity",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("identity failed")),
    )
    metadata = {"session_id": "kept"}
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs={},
        usage=None,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    assert evidence["comparison"]["reason"] == "diagnostic_failure"
    assert evidence["classification"]["workload"] == "unknown"
    assert metadata["pc16_cache_evidence_v1"] is evidence
    assert metadata["session_id"] == "kept"


def test_default_zero_is_unknown_and_explicit_zero_stays_explicit() -> None:
    from litellm.types.utils import Usage

    default_usage = normalize_pc16_native_counts(Usage(prompt_tokens=11, completion_tokens=1))
    reconstructed = normalize_pc16_native_counts(
        {
            "prompt_tokens": 11,
            "cache_read_input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
        }
    )
    explicit = normalize_pc16_native_counts({"input_tokens": 4, "cache_read_input_tokens": 0})
    missing = normalize_pc16_native_counts(None)

    assert default_usage["cached_read"]["state"] == "unknown"
    assert default_usage["cached_read"]["count"] is None
    assert reconstructed["cached_read"]["state"] == "unknown"
    assert reconstructed["cached_read"]["presence"] == "missing"
    assert explicit["cached_read"]["state"] == "explicit_zero"
    assert explicit["cached_read"]["count"] == 0
    assert missing["cached_read"]["state"] == "missing"
    assert missing["input"]["state"] == "missing"


def test_anthropic_cache_tokens_are_included_in_input_once() -> None:
    native = normalize_pc16_native_counts(
        {
            "input_tokens": 20,
            "cache_read_input_tokens": 5,
            "cache_creation_input_tokens": 6,
        }
    )
    already_normalized = normalize_pc16_native_counts(
        {
            "prompt_tokens": 31,
            "input_tokens": 20,
            "cache_read_input_tokens": 5,
            "cache_creation_input_tokens": 6,
        }
    )

    assert native["input"]["count"] == 31
    assert native["cached_read"]["count"] == 5
    assert native["cache_write"]["count"] == 6
    assert native["cached_read"]["state"] == "positive"
    assert native["cache_write"]["state"] == "cache_creation"
    assert already_normalized["input"]["count"] == 31
    assert already_normalized["cached_read"]["count"] == 5
    assert already_normalized["cache_write"]["count"] == 6


def test_generation_route_inventory_includes_local_and_direct_openrouter() -> None:
    notes = {row["note"] for row in generation_route_inventory()}
    local = [row for row in generation_route_inventory() if row["provider_family"] == "local"]
    openrouter = [row for row in generation_route_inventory() if row["provider_family"] == "openrouter"]

    assert {row["cache_usage"] for row in local} == {"unsupported"}
    assert any("qwen3-heretic-gguf" in row["note"] for row in local)
    assert any("ministral3-3b-adjudicator-q4-k-m" in row["note"] for row in local)
    assert {row["cache_usage"] for row in openrouter} == {"unobserved"}
    assert not any(row["cache_usage"] == "supported" for row in openrouter)
    for model_name in (
        "openrouter/qwen/qwen3.5-flash-02-23",
        "openrouter/qwen/qwen3.6-flash",
        "openrouter/deepseek/deepseek-v4-flash:free",
        "openrouter/inclusionai/ling-2.6-flash",
        "openrouter/*",
    ):
        assert any(model_name in note for note in notes)


def test_merge_preserves_dispatched_attempts() -> None:
    from litellm.integrations.aawm_session_history.sql import (
        _AAWM_SESSION_HISTORY_INSERT_SQL,
        merge_pc16_cache_evidence,
    )

    evidence = {
        "schema_version": 1,
        "attempt_id": "call-final",
        "terminal_outcome": "completed",
        "logical_call_id": "call-final",
        "attempts": {
            "logical-multi:retry:1": {
                "attempt_id": "logical-multi:retry:1",
                "dispatch_kind": "retry",
                "terminal_outcome": "failed",
                "logical_call_id": "call-final",
            },
            "logical-multi:fallback:2": {
                "attempt_id": "logical-multi:fallback:2",
                "dispatch_kind": "fallback",
                "terminal_outcome": "cancelled",
                "logical_call_id": "call-final",
            },
            "call-final": {
                "attempt_id": "call-final",
                "dispatch_kind": "primary",
                "terminal_outcome": "completed",
                "logical_call_id": "call-final",
            },
        },
    }
    attempts = evidence["attempts"]
    failed = attempts["logical-multi:retry:1"]
    cancelled = attempts["logical-multi:fallback:2"]
    assert failed["terminal_outcome"] == "failed"
    assert cancelled["terminal_outcome"] == "cancelled"
    assert len(attempts) == 3
    json.dumps(evidence)

    replay = merge_pc16_cache_evidence(evidence, dict(evidence))
    assert replay["attempts"]["logical-multi:retry:1"]["terminal_outcome"] == "failed"
    partial = merge_pc16_cache_evidence(evidence, {"schema_version": 1, "cached_read": {"count": 0}})
    assert partial == evidence
    other = merge_pc16_cache_evidence(
        evidence,
        {
            "schema_version": 1,
            "attempt_id": "logical-multi:retry:3",
            "terminal_outcome": "failed",
            "dispatch_kind": "retry",
        },
    )
    assert "logical-multi:retry:1" in other["attempts"]
    assert other["attempts"]["logical-multi:retry:3"]["terminal_outcome"] == "failed"
    contradiction = merge_pc16_cache_evidence(
        evidence,
        {
            "schema_version": 1,
            "attempt_id": "logical-multi:retry:1",
            "terminal_outcome": "completed",
            "dispatch_kind": "retry",
        },
    )
    assert contradiction["attempts"]["logical-multi:retry:1"]["terminal_outcome"] == "failed"
    assert contradiction["conflicts"]["logical-multi:retry:1"] is True
    assert "- 'pc16_cache_evidence_v1'" in _AAWM_SESSION_HISTORY_INSERT_SQL
    assert "__PC16_" not in _AAWM_SESSION_HISTORY_INSERT_SQL
    assert "__STORED_ATTEMPTS__" not in _AAWM_SESSION_HISTORY_INSERT_SQL


def test_failure_handler_keeps_a_cancelled_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.aawm_agent_identity import _handle_session_history_failure_event

    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._build_failure_observation_only_record",
        lambda *_args, **_kwargs: {
            "_skip_session_history": True,
            "provider_error_observations": [{"error_class": "cancelled"}],
        },
    )

    class CancelledError(Exception):
        pass

    kwargs = {
        "litellm_call_id": "call-cancelled",
        "custom_llm_provider": "openai",
        "call_type": "responses",
        "model": "gpt-6-luna",
        "exception": CancelledError("stopped"),
        "litellm_params": {"metadata": {"session_id": "pc16-cancelled", "logical_call_id": "logical-cancelled"}},
        "standard_logging_object": {"metadata": {}, "request_tags": []},
        "passthrough_logging_payload": {"request_body": {}},
    }
    _handle_session_history_failure_event(
        kwargs,
        None,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
        log_label="test",
    )

    assert len(queued) == 1
    record = queued[0]
    assert record.get("_skip_session_history") is not True
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "cancelled"
    assert evidence["attempt_id"] == "call-cancelled"
    assert record["provider_error_observations"][0]["error_class"] == "cancelled"


def _logged_send(body: dict):
    """Stamp the posted JSON. The logging envelope stays a different object."""

    import json

    envelope = {"model": "gpt-6-luna", "messages": [{"role": "user", "content": "envelope-not-sent"}]}
    additional = {"complete_input_dict": envelope}
    logging = SimpleNamespace(model_call_details={"additional_args": additional})
    note_pc16_provider_send(logging, SimpleNamespace(content=json.dumps(body).encode("utf-8")))
    return logging


def _trusted_record_account() -> str:
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _remember_selected_zen_provider_account_hash,
    )

    return _remember_selected_zen_provider_account_hash("pc16-record-account")


def _pc16_record_kwargs(call_id, *, body, session="pc16-compaction-session", provider="openai", model="gpt-6-luna"):
    logging = _logged_send(body)
    metadata = {
        "session_id": session,
        "logical_call_id": call_id,
        "provider_account_hash": _trusted_record_account(),
        "litellm_environment": "alpha",
        "client_name": "codex-tui",
        "passthrough_route_family": "codex_responses",
        "user_api_key_request_route": "/openai_passthrough/responses",
    }
    return {
        "litellm_call_id": call_id,
        "custom_llm_provider": provider,
        "call_type": "responses",
        "model": model,
        "start_time": 10,
        "end_time": 20,
        "user_api_key_dict": SimpleNamespace(api_key_hash="principal-compaction"),
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {"metadata": {}, "request_tags": []},
        "passthrough_logging_payload": {"request_body": body},
        "litellm_logging_obj": logging,
        "additional_args": logging.model_call_details["additional_args"],
    }


def test_native_compaction_reaches_the_stored_phase_before_the_next_send() -> None:
    from litellm.integrations.aawm_agent_identity import _build_session_history_record
    from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
        clear_pc16_predecessor_registry,
        record_pc16_durable_acceptance,
    )

    clear_pc16_predecessor_registry()
    compact_body = {
        "model": "gpt-6-luna",
        "messages": [
            {"role": "user", "content": "You are performing a context checkpoint compaction."},
        ],
        "tools": [{"name": "bash", "description": "secret-tool"}],
    }
    compact_record = _build_session_history_record(
        kwargs=_pc16_record_kwargs("compact-send", body=compact_body),
        result={"id": "resp-compact", "model": "gpt-6-luna", "usage": {"prompt_tokens": 4, "completion_tokens": 1}},
        start_time=10,
        end_time=20,
    )
    assert compact_record is not None
    compact_evidence = compact_record["metadata"]["pc16_cache_evidence_v1"]
    assert compact_record["is_compact_summary"] is True
    assert compact_evidence["classification"]["phase"] == "compaction"
    assert compact_evidence["classification"]["workload"] != "compaction"
    assert compact_evidence["classification"]["first_followup"] is None
    record_pc16_durable_acceptance([compact_record])

    follow_body = {
        "model": "gpt-6-luna",
        "messages": [
            {"role": "user", "content": "continue after the summary"},
        ],
        "tools": [{"name": "bash", "description": "secret-tool"}],
    }
    follow_kwargs = _pc16_record_kwargs("post-compact", body=follow_body)
    follow_kwargs["start_time"] = 30
    follow_kwargs["end_time"] = 40
    follow_record = _build_session_history_record(
        kwargs=follow_kwargs,
        result={"id": "resp-post", "model": "gpt-6-luna", "usage": {"prompt_tokens": 6, "completion_tokens": 1}},
        start_time=30,
        end_time=40,
    )
    assert follow_record is not None
    follow_evidence = follow_record["metadata"]["pc16_cache_evidence_v1"]
    assert follow_record["is_compact_summary"] is False
    assert follow_evidence["classification"]["phase"] == "post_compaction"
    assert follow_evidence["classification"]["workload"] != "compaction"
    assert follow_evidence["classification"]["first_followup"] is False
    clear_pc16_predecessor_registry()


def test_stored_evidence_distinguishes_first_and_later_warm_followups() -> None:
    from litellm.integrations.aawm_agent_identity import _build_session_history_record
    from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
        clear_pc16_predecessor_registry,
        record_pc16_durable_acceptance,
    )

    clear_pc16_predecessor_registry()

    def _body(texts):
        return {
            "model": "gpt-6-luna",
            "messages": [{"role": "user", "content": text} for text in texts],
            "tools": [{"name": "bash", "description": "secret-tool"}],
        }

    def _send(call_id, texts, start, end):
        kwargs = _pc16_record_kwargs(call_id, body=_body(texts), session="pc16-followup-session")
        kwargs["start_time"] = start
        kwargs["end_time"] = end
        from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
            _PC16_MEMORY_TOKEN,
        )

        kwargs["litellm_params"]["metadata"]["workload_type"] = "agent_memory"
        kwargs["litellm_params"]["metadata"]["_pc16_memory_token"] = _PC16_MEMORY_TOKEN
        record = _build_session_history_record(
            kwargs=kwargs,
            result={"id": call_id, "model": "gpt-6-luna", "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
            start_time=start,
            end_time=end,
        )
        assert record is not None
        return record

    first = _send("follow-1", ["m0"], 10, 20)
    assert first["metadata"]["pc16_cache_evidence_v1"]["classification"]["workload"] == "memory"
    assert first["metadata"]["pc16_cache_evidence_v1"]["classification"]["workload_source"] == "ingress"
    record_pc16_durable_acceptance([first])
    second = _send("follow-2", ["m0", "m1"], 30, 40)
    stored = second["metadata"]["pc16_cache_evidence_v1"]
    assert stored["classification"]["phase"] == "warm"
    assert stored["classification"]["first_followup"] is True
    assert stored["classification"]["workload"] == "memory"
    record_pc16_durable_acceptance([second])
    third = _send("follow-3", ["m0", "m1", "m2"], 50, 60)
    assert third["metadata"]["pc16_cache_evidence_v1"]["classification"]["phase"] == "warm"
    assert third["metadata"]["pc16_cache_evidence_v1"]["classification"]["first_followup"] is False
    clear_pc16_predecessor_registry()


def _send_body() -> dict:
    return {
        "messages": [{"role": "user", "content": "hello"}],
        "prompt_cache_retention": "24h",
    }


def test_openai_responses_input_stays_inclusive_and_stamped_missing_wins() -> None:
    counted = normalize_pc16_native_counts(
        {
            "input_tokens": 100,
            "input_tokens_details": {
                "cached_tokens": 80,
                "cached_tokens_field_present": True,
            },
        }
    )
    prompt_shape = normalize_pc16_native_counts(
        {
            "prompt_tokens": 100,
            "input_tokens": 100,
            "prompt_tokens_details": {
                "cached_tokens": 80,
                "cached_tokens_field_present": True,
            },
        }
    )
    unstamped = normalize_pc16_native_counts(
        {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0}}
    )
    stamped_missing = normalize_pc16_native_counts(
        {
            "cached_tokens_state": "missing",
            "prompt_tokens": 11,
            "cache_read_input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
        }
    )

    assert counted["input"]["count"] == 100
    assert counted["cached_read"]["count"] == 80
    assert prompt_shape["input"]["count"] == 100
    assert prompt_shape["cached_read"]["count"] == 80
    assert unstamped["input"]["count"] == 100
    assert unstamped["cached_read"]["state"] != "explicit_zero"
    assert unstamped["cached_read"]["state"] == "unknown"
    assert stamped_missing["cached_read"]["state"] == "missing"
    assert stamped_missing["cached_read"]["count"] is None


def test_overlaid_account_hash_is_unavailable_and_label_is_dropped() -> None:
    overlaid = "ab" * 32
    identity = build_pc16_attempt_identity(
        metadata={
            "logical_call_id": "logical-overlay",
            "provider_account_hash": overlaid,
            "scope_digest": "cd" * 32,
            "account_hash": "ef" * 32,
            "account_label": "raw-account-label",
        },
        kwargs={"litellm_call_id": "call-overlay"},
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        route="codex_responses",
    )

    assert identity["account_scope"] == {"status": "unavailable", "scope_digest": None}
    assert "raw-account-label" not in str(identity)
    assert overlaid not in str(identity["account_scope"])


def test_token_principal_digest_and_user_id_is_not_a_principal() -> None:
    import json

    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        _retention,
    )

    assert _retention({"store": False, "prompt_cache_retention": "24h"}) == {
        "store": False,
        "prompt_cache_retention": "24h",
    }
    metadata = {"session_id": "principal-session", "logical_call_id": "call-principal"}
    kwargs = {
        "litellm_call_id": "call-principal",
        "user_api_key_dict": SimpleNamespace(token="hashed-proxy-token"),
        "litellm_logging_obj": _logged_send(_send_body()),
        "standard_logging_object": {"metadata": {}, "request_tags": []},
    }
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs=kwargs,
        usage={
            "input_tokens": 100,
            "input_tokens_details": {
                "cached_tokens": 80,
                "cached_tokens_field_present": True,
            },
        },
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="dev",
        deployed_revision="rev",
    )

    assert evidence is not None
    digest = evidence["bounded_attempt"]["principal_digest"]
    assert isinstance(digest, str) and len(digest) == 64
    assert digest != "hashed-proxy-token"
    rendered = json.dumps(evidence)
    assert "hashed-proxy-token" not in rendered
    assert evidence["input"]["count"] == 100
    assert evidence["comparison"]["reason"] != "scope_mismatch"

    bare = attach_pc16_generation_evidence(
        metadata={"session_id": "principal-session", "logical_call_id": "call-user"},
        kwargs={
            "litellm_call_id": "call-user",
            "user_api_key_dict": SimpleNamespace(user_id="user-only"),
            "additional_args": {
                "complete_input_dict": {"messages": [{"role": "user", "content": "envelope-not-sent"}]},
                "outbound_watermark": {"upstream_sent": True},
                "pc16_provider_send": {
                    "upstream_sent": True,
                    "message_fingerprint": ["a" * 64],
                },
            },
            "standard_logging_object": {"metadata": {}, "request_tags": []},
            "litellm_params": {
                "proxy_server_request": {"body": _send_body(), "headers": {}},
            },
        },
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="dev",
    )
    assert bare is not None
    assert bare["comparison"]["reason"] == "identity_unavailable"
    assert "bounded_attempt" not in bare
    assert "user-only" not in json.dumps(bare)

    unmarked = attach_pc16_generation_evidence(
        metadata={"session_id": "principal-session", "logical_call_id": "call-ingress"},
        kwargs={
            "litellm_call_id": "call-ingress",
            "user_api_key_dict": SimpleNamespace(token="hashed-proxy-token"),
            "additional_args": {"complete_input_dict": _send_body()},
            "litellm_params": {"proxy_server_request": {"body": _send_body()}},
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="dev",
    )
    assert unmarked is not None
    assert unmarked["comparison"]["reason"] == "final_wire_unavailable"
    assert "bounded_attempt" not in unmarked


def _isolated_codex_transport(monkeypatch: pytest.MonkeyPatch, logical_request_id: str) -> dict:
    """Stand-in transport. The real module is not part of this proof."""

    import sys
    from types import ModuleType

    from starlette.requests import Request

    module_name = "litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_prompt_cache_transport"
    attempts: dict = {}
    namespace = {
        "version": 1,
        "logical_request_id": logical_request_id,
        "followup_started_at_utc": "2026-12-16T00:09:00Z",
        "canonical_session_id": "0196c8c1-1111-7ccc-a1a1-000000000001",
        "environment": "dev",
        "predecessor": None,
    }
    stub = ModuleType(module_name)

    def get_prompt_cache_attempt(_request: Request, ordinal: int):
        record = attempts.get(ordinal)
        if record is None:
            return None
        return SimpleNamespace(to_safe_mapping=lambda: dict(record))

    def get_logical_prompt_cache_context(_request: Request):
        return SimpleNamespace(to_namespace_mapping=lambda: dict(namespace))

    stub.get_prompt_cache_attempt = get_prompt_cache_attempt  # type: ignore[attr-defined]
    stub.get_logical_prompt_cache_context = get_logical_prompt_cache_context  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module_name, stub)
    from litellm.proxy.pass_through_endpoints import aawm_adapter_runtime

    monkeypatch.setattr(aawm_adapter_runtime, "codex_prompt_cache_transport", stub, raising=False)
    return {"attempts": attempts, "namespace": namespace}


def _seal_context(**overrides):
    base = {
        "followup_started_at_utc": "2026-12-16T00:09:00Z",
        "history_litellm_call_id": "call-sealed",
        "retry_parent": None,
        "dispatch_state": "dispatched",
        "dispatched_at_utc": "2026-12-16T00:00:10Z",
        "account_label": "raw-account-label",
        "account_hash": "hash-a",
        "model": "gpt-6-luna",
        "is_follow_up": False,
        "turn_state": {
            "received": "received",
            "verified": "verified",
            "final_header_present": True,
        },
        "comparison": None,
        "promotion_ticket": None,
    }
    base.update(overrides)
    return base


def _usage_projection(native, prompt_tokens: int, cached_tokens: int, observed_at: str | None):
    return native.NativeResponseProjection(
        native_terminal_observed_at_utc=observed_at,
        input_tokens=native.NativeUsage("reported", prompt_tokens, native._INPUT_TOKENS_PATH),
        cached_tokens=native.NativeUsage("reported", cached_tokens, native._CACHED_TOKENS_PATH),
    )


def test_one_sealed_primary_is_one_attempt_and_pre_send_is_unsent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_native as native,
    )

    transport = _isolated_codex_transport(monkeypatch, "logical-sealed")
    request = Request({"type": "http", "method": "POST", "path": "/x"})
    transport["attempts"][1] = _seal_context()
    transport["attempts"][2] = _seal_context(
        history_litellm_call_id="call-sealed-retry",
        retry_parent={"litellm_call_id": "call-sealed", "ordinal": 1},
        dispatched_at_utc="2026-12-16T00:01:00Z",
    )
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=1,
            terminal_outcome="completed",
            projection=_usage_projection(native, 100, 80, "2026-12-16T00:00:12Z"),
        )
        is not None
    )
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=2,
            terminal_outcome="failed",
            projection=_usage_projection(native, 40, 10, None),
        )
        is not None
    )
    metadata = {
        "session_id": "sealed-session",
        "logical_call_id": "logical-sealed",
        "provider_account_hash": "ab" * 32,
    }
    native.publish_prompt_cache_attempts(request=request, metadata=metadata, litellm_call_id="call-sealed")
    native.publish_prompt_cache_attempts(request=request, metadata=metadata, litellm_call_id="call-sealed-retry")
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs={
            "litellm_call_id": "call-sealed",
            "start_time": datetime(2026, 12, 16, 0, 5, tzinfo=UTC),
            "end_time": datetime(2026, 12, 16, 0, 5, 30, tzinfo=UTC),
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        usage=None,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="dev",
    )

    assert evidence is not None
    attempts = evidence["attempts"]
    assert evidence["attempt_id"] == "call-sealed"
    assert evidence["logical_call_id"] == "logical-sealed"
    assert "call-sealed:primary:1" not in attempts
    assert set(attempts) == {"call-sealed", "call-sealed-retry"}
    assert attempts["call-sealed"]["dispatch_kind"] == "primary"
    assert attempts["call-sealed"]["input"]["count"] == 100
    assert attempts["call-sealed"]["cached_read"]["count"] == 80
    assert attempts["call-sealed-retry"]["dispatch_kind"] == "retry"
    assert attempts["call-sealed-retry"]["logical_call_id"] == "logical-sealed"
    assert attempts["call-sealed-retry"]["attempt_id"] != evidence["attempt_id"]
    assert attempts["call-sealed-retry"]["input"]["count"] == 40
    primary_started = datetime.fromisoformat("2026-12-16T00:00:10+00:00").timestamp()
    primary_completed = datetime.fromisoformat("2026-12-16T00:00:12+00:00").timestamp()
    retry_started = datetime.fromisoformat("2026-12-16T00:01:00+00:00").timestamp()
    row_started = datetime(2026, 12, 16, 0, 5, tzinfo=UTC).timestamp()
    assert attempts["call-sealed"]["started_at"] == primary_started
    assert attempts["call-sealed"]["completed_at"] == primary_completed
    assert attempts["call-sealed-retry"]["started_at"] == retry_started
    assert attempts["call-sealed-retry"]["completed_at"] is None
    assert attempts["call-sealed"]["started_at"] != row_started
    assert attempts["call-sealed-retry"]["started_at"] != attempts["call-sealed"]["started_at"]
    rendered = json.dumps(evidence)
    assert "raw-account-label" not in rendered
    assert evidence["account_scope"]["status"] == "unavailable"
    assert "response_cost" not in evidence


def test_sealed_pre_send_is_unsent(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_native as native,
    )

    aborted_transport = _isolated_codex_transport(monkeypatch, "logical-aborted")
    aborted_request = Request({"type": "http", "method": "POST", "path": "/x"})
    aborted_transport["attempts"][1] = _seal_context(
        history_litellm_call_id="call-aborted",
        dispatch_state="pre_send_aborted",
        dispatched_at_utc=None,
    )
    assert (
        native.seal_prompt_cache_attempt(
            request=aborted_request,
            ordinal=1,
            terminal_outcome="failed",
        )
        is not None
    )
    aborted = {
        "session_id": "aborted-session",
        "logical_call_id": "logical-aborted",
    }
    native.publish_prompt_cache_attempts(
        request=aborted_request,
        metadata=aborted,
        litellm_call_id="call-aborted",
    )
    unsent = attach_pc16_generation_evidence(
        metadata=aborted,
        kwargs={
            "litellm_call_id": "call-aborted",
            "start_time": datetime(2026, 12, 16, 0, 5, tzinfo=UTC),
            "end_time": datetime(2026, 12, 16, 0, 5, 30, tzinfo=UTC),
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        usage={"prompt_tokens": 10, "completion_tokens": 1},
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    assert unsent is not None
    assert unsent["terminal_outcome"] == "unsent"
    assert unsent["dispatch_kind"] == "reservation"
    assert unsent["attempt_id"] == "call-aborted"
    assert list(unsent["attempts"]) == ["call-aborted"]
    assert unsent["attempts"]["call-aborted"]["terminal_outcome"] == "unsent"
    assert unsent["attempts"]["call-aborted"]["started_at"] is None
    assert unsent["attempts"]["call-aborted"]["completed_at"] is None
    assert "raw-account-label" not in json.dumps(unsent)
    assert "response_cost_usd" not in unsent


def test_hand_marked_previous_models_do_not_drop_sealed_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_native as native,
    )

    transport = _isolated_codex_transport(monkeypatch, "logical-cap")
    request = Request({"type": "http", "method": "POST", "path": "/x"})
    previous_models = []
    for ordinal, retries, prompt_tokens in ((4, 3, 40), (5, 4, 50), (6, 5, 60)):
        transport["attempts"][ordinal] = _seal_context(
            history_litellm_call_id=f"call-cap-{ordinal}",
            retry_parent={"litellm_call_id": "call-cap-1", "ordinal": 1},
            dispatched_at_utc="2026-12-16T00:00:10Z",
        )
        assert (
            native.seal_prompt_cache_attempt(
                request=request,
                ordinal=ordinal,
                terminal_outcome="failed",
                projection=_usage_projection(native, 1, 0, None),
            )
            is not None
        )
        previous_models.append(
            {
                "model": "caller-model",
                "custom_llm_provider": "cohere",
                "exception_type": "InternalServerError",
                "litellm_call_id": f"call-cap-{ordinal}",
                "metadata": {"attempted_retries": retries},
                "_aawm_router_invocation_secret": "caller-secret",
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
            }
        )
    transport["attempts"][2] = _seal_context(
        history_litellm_call_id="call-cap-2",
        retry_parent={"litellm_call_id": "call-cap-1", "ordinal": 1},
        dispatched_at_utc="2026-12-16T00:00:04Z",
    )
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=2,
            terminal_outcome="failed",
            projection=_usage_projection(native, 2, 0, None),
        )
        is not None
    )
    metadata = {
        "session_id": "cap-session",
        "logical_call_id": "logical-cap",
        "attempted_retries": 9,
        "_aawm_router_invocation_secret": "caller-secret",
        "_aawm_router_invocation_retries": list(previous_models),
        "previous_models": previous_models,
    }
    for call_id in ("call-cap-4", "call-cap-5", "call-cap-6", "call-cap-2"):
        native.publish_prompt_cache_attempts(request=request, metadata=metadata, litellm_call_id=call_id)
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs={
            "litellm_call_id": "call-final",
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        usage={"prompt_tokens": 99, "completion_tokens": 1},
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    assert evidence is not None
    stored = evidence["attempts"]
    assert set(stored) == {"call-cap-2", "call-cap-4", "call-cap-5", "call-cap-6", "call-final"}
    assert stored["call-cap-4"]["attempt_ordinal"] == 4
    assert stored["call-cap-4"]["input"]["count"] == 1
    assert stored["call-cap-4"]["wire_model"] == "gpt-6-luna"
    assert stored["call-cap-4"]["resolved_provider"] == "openai"
    assert stored["call-cap-5"]["input"]["count"] == 1
    assert stored["call-cap-6"]["input"]["count"] == 1
    assert stored["call-cap-2"]["attempt_ordinal"] == 2
    assert stored["call-cap-2"]["input"]["count"] == 2
    assert stored["call-final"]["input"]["count"] == 99
    rendered = json.dumps(evidence)
    assert "caller-model" not in rendered
    assert "cohere" not in rendered
    for fresh in ("logical-cap:retry:1", "logical-cap:retry:2", "logical-cap:retry:3"):
        assert fresh not in stored


def test_unmarked_caller_tail_does_not_drop_sealed_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_native as native,
    )

    transport = _isolated_codex_transport(monkeypatch, "logical-sealed-tail")
    request = Request({"type": "http", "method": "POST", "path": "/x"})
    clocks = {
        1: ("2026-12-16T00:00:01Z", "2026-12-16T00:00:02Z"),
        2: ("2026-12-16T00:00:03Z", "2026-12-16T00:00:04Z"),
        3: ("2026-12-16T00:00:05Z", "2026-12-16T00:00:06Z"),
        4: ("2026-12-16T00:00:07Z", "2026-12-16T00:00:08Z"),
    }
    inputs = {1: 40, 2: 80, 3: 120, 4: 160}
    for ordinal, prompt_tokens in inputs.items():
        dispatched_at, observed_at = clocks[ordinal]
        call_id = f"call-seal-{ordinal}"
        transport["attempts"][ordinal] = _seal_context(
            history_litellm_call_id=call_id,
            retry_parent=None if ordinal == 1 else {"litellm_call_id": "call-seal-1", "ordinal": 1},
            dispatched_at_utc=dispatched_at,
            model="gpt-6-luna",
        )
        assert (
            native.seal_prompt_cache_attempt(
                request=request,
                ordinal=ordinal,
                terminal_outcome="failed",
                projection=_usage_projection(native, prompt_tokens, 4, observed_at),
            )
            is not None
        )
    previous_models = []
    for ordinal, prompt_tokens in ((2, 989), (3, 990), (4, 991)):
        previous_models.append(
            {
                "model": "caller-model",
                "custom_llm_provider": "cohere",
                "exception_type": "InternalServerError",
                "litellm_call_id": f"call-seal-{ordinal}",
                "metadata": {"attempted_retries": ordinal - 1},
                "usage": _native_provider_usage(prompt_tokens, 1, 1),
            }
        )
    metadata = {
        "session_id": "sealed-tail-session",
        "logical_call_id": "logical-sealed-tail",
        "previous_models": previous_models,
        "user_api_key_request_route": "/openai_passthrough/responses",
        "passthrough_route_family": "codex_responses",
    }
    for ordinal in inputs:
        native.publish_prompt_cache_attempts(
            request=request,
            metadata=metadata,
            litellm_call_id=f"call-seal-{ordinal}",
        )
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs={
            "litellm_call_id": "call-seal-1",
            "exception": RuntimeError("upstream failed"),
            "start_time": datetime(2026, 12, 16, 0, 9, tzinfo=UTC),
            "end_time": datetime(2026, 12, 16, 0, 9, 30, tzinfo=UTC),
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        usage=_native_provider_usage(999, 1, 1),
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    assert evidence is not None
    stored = evidence["attempts"]
    assert set(stored) == {f"call-seal-{ordinal}" for ordinal in inputs}
    assert evidence["endpoint"] == "/openai_passthrough/responses"
    for ordinal, prompt_tokens in inputs.items():
        attempt = stored[f"call-seal-{ordinal}"]
        dispatched_at, observed_at = clocks[ordinal]
        assert attempt["attempt_ordinal"] == ordinal
        assert attempt["wire_model"] == "gpt-6-luna"
        assert attempt["resolved_provider"] == "openai"
        assert attempt["input"]["count"] == prompt_tokens
        assert attempt["cached_read"]["count"] == 4
        assert attempt["started_at"] == datetime.fromisoformat(dispatched_at.replace("Z", "+00:00")).timestamp()
        assert attempt["completed_at"] == datetime.fromisoformat(observed_at.replace("Z", "+00:00")).timestamp()
        assert attempt["attempt_id"] == f"call-seal-{ordinal}"
    rendered = json.dumps(evidence)
    revision = evidence.get("deployed_revision")
    if isinstance(revision, str) and revision:
        rendered = rendered.replace(revision, "")
    assert "caller-model" not in rendered
    assert "cohere" not in rendered
    for forged in (989, 990, 991, 999):
        assert str(forged) not in rendered


def _same_call_retry_metadata(monkeypatch: pytest.MonkeyPatch, suffix: str, primary_tokens: int | None) -> dict:
    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_native as native,
    )

    logical = f"logical-{suffix}"
    call_id = f"call-{suffix}"
    transport = _isolated_codex_transport(monkeypatch, logical)
    request = Request({"type": "http", "method": "POST", "path": "/x"})
    transport["attempts"][1] = _seal_context(history_litellm_call_id=call_id)
    transport["attempts"][2] = _seal_context(
        history_litellm_call_id=call_id,
        retry_parent={"litellm_call_id": call_id, "ordinal": 1},
        dispatched_at_utc="2026-12-16T00:01:00Z",
    )
    primary_projection = None
    if primary_tokens is not None:
        primary_projection = _usage_projection(native, primary_tokens, 4, "2026-12-16T00:00:12Z")
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=1,
            terminal_outcome="failed",
            projection=primary_projection,
        )
        is not None
    )
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=2,
            terminal_outcome="completed",
            projection=_usage_projection(native, 80, 9, "2026-12-16T00:01:02Z"),
        )
        is not None
    )
    metadata = {
        "session_id": f"session-{suffix}",
        "logical_call_id": logical,
        "mirrored_observation": True,
        "duplicate_observation": True,
        "attempt_id": "forged-attempt",
        "dispatch_kind": "reservation",
        "terminal_outcome": "unsent",
        "pc16_terminal_outcome": "unsent",
    }
    native.publish_prompt_cache_attempts(request=request, metadata=metadata, litellm_call_id=call_id)
    metadata["codex_prompt_cache_v1"]["attempts"]["9"] = {
        "ordinal": 9,
        "litellm_call_id": call_id,
        "terminal_outcome": "completed",
        "attempt_id": "forged-ninth",
        "dispatch_kind": "retry",
        "_pc16_attempt_token": "not-the-process-token",
    }
    return metadata


@pytest.mark.parametrize(
    ("suffix", "primary_tokens"),
    [("usage", 12), ("bare", None)],
)
def test_sealed_retry_success_keeps_the_failed_primary(
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    primary_tokens: int | None,
) -> None:
    """A sealed ordinal-2 success is the callback. It does not mint a third send."""

    import json

    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    logical = f"logical-{suffix}"
    call_id = f"call-{suffix}"
    primary_id = call_id
    retry_id = f"{logical}:retry:2"
    metadata = _same_call_retry_metadata(monkeypatch, suffix, primary_tokens)
    envelope = {"messages": [{"role": "user", "content": "envelope-not-sent"}]}
    kwargs = {
        "litellm_call_id": call_id,
        "custom_llm_provider": "openai",
        "call_type": "responses",
        "model": "gpt-6-luna",
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {"metadata": {}, "request_tags": []},
        "passthrough_logging_payload": {"request_body": {}},
        "additional_args": {"complete_input_dict": envelope},
    }
    record = _build_session_history_record(
        kwargs=kwargs,
        result={
            "id": f"resp-{suffix}",
            "model": "gpt-6-luna",
            "usage": {
                "prompt_tokens": 80,
                "completion_tokens": 3,
                "prompt_tokens_details": {
                    "cached_tokens": 9,
                    "cached_tokens_field_present": True,
                },
            },
        },
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert record is not None
    assert kwargs["additional_args"]["complete_input_dict"] is envelope
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    attempts = evidence["attempts"]
    assert set(attempts) == {primary_id, retry_id}
    assert f"{logical}:retry:3" not in attempts
    assert "forged-attempt" not in attempts
    assert "forged-ninth" not in attempts
    primary = attempts[primary_id]
    retry = attempts[retry_id]
    assert evidence["attempt_id"] == retry_id
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["mirrored_observation"] is False
    assert primary["dispatch_kind"] == "primary"
    assert primary["terminal_outcome"] == "failed"
    assert primary["attempt_ordinal"] == 1
    assert primary["mirrored_observation"] is False
    assert retry["dispatch_kind"] == "retry"
    assert retry["terminal_outcome"] == "completed"
    assert retry["attempt_ordinal"] == 2
    assert retry["input"]["count"] == 80
    assert retry["cached_read"]["count"] == 9
    if primary_tokens is None:
        assert primary["input"]["count"] is None
    else:
        assert primary["input"]["count"] == primary_tokens
        assert primary["cached_read"]["count"] == 4
    rendered = json.dumps(record["metadata"])
    assert "_pc16_attempt_token" not in rendered
    assert "not-the-process-token" not in rendered
    assert "raw-account-label" not in rendered


def test_preflight_false_is_unsent_and_a_missing_flag_is_not() -> None:
    from litellm.integrations import aawm_agent_identity as identity
    from litellm.proxy._types import ProxyException

    def _kwargs(call_id: str) -> dict:
        return {
            "litellm_call_id": call_id,
            "custom_llm_provider": "nous",
            "model": "stealth/ox-alpha",
            "response_cost": 3.5,
            "litellm_params": {
                "metadata": {
                    "session_id": f"session-{call_id}",
                    "logical_call_id": f"logical-{call_id}",
                    "usage_input_tokens": 40,
                    "usage_output_tokens": 8,
                    "usage_total_tokens": 48,
                    "response_cost": 3.5,
                }
            },
            "standard_logging_object": {
                "metadata": {},
                "request_tags": [],
                "response_cost": 3.5,
                "response": {"usage": {"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48}},
            },
        }

    preflight = ProxyException(
        message="Nous credential preflight failed.",
        type="invalid_request_error",
        param="model",
        code=400,
    )
    preflight.attempted_provider_call = False
    unsent_kwargs = _kwargs("preflight")
    unsent_kwargs["exception"] = preflight
    unsent = identity._pc16_failure_generation_record(
        unsent_kwargs,
        preflight,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert unsent is not None
    assert unsent["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "unsent"
    assert unsent["input_tokens"] == 0
    assert unsent["output_tokens"] == 0
    assert unsent["total_tokens"] == 0
    assert unsent.get("response_cost_usd") in (None, 0, 0.0)

    sent = ProxyException(
        message="upstream failed",
        type="internal_server_error",
        param="model",
        code=500,
    )
    sent_kwargs = _kwargs("sent")
    sent_kwargs["exception"] = sent
    billed = identity._pc16_failure_generation_record(
        sent_kwargs,
        {"usage": {"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48}},
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert billed is not None
    assert billed["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "failed"
    assert billed["input_tokens"] == 40
    assert billed["output_tokens"] == 8

    text_kwargs = _kwargs("text")
    mentioned = RuntimeError("provider response mentions pre_send_aborted")
    mentioned.attempted_provider_call = True  # type: ignore[attr-defined]
    text_kwargs["exception"] = mentioned
    text_kwargs["response_cost"] = 0.002
    text_billed = identity._pc16_failure_generation_record(
        text_kwargs,
        {
            "error": {"message": "provider response mentions pre_send_aborted"},
            "usage": {"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48},
        },
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert text_billed is not None
    assert text_billed["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "failed"
    assert text_billed["input_tokens"] == 40
    assert text_billed["output_tokens"] == 8
    assert text_billed["response_cost_usd"] == pytest.approx(0.002)

    exact_kwargs = _kwargs("exact-pre-send")
    exact_kwargs["exception"] = RuntimeError("pre_send_aborted")
    exact_unsent = identity._pc16_failure_generation_record(
        exact_kwargs,
        None,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert exact_unsent is not None
    assert exact_unsent["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "unsent"
    assert exact_unsent["input_tokens"] == 0
    assert exact_unsent.get("response_cost_usd") in (None, 0, 0.0)


def _native_provider_usage(prompt_tokens: int, cached_tokens: int, completion_tokens: int = 0) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
            "cached_tokens_field_present": True,
        },
    }


def _publish_native_failure(
    monkeypatch: pytest.MonkeyPatch,
    *,
    logical: str,
    call_id: str,
    outcome: str,
    seal_usage: bool = True,
) -> dict:
    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_native as native,
    )

    transport = _isolated_codex_transport(monkeypatch, logical)
    request = Request({"type": "http", "method": "POST", "path": "/x"})
    transport["attempts"][1] = _seal_context(history_litellm_call_id=call_id)
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=1,
            terminal_outcome=outcome,
            projection=_usage_projection(native, 40, 4, "2026-12-16T00:00:12Z") if seal_usage else None,
        )
        is not None
    )
    metadata = {
        "session_id": f"session-{call_id}",
        "codex_prompt_cache_v1": {
            "version": 1,
            "logical_request_id": "from-client",
            "canonical_session_id": "from-client",
            "environment": "from-client",
            "followup_started_at_utc": "from-client",
            "predecessor": {"litellm_call_id": "from-client", "ordinal": 9},
            "attempts": {
                "1": {
                    "ordinal": 1,
                    "litellm_call_id": "from-client",
                    "terminal_outcome": "completed",
                    "attempt_id": "from-client",
                }
            },
        },
    }
    native.publish_prompt_cache_attempts(request=request, metadata=metadata, litellm_call_id=call_id)
    return metadata


def _native_failure_record(metadata: dict, call_id: str, *, cost: float = 0.002):
    from litellm.integrations import aawm_agent_identity as identity

    usage = _native_provider_usage(40, 4)
    metadata["usage_input_tokens"] = 40
    metadata["usage_output_tokens"] = 0
    metadata["usage_total_tokens"] = 40
    metadata["response_cost"] = cost
    kwargs = {
        "litellm_call_id": call_id,
        "custom_llm_provider": "openai",
        "model": "gpt-6-luna",
        "response_cost": cost,
        "exception": RuntimeError("upstream failed"),
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {
            "metadata": {},
            "request_tags": [],
            "response_cost": cost,
            "response": {"usage": usage},
        },
    }
    return identity._pc16_failure_generation_record(
        kwargs,
        {"usage": usage},
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )


def test_one_native_failure_stays_one_attempt_on_the_server_logical_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logical = "verified-logical"
    call_id = "call-native-fail"
    metadata = _publish_native_failure(
        monkeypatch,
        logical=logical,
        call_id=call_id,
        outcome="failed",
    )
    namespace = metadata["codex_prompt_cache_v1"]
    assert namespace["logical_request_id"] == logical
    assert namespace["canonical_session_id"] == "0196c8c1-1111-7ccc-a1a1-000000000001"
    assert namespace["environment"] == "dev"
    assert namespace["predecessor"] is None
    assert namespace["attempts"]["1"]["litellm_call_id"] == call_id
    assert namespace["attempts"]["1"]["input_tokens"]["value"] == 40
    assert namespace["attempts"]["1"]["cached_tokens"]["value"] == 4

    record = _native_failure_record(metadata, call_id)
    assert record is not None
    assert record["input_tokens"] == 40
    assert record["response_cost_usd"] == pytest.approx(0.002)
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    attempts = evidence["attempts"]
    assert evidence["logical_call_id"] == logical
    assert set(attempts) == {call_id}
    attempt = attempts[call_id]
    assert attempt["attempt_ordinal"] == 1
    assert attempt["terminal_outcome"] == "failed"
    assert attempt["dispatch_kind"] == "primary"
    assert attempt["input"]["count"] == 40
    assert attempt["cached_read"]["count"] == 4


def test_native_failure_callback_with_a_different_row_id_stays_one_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure row can observe the sealed primary under its own logging id.

    Publication keeps the sealed primary call id, so the accounting path must
    bind the later failed callback to that seal instead of minting a second
    primary. Provider refusals carry no usage, so no cost may appear either.
    """

    from datetime import datetime

    from litellm.integrations import aawm_agent_identity as identity

    logical = "refused-logical"
    primary_call_id = "refused-primary"
    callback_call_id = "refused-callback"
    metadata = _publish_native_failure(
        monkeypatch,
        logical=logical,
        call_id=primary_call_id,
        outcome="failed",
        seal_usage=False,
    )
    kwargs = {
        "litellm_call_id": callback_call_id,
        "call_type": "pass_through_endpoint",
        "custom_llm_provider": "openai",
        "model": "gpt-6-luna",
        "exception": RuntimeError("upstream refused the request"),
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {"metadata": {}, "request_tags": []},
    }
    row = identity._pc16_failure_generation_record(
        kwargs,
        None,
        "2026-12-16T00:00:11Z",
        "2026-12-16T00:00:12Z",
    )
    assert row is not None
    assert row["litellm_call_id"] == callback_call_id
    evidence = row["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["logical_call_id"] == logical
    attempts = evidence["attempts"]
    assert set(attempts) == {primary_call_id}
    attempt = attempts[primary_call_id]
    assert attempt["dispatch_kind"] == "primary"
    assert attempt["attempt_ordinal"] == 1
    assert attempt["terminal_outcome"] == "failed"
    sealed_start = datetime.fromisoformat("2026-12-16T00:00:10Z")
    assert attempt["started_at"] == sealed_start.timestamp()
    assert attempt["completed_at"] is None
    assert row["input_tokens"] in (None, 0)
    assert row.get("response_cost_usd") in (None, 0, 0.0)


@pytest.mark.parametrize("outcome", ["cancelled", "incomplete"])
def test_sealed_terminal_is_not_rewritten_as_a_failed_retry(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    call_id = f"call-native-{outcome}"
    metadata = _publish_native_failure(
        monkeypatch,
        logical="verified-logical",
        call_id=call_id,
        outcome=outcome,
    )
    record = _native_failure_record(metadata, call_id)
    assert record is not None
    attempts = record["metadata"]["pc16_cache_evidence_v1"]["attempts"]
    assert set(attempts) == {call_id}
    assert attempts[call_id]["terminal_outcome"] == outcome
    assert attempts[call_id]["attempt_ordinal"] == 1
    assert attempts[call_id]["input"]["count"] == 40
    assert attempts[call_id]["cached_read"]["count"] == 4
    assert record["input_tokens"] == 40
    assert record["response_cost_usd"] == pytest.approx(0.002)


def test_caller_unsent_flag_keeps_provider_usage_with_and_without_a_seal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations import aawm_agent_identity as identity

    usage = _native_provider_usage(40, 4)
    bare = {
        "session_id": "session-unsent-flag",
        "logical_call_id": "logical-unsent-flag",
        "terminal_outcome": "unsent",
        "usage_input_tokens": 40,
        "usage_output_tokens": 0,
        "usage_total_tokens": 40,
        "response_cost": 0.002,
    }
    kwargs = {
        "litellm_call_id": "call-unsent-flag",
        "custom_llm_provider": "openai",
        "model": "gpt-6-luna",
        "response_cost": 0.002,
        "exception": RuntimeError("upstream failed"),
        "litellm_params": {"metadata": bare},
        "standard_logging_object": {
            "metadata": {},
            "request_tags": [],
            "response_cost": 0.002,
            "response": {"usage": usage},
        },
    }
    unsent_flag = identity._pc16_failure_generation_record(
        kwargs,
        {"usage": usage},
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert unsent_flag is not None
    assert unsent_flag["input_tokens"] == 40
    assert unsent_flag["response_cost_usd"] == pytest.approx(0.002)
    assert unsent_flag["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "failed"

    sealed = _publish_native_failure(
        monkeypatch,
        logical="verified-logical",
        call_id="call-unsent-sealed",
        outcome="failed",
    )
    sealed["terminal_outcome"] = "unsent"
    sealed_record = _native_failure_record(sealed, "call-unsent-sealed")
    assert sealed_record is not None
    assert sealed_record["input_tokens"] == 40
    assert sealed_record["response_cost_usd"] == pytest.approx(0.002)
    sealed_attempts = sealed_record["metadata"]["pc16_cache_evidence_v1"]["attempts"]
    assert set(sealed_attempts) == {"call-unsent-sealed"}
    assert sealed_attempts["call-unsent-sealed"]["terminal_outcome"] == "failed"
    assert sealed_attempts["call-unsent-sealed"]["input"]["count"] == 40
    assert sealed_attempts["call-unsent-sealed"]["cached_read"]["count"] == 4


def _caller_previous_entry(call_id: str, ordinal: int, prompt_tokens: int) -> dict:
    return {
        "model": "gpt-6-luna",
        "custom_llm_provider": "openai",
        "exception_type": "InternalServerError",
        "litellm_call_id": call_id,
        "metadata": {"attempted_retries": ordinal - 1},
        "usage": _native_provider_usage(prompt_tokens, 0, 1),
    }


def test_unsealed_failure_does_not_store_a_caller_988_attempt() -> None:
    from litellm.integrations import aawm_agent_identity as identity

    call_id = "call-unsealed-988"
    usage = _native_provider_usage(40, 4)
    metadata = {
        "session_id": "session-unsealed-988",
        "logical_call_id": "logical-unsealed-988",
        "previous_models": [_caller_previous_entry(call_id, 1, 988)],
        "usage_input_tokens": 40,
        "usage_output_tokens": 0,
        "usage_total_tokens": 40,
        "response_cost": 0.002,
    }
    record = identity._pc16_failure_generation_record(
        {
            "litellm_call_id": call_id,
            "custom_llm_provider": "openai",
            "model": "gpt-6-luna",
            "response_cost": 0.002,
            "exception": RuntimeError("upstream failed"),
            "litellm_params": {"metadata": metadata},
            "standard_logging_object": {
                "metadata": {},
                "request_tags": [],
                "response_cost": 0.002,
                "response": {"usage": usage},
            },
        },
        {"usage": usage},
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert record is not None
    attempts = record["metadata"]["pc16_cache_evidence_v1"]["attempts"]
    assert set(attempts) == {call_id}
    assert attempts[call_id]["input"]["count"] == 40
    assert attempts[call_id]["cached_read"]["count"] == 4
    assert record["input_tokens"] == 40
    assert record["response_cost_usd"] == pytest.approx(0.002)


def test_unmarked_previous_models_do_not_add_a_988_failure_beside_success() -> None:
    import json

    call_id = "call-unsealed-success"
    metadata = {
        "session_id": "session-unsealed-success",
        "logical_call_id": "logical-unsealed-success",
        "attempted_retries": 4,
        "previous_models": [_caller_previous_entry(call_id, 1, 988)],
        "user_api_key_request_route": "/openai_passthrough/responses",
    }
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs={
            "litellm_call_id": call_id,
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        usage=_native_provider_usage(80, 9, 3),
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    assert evidence is not None
    attempts = evidence["attempts"]
    assert set(attempts) == {call_id}
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["endpoint"] == "/openai_passthrough/responses"
    assert attempts[call_id]["input"]["count"] == 80
    assert attempts[call_id]["cached_read"]["count"] == 9
    rendered = json.dumps(evidence)
    assert "988" not in rendered


def test_same_call_caller_tail_does_not_replace_the_failed_seal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "call-seal-repeat"
    metadata = _publish_native_failure(
        monkeypatch,
        logical="verified-logical",
        call_id=call_id,
        outcome="failed",
    )
    metadata["previous_models"] = [
        _caller_previous_entry(call_id, 1, 988),
        _caller_previous_entry(call_id, 2, 989),
        _caller_previous_entry(call_id, 3, 990),
    ]
    record = _native_failure_record(metadata, call_id)
    assert record is not None
    attempts = record["metadata"]["pc16_cache_evidence_v1"]["attempts"]
    assert set(attempts) == {call_id}
    attempt = attempts[call_id]
    assert attempt["terminal_outcome"] == "failed"
    assert attempt["input"]["count"] == 40
    assert attempt["cached_read"]["count"] == 4
    assert isinstance(attempt["started_at"], (int, float))
    assert isinstance(attempt["completed_at"], (int, float))
    assert record["input_tokens"] == 40
    assert record["response_cost_usd"] == pytest.approx(0.002)


def test_output_only_usage_survives_a_caller_unsent_label() -> None:
    from litellm.integrations import aawm_agent_identity as identity

    usage = {"prompt_tokens": 0, "completion_tokens": 8, "total_tokens": 8}
    base = {
        "session_id": "session-output-only",
        "logical_call_id": "logical-output-only",
    }

    def _record(metadata: dict):
        return identity._pc16_failure_generation_record(
            {
                "litellm_call_id": "call-output-only",
                "custom_llm_provider": "openai",
                "model": "gpt-6-luna",
                "response_cost": 0.002,
                "exception": RuntimeError("upstream failed"),
                "litellm_params": {"metadata": metadata},
                "standard_logging_object": {
                    "metadata": {},
                    "request_tags": [],
                    "response_cost": 0.002,
                    "response": {"usage": usage},
                },
            },
            {"usage": usage},
            "2026-12-16T00:00:00Z",
            "2026-12-16T00:00:01Z",
        )

    control = _record(dict(base))
    flagged = _record({**base, "terminal_outcome": "unsent"})
    assert control is not None and flagged is not None
    assert control["output_tokens"] == flagged["output_tokens"] == 8
    assert control["response_cost_usd"] == pytest.approx(0.002)
    assert flagged["response_cost_usd"] == pytest.approx(0.002)
    assert flagged["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "failed"


def test_response_object_not_dispatched_is_unsent_without_a_kwargs_exception() -> None:
    from litellm.integrations import aawm_agent_identity as identity
    from litellm.proxy._types import ProxyException

    response_obj = ProxyException(
        message="provider was not called",
        type="invalid_request_error",
        param="model",
        code=400,
    )
    response_obj.attempted_provider_call = False
    usage = _native_provider_usage(40, 4, 8)
    record = identity._pc16_failure_generation_record(
        {
            "litellm_call_id": "call-response-unsent",
            "custom_llm_provider": "openai",
            "model": "gpt-6-luna",
            "response_cost": 0.002,
            "litellm_params": {
                "metadata": {
                    "session_id": "session-response-unsent",
                    "logical_call_id": "logical-response-unsent",
                    "usage_input_tokens": 40,
                    "usage_output_tokens": 8,
                    "response_cost": 0.002,
                }
            },
            "standard_logging_object": {
                "metadata": {},
                "request_tags": [],
                "response_cost": 0.002,
                "response": {"usage": usage},
            },
        },
        response_obj,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert record is not None
    assert record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == "unsent"
    assert record["input_tokens"] == 0
    assert record["output_tokens"] == 0
    assert record.get("response_cost_usd") in (None, 0, 0.0)


def test_caller_previous_models_do_not_displace_the_sealed_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "call-native-previous"
    metadata = _publish_native_failure(
        monkeypatch,
        logical="verified-logical",
        call_id=call_id,
        outcome="failed",
    )
    metadata["previous_models"] = [
        {
            "model": "gpt-6-other",
            "custom_llm_provider": "openai",
            "exception_type": "InternalServerError",
            "litellm_call_id": "call-from-caller",
            "metadata": {"attempted_retries": 0},
            "usage": _native_provider_usage(7, 1, 1),
        },
        {
            "model": "gpt-6-luna",
            "custom_llm_provider": "openai",
            "exception_type": "InternalServerError",
            "litellm_call_id": call_id,
            "metadata": {"attempted_retries": 4},
            "usage": _native_provider_usage(7, 1, 1),
        },
    ]
    record = _native_failure_record(metadata, call_id)
    assert record is not None
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    attempts = evidence["attempts"]
    assert evidence["logical_call_id"] == "verified-logical"
    assert set(attempts) == {call_id}
    assert attempts[call_id]["attempt_ordinal"] == 1
    assert attempts[call_id]["input"]["count"] == 40
    assert attempts[call_id]["cached_read"]["count"] == 4
    assert "call-from-caller" not in attempts


def _typed_failure_response():
    import litellm

    return litellm.ModelResponse(
        model="gpt-6-luna",
        choices=[{"message": {"role": "assistant", "content": "pre_send_aborted"}}],
        usage=litellm.Usage(
            prompt_tokens=40,
            completion_tokens=3,
            total_tokens=43,
            prompt_tokens_details={"cached_tokens": 4},
        ),
    )


def _typed_failure_kwargs(call_id: str, metadata: dict) -> dict:
    return {
        "litellm_call_id": call_id,
        "custom_llm_provider": "openai",
        "model": "gpt-6-luna",
        "response_cost": 0.002,
        "exception": RuntimeError("upstream failed"),
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {"metadata": {}, "request_tags": []},
    }


def test_typed_usage_survives_an_unsent_flag() -> None:
    from litellm.integrations import aawm_agent_identity as identity

    call_id = "call-typed-usage"
    response = _typed_failure_response()
    base = {
        "session_id": "session-typed-usage",
        "logical_call_id": call_id,
    }
    control = identity._pc16_failure_generation_record(
        _typed_failure_kwargs(call_id, dict(base)),
        response,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    flagged = identity._pc16_failure_generation_record(
        _typed_failure_kwargs(call_id, {**base, "terminal_outcome": "unsent"}),
        response,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert control is not None and flagged is not None
    assert flagged["input_tokens"] == control["input_tokens"] == 40
    assert flagged["response_cost_usd"] == pytest.approx(0.002)
    assert control["response_cost_usd"] == pytest.approx(0.002)
    for record in (control, flagged):
        evidence = record["metadata"]["pc16_cache_evidence_v1"]
        assert evidence["terminal_outcome"] == "failed"
        assert evidence["input"]["count"] == 40
        assert evidence["cached_read"]["count"] == 4
        assert record["input_tokens"] == evidence["input"]["count"]
        assert record["cache_read_input_tokens"] == evidence["cached_read"]["count"]


def test_sealed_failed_usage_survives_a_pre_send_mention(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations import aawm_agent_identity as identity

    call_id = "call-sealed-mention"
    metadata = _publish_native_failure(
        monkeypatch,
        logical="verified-logical",
        call_id=call_id,
        outcome="failed",
    )
    mentioned = RuntimeError("provider response mentions pre_send_aborted")
    mentioned.attempted_provider_call = True  # type: ignore[attr-defined]
    usage = _native_provider_usage(40, 4)
    metadata["response_cost"] = 0.002
    record = identity._pc16_failure_generation_record(
        {
            "litellm_call_id": call_id,
            "custom_llm_provider": "openai",
            "model": "gpt-6-luna",
            "response_cost": 0.002,
            "exception": mentioned,
            "litellm_params": {"metadata": metadata},
            "standard_logging_object": {
                "metadata": {},
                "request_tags": [],
                "response_cost": 0.002,
                "response": {"usage": usage},
            },
        },
        {
            "error": {"message": "provider response mentions pre_send_aborted"},
            "attempted_provider_call": True,
            "usage": usage,
        },
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert record is not None
    assert record["input_tokens"] == 40
    assert record["cache_read_input_tokens"] == 4
    assert record["response_cost_usd"] == pytest.approx(0.002)
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    attempt = evidence["attempts"][call_id]
    assert evidence["terminal_outcome"] == "failed"
    assert attempt["terminal_outcome"] == "failed"
    assert attempt["input"]["count"] == 40
    assert attempt["cached_read"]["count"] == 4


def test_choice_text_does_not_unbill_a_sealed_native_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations import aawm_agent_identity as identity

    call_id = "call-choice-text"
    metadata = _publish_native_failure(
        monkeypatch,
        logical="verified-logical",
        call_id=call_id,
        outcome="failed",
    )
    record = identity._pc16_failure_generation_record(
        _typed_failure_kwargs(call_id, metadata),
        _typed_failure_response(),
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert record is not None
    assert record["input_tokens"] == 40
    assert record["response_cost_usd"] == pytest.approx(0.002)
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    attempt = evidence["attempts"][call_id]
    assert evidence["terminal_outcome"] == "failed"
    assert attempt["terminal_outcome"] == "failed"
    assert attempt["attempt_ordinal"] == 1
    assert evidence["input"]["count"] == attempt["input"]["count"] == record["input_tokens"] == 40
    assert evidence["cached_read"]["count"] == attempt["cached_read"]["count"] == record["cache_read_input_tokens"] == 4


def _cause_kwargs(call_id: str, *, exception: BaseException | None = None) -> dict:
    logging = _logged_send(_send_body())
    kwargs = {
        "litellm_call_id": call_id,
        "user_api_key_dict": SimpleNamespace(token="hashed-proxy-token"),
        "litellm_logging_obj": logging,
        "additional_args": logging.model_call_details["additional_args"],
        "standard_logging_object": {
            "metadata": {},
            "request_tags": [],
            "error_information": {
                "error_code": "caller-forged-logging-code",
                "error_message": "logging body must-not-store-cause-body",
            },
        },
    }
    if exception is not None:
        kwargs["exception"] = exception
    return kwargs


def test_caller_cause_is_absent_and_parsed_provider_code_stays_bounded() -> None:
    import json

    caller_body = 'caller body {"prompt":"secret-cause-text"} authorization: Bearer leaked-cause'
    caller_code = "caller_forged_code"

    def _local(code: object | None = None, status_code: int | None = None) -> ValueError:
        exc = ValueError("isolated local diagnostic")
        if code is not None:
            exc.code = code  # type: ignore[attr-defined]
        if status_code is not None:
            exc.status_code = status_code  # type: ignore[attr-defined]
        return exc

    cases = (
        (None, None),
        ("prefix_changed", None),
        ("retention_expired", None),
        ("arbitrary_private_value", None),
        ("rate_limit_exceeded", None),
        (None, 503),
    )
    for index, (code, status_code) in enumerate(cases):
        evidence = attach_pc16_generation_evidence(
            metadata={
                "session_id": "cause-session",
                "logical_call_id": f"call-cause-{index}",
                "provider_reported_cause": caller_body if code is None else caller_code,
            },
            kwargs=_cause_kwargs(
                f"call-cause-{index}",
                exception=None if code is None and status_code is None else _local(code, status_code),
            ),
            usage={"input_tokens": 4, "cache_read_input_tokens": 0},
            resolved_provider="openai",
            wire_model="gpt-6-luna",
            environment="dev",
        )
        assert evidence is not None
        assert "provider_reported_cause" not in evidence["bounded_attempt"]
        assert evidence["comparison"].get("provider_reported_cause") is None
        rendered = json.dumps(evidence)
        assert caller_body not in rendered
        assert caller_code not in rendered
        assert "secret-cause-text" not in rendered
        assert "leaked-cause" not in rendered
        assert "isolated local diagnostic" not in rendered
        assert "caller-forged-logging-code" not in rendered
        assert "must-not-store-cause-body" not in rendered
        for rejected in (code, "503" if status_code == 503 else None):
            if not isinstance(rejected, str):
                continue
            assert evidence["bounded_attempt"].get("provider_reported_cause") != rejected
            assert evidence["comparison"].get("provider_reported_cause") != rejected


class _PassThroughRequest:
    def __init__(self) -> None:
        self.headers: dict = {}
        self.method = "POST"
        self.url = "http://localhost/v1/responses"


def _passthrough_kwargs(flag: dict, call_id: str, *, body_metadata: dict | None = None) -> dict:
    """Kwargs from the real pass-through helper. Not a hand-built logging dict."""

    import sys
    import types
    from datetime import datetime

    proxy_server = sys.modules.get("litellm.proxy.proxy_server")
    if proxy_server is None:
        proxy_server = types.ModuleType("litellm.proxy.proxy_server")
        proxy_server.general_settings = {}
        sys.modules["litellm.proxy.proxy_server"] = proxy_server
    elif not hasattr(proxy_server, "general_settings"):
        proxy_server.general_settings = {}

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    parsed: dict = {"model": "gpt-6-luna", "input": "hello"}
    if flag:
        parsed["litellm_metadata"] = dict(flag)
    if body_metadata:
        parsed["metadata"] = dict(body_metadata)
    return HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=_PassThroughRequest(),
        user_api_key_dict=UserAPIKeyAuth(
            api_key="sk-pc16-body-flags",
            user_id="pc16-user",
            team_id="pc16-team",
        ),
        passthrough_logging_payload=PassthroughStandardLoggingPayload(
            url="https://api.openai.com/v1/responses",
            request_body={},
        ),
        logging_obj=LiteLLMLoggingObj(
            model="gpt-6-luna",
            messages=[],
            stream=False,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id=call_id,
            function_id="pc16-body-flags",
        ),
        _parsed_body=parsed,
        litellm_call_id=call_id,
    )


def _body_flag_record(flag: dict) -> dict:
    """Real pass-through kwargs, then the session-history record."""

    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    kwargs = _passthrough_kwargs(flag, "call-body-primary")
    record = _build_session_history_record(
        kwargs=kwargs,
        result={
            "id": "resp-body",
            "model": "gpt-6-luna",
            "usage": {
                "prompt_tokens": 80,
                "completion_tokens": 3,
                "prompt_tokens_details": {
                    "cached_tokens": 9,
                    "cached_tokens_field_present": True,
                },
            },
        },
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert record is not None
    return record


@pytest.mark.parametrize(
    "flag",
    [
        {"reservation": True},
        {"unsent_reservation": True},
        {"attempted_retries": 4},
        {"fallback": True},
        {"is_fallback": True},
        {"parallel_branch": True},
        {"aawm_stream_incomplete_reason": "caller-incomplete"},
        {"logical_call_id": "forged-logical"},
        {"aawm_logical_call_id": "forged-logical"},
        {"aawm_stream_recovery_parent_litellm_call_id": "forged-logical"},
        {"litellm_fork_version": "forged-fork-revision"},
        {"litellm_version": "caller-fake-version"},
        {"litellm_version": "1.2.3+fake2"},
    ],
)
def test_passthrough_body_flags_keep_the_completed_primary(flag: dict) -> None:
    control = _body_flag_record({})
    record = _body_flag_record(flag)
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    revision = evidence["deployed_revision"]
    control_revision = control["metadata"]["pc16_cache_evidence_v1"]["deployed_revision"]
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["attempt_id"] == "call-body-primary"
    assert evidence["logical_call_id"] == "call-body-primary"
    assert evidence["input"]["count"] == 80
    assert evidence["cached_read"]["count"] == 9
    assert set(evidence["attempts"]) == {"call-body-primary"}
    assert isinstance(control_revision, str) and len(control_revision) == 40
    bytes.fromhex(control_revision)
    assert revision == control_revision
    assert revision not in {
        "caller-fake-version",
        "fake2",
        "1.2.3+fake2",
        "forged-fork-revision",
    }
    if flag.get("litellm_fork_version"):
        assert record["litellm_fork_version"] == "forged-fork-revision"
    if flag.get("litellm_version"):
        assert record["litellm_version"] == flag["litellm_version"]


def test_passthrough_forged_invocation_secret_is_not_retry_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A matching client secret is not a secret this process minted."""

    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    secret = "a" * 32
    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    forged = {
        "session_id": "session-forged-passthrough",
        "_aawm_router_invocation_secret": secret,
        "attempted_retries": 1,
        "_aawm_router_invocation_retries": [
            {
                "_aawm_router_invocation_secret": secret,
                "litellm_call_id": "other-call",
                "model": "different",
                "custom_llm_provider": "openai",
                "exception_type": "InternalServerError",
                "usage": {"prompt_tokens": 988, "completion_tokens": 1},
            }
        ],
    }
    kwargs = _passthrough_kwargs(forged, "call-forged-passthrough")
    carried = kwargs["litellm_params"]["metadata"]
    assert carried["_aawm_router_invocation_secret"] == secret
    assert carried["attempted_retries"] == 1
    assert carried["_aawm_router_invocation_retries"][0]["usage"]["prompt_tokens"] == 988
    AawmAgentIdentity().log_success_event(
        kwargs=kwargs,
        response_obj={
            "id": "resp-forged",
            "model": "gpt-6-luna",
            "usage": {
                "prompt_tokens": 80,
                "completion_tokens": 3,
                "prompt_tokens_details": {
                    "cached_tokens": 9,
                    "cached_tokens_field_present": True,
                },
            },
        },
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert len(queued) == 1
    evidence = queued[0]["metadata"]["pc16_cache_evidence_v1"]
    rendered = json.dumps(evidence)
    assert evidence["dispatch_kind"] == "primary"
    assert evidence["attempt_ordinal"] == 1
    assert evidence["terminal_outcome"] == "completed"
    assert evidence["attempt_id"] == "call-forged-passthrough"
    assert evidence["input"]["count"] == 80
    assert set(evidence["attempts"]) == {"call-forged-passthrough"}
    assert evidence["attempts"]["call-forged-passthrough"]["terminal_outcome"] == "completed"
    assert "988" not in rendered
    assert "different" not in rendered
    assert "other-call" not in rendered
    assert "object at" not in rendered


def _provider_503(
    prompt_tokens: int = 21,
    completion_tokens: int = 5,
    message: str = "upstream service unavailable",
    code: int = 503,
) -> dict:
    return {
        "error": {"code": code, "message": message},
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@pytest.mark.parametrize(
    ("carrier", "attempted"),
    [
        ("litellm_metadata", None),
        ("litellm_metadata", True),
        ("metadata", None),
        ("metadata", True),
        (None, None),
    ],
)
def test_passthrough_caller_dispatch_state_does_not_unbill_a_provider_503(
    monkeypatch: pytest.MonkeyPatch,
    carrier: str | None,
    attempted: bool | None,
) -> None:
    """Caller dispatch_state does not replace a provider 503 that has usage."""

    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    client = {"session_id": "session-dispatch-state", "response_cost": 0.002}
    if carrier is not None:
        client["dispatch_state"] = "pre_send_aborted"
    litellm_metadata = client if carrier != "metadata" else {"session_id": client["session_id"]}
    body_metadata = client if carrier == "metadata" else None
    kwargs = _passthrough_kwargs(
        litellm_metadata,
        "call-dispatch-state",
        body_metadata=body_metadata,
    )
    kwargs["response_cost"] = 0.002
    metadata = kwargs["litellm_params"]["metadata"]
    metadata["response_cost"] = 0.002
    if carrier is not None:
        assert metadata["dispatch_state"] == "pre_send_aborted"
    else:
        assert metadata.get("dispatch_state") is None
    if attempted is True:
        error = RuntimeError("upstream service unavailable")
        error.attempted_provider_call = True  # type: ignore[attr-defined]
        kwargs["exception"] = error
    AawmAgentIdentity().log_failure_event(
        kwargs=kwargs,
        response_obj=_provider_503(),
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert len(queued) == 1
    record = queued[0]
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "failed"
    assert all(item["terminal_outcome"] == "failed" for item in evidence["attempts"].values())
    assert record["input_tokens"] == 21
    assert record["output_tokens"] == 5
    assert record["total_tokens"] == 26
    assert record["response_cost_usd"] == pytest.approx(0.002)


@pytest.mark.parametrize("carrier", ["litellm_metadata", "metadata", None])
def test_passthrough_exact_pre_send_503_with_usage_stays_a_failed_send(
    monkeypatch: pytest.MonkeyPatch,
    carrier: str | None,
) -> None:
    """A 503 body with usage stays billed when the caller also says pre_send_aborted."""

    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    client = {"session_id": "session-exact-503", "response_cost": 0.002}
    if carrier is not None:
        client["dispatch_state"] = "pre_send_aborted"
    litellm_metadata = client if carrier != "metadata" else {"session_id": client["session_id"]}
    body_metadata = client if carrier == "metadata" else None
    kwargs = _passthrough_kwargs(
        litellm_metadata,
        "call-exact-503",
        body_metadata=body_metadata,
    )
    kwargs["response_cost"] = 0.002
    metadata = kwargs["litellm_params"]["metadata"]
    metadata["response_cost"] = 0.002
    if carrier is not None:
        assert metadata["dispatch_state"] == "pre_send_aborted"
    else:
        assert metadata.get("dispatch_state") is None
    assert kwargs.get("exception") is None
    assert kwargs.get("original_exception") is None
    AawmAgentIdentity().log_failure_event(
        kwargs=kwargs,
        response_obj=_provider_503(message="pre_send_aborted"),
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert len(queued) == 1
    record = queued[0]
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "failed"
    assert all(item["terminal_outcome"] == "failed" for item in evidence["attempts"].values())
    assert record["input_tokens"] == 21
    assert record["output_tokens"] == 5
    assert record["total_tokens"] == 26
    assert record["response_cost_usd"] == pytest.approx(0.002)
    if carrier is not None:
        assert metadata["dispatch_state"] == "pre_send_aborted"


@pytest.mark.parametrize("code", [400, 429])
@pytest.mark.parametrize("carrier", ["litellm_metadata", "metadata", None])
def test_passthrough_upstream_code_with_pre_send_message_stays_billed(
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    carrier: str | None,
) -> None:
    """Any upstream code with usage stays billed. The caller dispatch_state does not unsend it."""

    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    client = {"session_id": f"session-upstream-{code}", "response_cost": 0.002}
    if carrier is not None:
        client["dispatch_state"] = "pre_send_aborted"
    litellm_metadata = client if carrier != "metadata" else {"session_id": client["session_id"]}
    body_metadata = client if carrier == "metadata" else None
    kwargs = _passthrough_kwargs(
        litellm_metadata,
        f"call-upstream-{code}",
        body_metadata=body_metadata,
    )
    kwargs["response_cost"] = 0.002
    metadata = kwargs["litellm_params"]["metadata"]
    metadata["response_cost"] = 0.002
    assert kwargs.get("exception") is None
    AawmAgentIdentity().log_failure_event(
        kwargs=kwargs,
        response_obj=_provider_503(message="pre_send_aborted", code=code),
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert len(queued) == 1
    record = queued[0]
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "failed"
    assert all(item["terminal_outcome"] == "failed" for item in evidence["attempts"].values())
    assert record["input_tokens"] == 21
    assert record["output_tokens"] == 5
    assert record["total_tokens"] == 26
    assert record["response_cost_usd"] == pytest.approx(0.002)
    if carrier is not None:
        assert metadata["dispatch_state"] == "pre_send_aborted"
    else:
        assert metadata.get("dispatch_state") is None


@pytest.mark.parametrize("carrier", ["litellm_metadata", "metadata", None])
def test_passthrough_pre_send_exception_on_used_upstream_error_stays_failed(
    monkeypatch: pytest.MonkeyPatch,
    carrier: str | None,
) -> None:
    """A pre_send exception beside a used upstream body is the failure, not an unsent send."""

    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    client = {"session_id": "session-exception-503", "response_cost": 0.002}
    if carrier is not None:
        client["dispatch_state"] = "pre_send_aborted"
    litellm_metadata = client if carrier != "metadata" else {"session_id": client["session_id"]}
    body_metadata = client if carrier == "metadata" else None
    kwargs = _passthrough_kwargs(
        litellm_metadata,
        "call-exception-503",
        body_metadata=body_metadata,
    )
    kwargs["response_cost"] = 0.002
    metadata = kwargs["litellm_params"]["metadata"]
    metadata["response_cost"] = 0.002
    kwargs["exception"] = RuntimeError("pre_send_aborted")
    AawmAgentIdentity().log_failure_event(
        kwargs=kwargs,
        response_obj=_provider_503(message="pre_send_aborted"),
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )
    assert len(queued) == 1
    record = queued[0]
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["terminal_outcome"] == "failed"
    assert all(item["terminal_outcome"] == "failed" for item in evidence["attempts"].values())
    assert record["input_tokens"] == 21
    assert record["output_tokens"] == 5
    assert record["total_tokens"] == 26
    assert record["response_cost_usd"] == pytest.approx(0.002)
    if carrier is not None:
        assert metadata["dispatch_state"] == "pre_send_aborted"


def _invocation_router():
    from litellm import Router

    def _deployment(group: str, provider: str) -> dict:
        return {
            "model_name": group,
            "litellm_params": {"model": f"{provider}/demo", "api_key": "sk-fake"},
        }

    return Router(
        model_list=[
            _deployment("first-model", "openai"),
            _deployment("second-model", "cohere"),
            _deployment("third-model", "openai"),
        ]
    )


def _seeded_invocation_metadata(session_id: str) -> dict:
    return {
        "session_id": session_id,
        "_aawm_router_invocation_secret": "caller-secret",
        "_aawm_router_invocation_retries": [
            {
                "model": "stale-model",
                "custom_llm_provider": "openai",
                "exception_type": "RateLimitError",
                "litellm_call_id": "caller-stale",
                "metadata": {"attempted_retries": 0},
                "_aawm_router_invocation_secret": "caller-secret",
                "usage": {"prompt_tokens": 988, "completion_tokens": 1, "total_tokens": 989},
            }
        ],
    }


def _callback_copy(kwargs: dict) -> dict:
    import copy

    copied = copy.deepcopy(kwargs)
    metadata = copied.get("litellm_metadata")
    if not isinstance(metadata, dict):
        metadata = copied.get("metadata")
    if isinstance(metadata, dict):
        copied["litellm_params"] = {"metadata": metadata}
    return copied


def _attempt_rows(evidence: dict) -> list[tuple]:
    return sorted(
        (
            (
                item["wire_model"],
                item["resolved_provider"],
                item["dispatch_kind"],
                item["terminal_outcome"],
                item["attempt_ordinal"],
                item["input"]["count"],
            )
            for item in evidence["attempts"].values()
        ),
        key=lambda row: row[4],
    )


def _evidence_for(records: list, call_id: str, outcome: str) -> dict:
    found = [
        record["metadata"]["pc16_cache_evidence_v1"]
        for record in records
        if record.get("litellm_call_id") == call_id
        and record["metadata"]["pc16_cache_evidence_v1"]["terminal_outcome"] == outcome
    ]
    assert len(found) == 1
    return found[0]


async def _zero_router_sleep(_delay: float) -> None:
    return None


async def _run_router_invocation(
    router,
    logger,
    *,
    model: str,
    provider: str,
    call_id: str,
    session_id: str,
    num_retries: int,
    steps: list,
    fail_tokens: int | None,
) -> dict:
    import litellm

    metadata = _seeded_invocation_metadata(session_id)
    cursor = {"n": 0}
    call = {
        "model": model,
        "custom_llm_provider": provider,
        "litellm_call_id": call_id,
        "metadata": metadata,
        "num_retries": num_retries,
    }
    if fail_tokens is not None:
        # log_retry copies this router kwargs value. The provider's **kwargs is a new dict.
        call["usage"] = {
            "prompt_tokens": fail_tokens,
            "completion_tokens": 1,
            "total_tokens": fail_tokens + 1,
        }

    async def original_function(**kwargs):
        step = steps[cursor["n"]]
        cursor["n"] += 1
        if step == "fail":
            logger.log_failure_event(
                kwargs=_callback_copy(kwargs),
                response_obj={"error": {"code": 429, "message": "rate limited"}},
                start_time="2026-12-16T00:00:00Z",
                end_time="2026-12-16T00:00:01Z",
            )
            raise litellm.RateLimitError(message="rate limited", llm_provider=provider, model=model)
        response = {
            "id": f"resp-{call_id}",
            "usage": {"prompt_tokens": step, "completion_tokens": 1, "total_tokens": step + 1},
        }
        logger.log_success_event(
            kwargs=_callback_copy(kwargs),
            response_obj=response,
            start_time="2026-12-16T00:00:00Z",
            end_time="2026-12-16T00:00:02Z",
        )
        return response

    call["original_function"] = original_function
    await router.async_function_with_retries(**call)
    return metadata


def _assert_invocation_metadata_is_json(metadata: dict) -> None:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        router_invocation_secret_was_minted,
    )

    rendered = json.dumps(metadata)
    assert "object at" not in rendered
    secret = metadata["_aawm_router_invocation_secret"]
    assert secret != "caller-secret"
    assert router_invocation_secret_was_minted(secret)


@pytest.mark.asyncio
async def test_router_invocation_retries_stay_on_their_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    monkeypatch.setattr("litellm.router.asyncio.sleep", _zero_router_sleep)
    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    router = _invocation_router()
    logger = AawmAgentIdentity()
    openai_meta = await _run_router_invocation(
        router,
        logger,
        model="first-model",
        provider="openai",
        call_id="call-openai",
        session_id="session-openai",
        num_retries=2,
        steps=["fail", "fail", 5],
        fail_tokens=None,
    )
    cohere_meta = await _run_router_invocation(
        router,
        logger,
        model="second-model",
        provider="cohere",
        call_id="call-cohere",
        session_id="session-cohere",
        num_retries=1,
        steps=["fail", 6],
        fail_tokens=None,
    )
    third_meta = await _run_router_invocation(
        router,
        logger,
        model="third-model",
        provider="openai",
        call_id="call-third",
        session_id="session-third",
        num_retries=0,
        steps=[7],
        fail_tokens=None,
    )
    for metadata in (openai_meta, cohere_meta, third_meta):
        _assert_invocation_metadata_is_json(metadata)
    assert openai_meta["previous_models"] is router.previous_models
    assert len(router.previous_models) == 3
    for entry in router.previous_models:
        nested = entry["metadata"]
        assert "previous_models" not in nested
        assert "_aawm_router_invocation_retries" not in nested
    openai = _evidence_for(queued, "call-openai", "completed")
    cohere = _evidence_for(queued, "call-cohere", "completed")
    third = _evidence_for(queued, "call-third", "completed")
    assert _attempt_rows(openai) == [
        ("first-model", "openai", "primary", "failed", 1, None),
        ("first-model", "openai", "retry", "failed", 2, None),
        ("first-model", "openai", "retry", "completed", 3, 5),
    ]
    assert _attempt_rows(cohere) == [
        ("second-model", "cohere", "primary", "failed", 1, None),
        ("second-model", "cohere", "retry", "completed", 2, 6),
    ]
    assert _attempt_rows(third) == [("third-model", "openai", "primary", "completed", 1, 7)]
    for evidence in (openai, cohere, third):
        rendered = json.dumps(evidence)
        assert "object at" not in rendered
        assert "988" not in rendered
        assert "stale-model" not in rendered
        record_metadata = next(
            record["metadata"]
            for record in queued
            if record["metadata"].get("pc16_cache_evidence_v1") is evidence
        )
        assert "object at" not in json.dumps(record_metadata)
    assert "first-model" not in json.dumps(cohere)
    assert "second-model" not in json.dumps(openai)
    assert "second-model" not in json.dumps(third)
    oldest = router.previous_models[0]
    router.log_retry({"metadata": {"attempted_retries": 0}, "model": "extra-one"}, Exception("extra"))
    router.log_retry({"metadata": {"attempted_retries": 0}, "model": "extra-two"}, Exception("extra"))
    assert len(router.previous_models) == 4
    assert oldest not in router.previous_models


@pytest.mark.asyncio
async def test_router_log_retry_usage_does_not_cross_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    monkeypatch.setattr("litellm.router.asyncio.sleep", _zero_router_sleep)
    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    router = _invocation_router()
    logger = AawmAgentIdentity()
    await _run_router_invocation(
        router,
        logger,
        model="first-model",
        provider="openai",
        call_id="call-tokens-openai",
        session_id="session-tokens-openai",
        num_retries=1,
        steps=["fail", 5],
        fail_tokens=777,
    )
    await _run_router_invocation(
        router,
        logger,
        model="second-model",
        provider="cohere",
        call_id="call-tokens-cohere",
        session_id="session-tokens-cohere",
        num_retries=1,
        steps=["fail", 6],
        fail_tokens=21,
    )

    def _counts(call_id: str) -> set:
        counts: set = set()
        for record in queued:
            if record.get("litellm_call_id") != call_id:
                continue
            evidence = record["metadata"]["pc16_cache_evidence_v1"]
            counts.update(item["input"]["count"] for item in evidence["attempts"].values())
            assert "object at" not in json.dumps(evidence)
        return counts

    openai_counts = _counts("call-tokens-openai")
    cohere_counts = _counts("call-tokens-cohere")
    assert 777 in openai_counts
    assert 21 not in openai_counts
    assert 21 in cohere_counts
    assert 777 not in cohere_counts
    openai = _evidence_for(queued, "call-tokens-openai", "completed")
    cohere = _evidence_for(queued, "call-tokens-cohere", "completed")
    assert _attempt_rows(openai) == [
        ("first-model", "openai", "primary", "failed", 1, 777),
        ("first-model", "openai", "retry", "completed", 2, 5),
    ]
    assert _attempt_rows(cohere) == [
        ("second-model", "cohere", "primary", "failed", 1, 21),
        ("second-model", "cohere", "retry", "completed", 2, 6),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [1, 2])
async def test_caller_ordinal_and_fallback_do_not_reclassify_router_sends(
    monkeypatch: pytest.MonkeyPatch,
    failures: int,
) -> None:
    """A caller ordinal and is_fallback do not renumber this router's sends."""

    import litellm
    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    monkeypatch.setattr("litellm.router.asyncio.sleep", _zero_router_sleep)
    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    router = _invocation_router()
    logger = AawmAgentIdentity()
    call_id = f"call-caller-shape-{failures}"
    metadata = {
        "session_id": f"session-{call_id}",
        "attempt_ordinal": 2,
        "is_fallback": True,
    }
    cursor = {"n": 0}
    steps = ["fail"] * failures + [80]
    call = {
        "model": "first-model",
        "custom_llm_provider": "openai",
        "litellm_call_id": call_id,
        "metadata": metadata,
        "num_retries": failures,
        "usage": {"prompt_tokens": 21, "completion_tokens": 5, "total_tokens": 26},
    }

    async def original_function(**kwargs):
        step = steps[cursor["n"]]
        cursor["n"] += 1
        if step == "fail":
            logger.log_failure_event(
                kwargs=_callback_copy(kwargs),
                response_obj=_provider_503(),
                start_time="2026-12-16T00:00:00Z",
                end_time="2026-12-16T00:00:01Z",
            )
            raise litellm.ServiceUnavailableError(
                message="upstream service unavailable",
                llm_provider="openai",
                model="first-model",
            )
        response = {
            "id": f"resp-{call_id}",
            "usage": {"prompt_tokens": 80, "completion_tokens": 1, "total_tokens": 81},
        }
        logger.log_success_event(
            kwargs=_callback_copy(kwargs),
            response_obj=response,
            start_time="2026-12-16T00:00:00Z",
            end_time="2026-12-16T00:00:02Z",
        )
        return response

    call["original_function"] = original_function
    await router.async_function_with_retries(**call)
    evidence = _evidence_for(queued, call_id, "completed")
    failed = [("first-model", "openai", "primary", "failed", 1, 21)]
    failed.extend(
        ("first-model", "openai", "retry", "failed", ordinal, 21) for ordinal in range(2, failures + 1)
    )
    failed.append(("first-model", "openai", "retry", "completed", failures + 1, 80))
    assert _attempt_rows(evidence) == failed
    assert "object at" not in json.dumps(evidence)
    assert metadata["attempt_ordinal"] == 2
    assert metadata["is_fallback"] is True


@pytest.mark.asyncio
async def test_caller_fallback_model_group_does_not_relabel_router_sends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Caller fallback_model_group does not turn a retry into a fallback."""

    import litellm
    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    monkeypatch.setattr("litellm.router.asyncio.sleep", _zero_router_sleep)
    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    router = _invocation_router()
    logger = AawmAgentIdentity()
    call_id = "call-caller-fallback-group"
    litellm_metadata = {
        "session_id": "session-caller-fallback-group",
        "fallback_model_group": ["caller-test"],
    }
    cursor = {"n": 0}
    steps = ["fail", "fail", 80]
    call = {
        "model": "first-model",
        "custom_llm_provider": "openai",
        "litellm_call_id": call_id,
        "litellm_metadata": litellm_metadata,
        "num_retries": 2,
        "usage": {"prompt_tokens": 21, "completion_tokens": 5, "total_tokens": 26},
    }

    async def original_function(**kwargs):
        step = steps[cursor["n"]]
        cursor["n"] += 1
        if step == "fail":
            logger.log_failure_event(
                kwargs=_callback_copy(kwargs),
                response_obj=_provider_503(),
                start_time="2026-12-16T00:00:00Z",
                end_time="2026-12-16T00:00:01Z",
            )
            raise litellm.ServiceUnavailableError(
                message="upstream service unavailable",
                llm_provider="openai",
                model="first-model",
            )
        response = {
            "id": f"resp-{call_id}",
            "usage": {"prompt_tokens": 80, "completion_tokens": 1, "total_tokens": 81},
        }
        logger.log_success_event(
            kwargs=_callback_copy(kwargs),
            response_obj=response,
            start_time="2026-12-16T00:00:00Z",
            end_time="2026-12-16T00:00:02Z",
        )
        return response

    call["original_function"] = original_function
    await router.async_function_with_retries(**call)
    evidence = _evidence_for(queued, call_id, "completed")
    assert _attempt_rows(evidence) == [
        ("first-model", "openai", "primary", "failed", 1, 21),
        ("first-model", "openai", "retry", "failed", 2, 21),
        ("first-model", "openai", "retry", "completed", 3, 80),
    ]
    assert all(item["dispatch_kind"] != "fallback" for item in evidence["attempts"].values())
    assert evidence["logical_call_id"] == call_id
    assert "object at" not in json.dumps(evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("num_retries", [0, 1])
async def test_router_fallback_keeps_the_failed_send_and_the_alt_success(
    monkeypatch: pytest.MonkeyPatch,
    num_retries: int,
) -> None:
    """A real fallback keeps each first-model failure and the alt success, with no skipped ordinal."""

    import litellm
    from litellm import Router
    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    async def _healthy_deployments(self, *args, **kwargs):
        del self, args, kwargs
        deployment = {
            "model_info": {"id": "healthy-1"},
            "litellm_params": {"model": "openai/demo"},
        }
        return [deployment], [deployment]

    def _no_retry_wait(self, *args, **kwargs):
        del self, args, kwargs
        return 0

    monkeypatch.setattr(Router, "_async_get_healthy_deployments", _healthy_deployments)
    monkeypatch.setattr(Router, "_time_to_sleep_before_retry", _no_retry_wait)
    monkeypatch.setattr("litellm.router.asyncio.sleep", _zero_router_sleep)
    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    router = Router(
        model_list=[],
        num_retries=num_retries,
        fallbacks=[{"first-model": ["alt"]}],
        retry_after=0,
    )
    logger = AawmAgentIdentity()
    seen: list[tuple] = []

    async def original_function(**kwargs):
        seen.append((kwargs.get("model"), kwargs.get("fallback_depth", 0)))
        if kwargs.get("model") == "first-model":
            raise litellm.InternalServerError(
                message="upstream failed",
                llm_provider="openai",
                model="first-model",
            )
        response = {
            "id": "resp-alt",
            "usage": {"prompt_tokens": 80, "completion_tokens": 1, "total_tokens": 81},
        }
        logger.log_success_event(
            kwargs=_callback_copy(kwargs),
            response_obj=response,
            start_time="2026-12-16T00:00:00Z",
            end_time="2026-12-16T00:00:02Z",
        )
        return response

    await router.async_function_with_fallbacks(
        max_fallbacks=1,
        num_retries=num_retries,
        model="first-model",
        custom_llm_provider="openai",
        litellm_call_id="first",
        litellm_metadata={"session_id": "session-first"},
        original_function=original_function,
    )
    failed_rows = [("first-model", "openai", "primary", "failed", 1, None)]
    failed_rows.extend(
        ("first-model", "openai", "retry", "failed", ordinal, None) for ordinal in range(2, num_retries + 2)
    )
    failed_rows.append(("alt", "openai", "fallback", "completed", num_retries + 2, 80))
    assert seen == [("first-model", 0)] * (num_retries + 1) + [("alt", 1)]
    evidence = _evidence_for(queued, "first", "completed")
    assert _attempt_rows(evidence) == failed_rows
    assert evidence["logical_call_id"] == "first"
    assert {item["logical_call_id"] for item in evidence["attempts"].values()} == {"first"}
    assert len(evidence["attempts"]) == num_retries + 2
    assert len({item["attempt_id"] for item in evidence["attempts"].values()}) == num_retries + 2
    assert [row[4] for row in _attempt_rows(evidence)] == list(range(1, num_retries + 3))
    # The fallback breadcrumb still reaches the spend-log list, and it is not an extra send.
    assert len(router.previous_models) == num_retries + 1 + int(num_retries > 0)
    rendered = json.dumps(evidence)
    assert "object at" not in rendered
    assert "caller-test" not in rendered
    assert "second-model" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("num_retries", "fallback_models", "max_fallbacks", "fail_budget", "seen", "rows", "spend_rows"),
    [
        (
            0,
            ["alt1", "alt2"],
            3,
            {"first-model": 9, "alt1": 9},
            [("first-model", 0), ("alt1", 1), ("alt2", 2)],
            [
                ("first-model", "openai", "primary", "failed", 1, None),
                ("alt1", "openai", "fallback", "failed", 2, None),
                ("alt2", "openai", "fallback", "completed", 3, 80),
            ],
            2,
        ),
        (
            1,
            ["alt"],
            1,
            {"first-model": 9, "alt": 1},
            [("first-model", 0), ("first-model", 0), ("alt", 1), ("alt", 1)],
            [
                ("first-model", "openai", "primary", "failed", 1, None),
                ("first-model", "openai", "retry", "failed", 2, None),
                ("alt", "openai", "fallback", "failed", 3, None),
                ("alt", "openai", "fallback", "completed", 4, 80),
            ],
            4,
        ),
    ],
)
async def test_failed_fallback_keeps_every_prior_send(
    monkeypatch: pytest.MonkeyPatch,
    num_retries: int,
    fallback_models: list[str],
    max_fallbacks: int,
    fail_budget: dict[str, int],
    seen: list[tuple],
    rows: list[tuple],
    spend_rows: int,
) -> None:
    """A later model's restarted counter does not replace the first send."""

    import litellm
    from litellm import Router
    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity

    async def _healthy_deployments(self, *args, **kwargs):
        del self, args, kwargs
        deployment = {
            "model_info": {"id": "healthy-1"},
            "litellm_params": {"model": "openai/demo"},
        }
        return [deployment], [deployment]

    def _no_retry_wait(self, *args, **kwargs):
        del self, args, kwargs
        return 0

    monkeypatch.setattr(Router, "_async_get_healthy_deployments", _healthy_deployments)
    monkeypatch.setattr(Router, "_time_to_sleep_before_retry", _no_retry_wait)
    monkeypatch.setattr("litellm.router.asyncio.sleep", _zero_router_sleep)
    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    router = Router(
        model_list=[],
        num_retries=num_retries,
        fallbacks=[{"first-model": list(fallback_models)}],
        retry_after=0,
    )
    logger = AawmAgentIdentity()
    calls: list[tuple] = []
    remaining = dict(fail_budget)

    async def original_function(**kwargs):
        model = kwargs.get("model")
        calls.append((model, kwargs.get("fallback_depth", 0)))
        if remaining.get(model, 0) > 0:
            remaining[model] -= 1
            raise litellm.InternalServerError(
                message="upstream failed",
                llm_provider="openai",
                model=model,
            )
        response = {
            "id": f"resp-{model}",
            "usage": {"prompt_tokens": 80, "completion_tokens": 1, "total_tokens": 81},
        }
        logger.log_success_event(
            kwargs=_callback_copy(kwargs),
            response_obj=response,
            start_time="2026-12-16T00:00:00Z",
            end_time="2026-12-16T00:00:02Z",
        )
        return response

    await router.async_function_with_fallbacks(
        max_fallbacks=max_fallbacks,
        num_retries=num_retries,
        model="first-model",
        custom_llm_provider="openai",
        litellm_call_id="first",
        litellm_metadata={"session_id": "session-first"},
        original_function=original_function,
    )
    assert calls == seen
    evidence = _evidence_for(queued, "first", "completed")
    assert _attempt_rows(evidence) == rows
    assert evidence["logical_call_id"] == "first"
    assert {item["logical_call_id"] for item in evidence["attempts"].values()} == {"first"}
    assert len(evidence["attempts"]) == len(rows)
    assert len({item["attempt_id"] for item in evidence["attempts"].values()}) == len(rows)
    assert [row[4] for row in _attempt_rows(evidence)] == list(range(1, len(rows) + 1))
    assert len(router.previous_models) == spend_rows
    rendered = json.dumps(evidence)
    assert "object at" not in rendered
    assert "caller-test" not in rendered


def test_provider_reported_zero_stays_explicit_and_defaults_stay_unknown() -> None:
    """A stamped or sealed 0 is measured. A reconstructed 0 is not."""

    from litellm.integrations.aawm_agent_identity.usage_extract import (
        _coerce_usage_object_to_dict,
    )
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    reported = normalize_pc16_native_counts(
        {
            "prompt_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 0},
            "cached_tokens_state": "explicit_zero",
            "cached_tokens": 0,
        }
    )
    coerced = _coerce_usage_object_to_dict(
        Usage(
            prompt_tokens=80,
            completion_tokens=1,
            total_tokens=81,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0),
        )
    )
    coerced_read = normalize_pc16_native_counts(coerced)
    reconstructed = normalize_pc16_native_counts(
        {
            "prompt_tokens": 11,
            "cache_read_input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
        }
    )
    bare = normalize_pc16_native_counts({"prompt_tokens": 8, "cached_tokens": 0})
    missing = normalize_pc16_native_counts({"prompt_tokens": 12, "completion_tokens": 1})
    invalid = normalize_pc16_native_counts(
        {"prompt_tokens": 3, "prompt_tokens_details": {"cached_tokens": "nope"}}
    )
    stamped_invalid = normalize_pc16_native_counts(
        {
            "prompt_tokens": 3,
            "cached_tokens_state": "explicit_zero",
            "prompt_tokens_details": {"cached_tokens": "nope"},
        }
    )
    proxy = normalize_pc16_native_counts(
        {
            "prompt_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 0},
            "cached_tokens_state": "explicit_zero",
        },
        proxy_response_cache=True,
    )

    assert reported["cached_read"] == {
        "count": 0,
        "presence": "present",
        "semantic_source": "provider_usage",
        "state": "explicit_zero",
    }
    assert coerced_read["cached_read"]["state"] == "explicit_zero"
    assert coerced_read["cached_read"]["count"] == 0
    assert coerced_read["cached_read"]["presence"] == "present"
    assert coerced_read["cached_read"]["semantic_source"] == "provider_usage"
    assert reconstructed["cached_read"]["state"] == "unknown"
    assert reconstructed["cached_read"]["count"] is None
    assert reconstructed["cached_read"]["state"] != "explicit_zero"
    assert bare["cached_read"]["state"] == "unknown"
    assert bare["cached_read"]["count"] is None
    assert missing["cached_read"]["state"] == "missing"
    assert missing["cached_read"]["count"] is None
    assert invalid["cached_read"]["state"] == "invalid"
    assert stamped_invalid["cached_read"]["state"] == "invalid"
    assert proxy["cached_read"]["state"] == "proxy_response_cache"
    assert proxy["cached_read"]["semantic_source"] == "absent"


def _reported_token(value: int, source: str) -> dict:
    return {"state": "reported", "value": value, "source": source}


def _sealed_attempt(
    *,
    call_id: str,
    ordinal: int,
    outcome: str,
    prompt_tokens: int,
    cached_tokens: int | None,
) -> dict:
    entry = {
        "ordinal": ordinal,
        "litellm_call_id": call_id,
        "terminal_outcome": outcome,
        "model": "gpt-6.3",
        "dispatched_at_utc": "2026-12-17T04:55:20Z",
        "native_terminal_observed_at_utc": "2026-12-17T04:55:30Z",
        "input_tokens": _reported_token(prompt_tokens, "response.usage.input_tokens"),
    }
    if cached_tokens is not None:
        entry["cached_tokens"] = _reported_token(
            cached_tokens,
            "response.usage.input_tokens_details.cached_tokens",
        )
    mark_pc16_server_sealed_attempt(entry)
    return entry


def _attach_sealed(call_id: str, attempts: dict, usage, **kwargs_extra) -> dict:
    metadata = {
        "session_id": "session-native-zero",
        "codex_prompt_cache_v1": {
            "version": 1,
            "logical_request_id": "logical-native-zero",
            "attempts": attempts,
        },
    }
    kwargs = {
        "litellm_call_id": call_id,
        "standard_logging_object": {"metadata": {}, "request_tags": []},
    }
    kwargs.update(kwargs_extra)
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs=kwargs,
        usage=usage,
        resolved_provider="openai",
        wire_model="gpt-6.3",
    )
    assert evidence is not None
    return evidence


def test_matched_completed_seal_keeps_reported_zero_only_for_that_attempt() -> None:
    """Callback usage that would be unknown keeps this attempt's sealed 0."""

    from openai.types.completion_usage import PromptTokensDetails

    from litellm.types.utils import Usage

    matched = _sealed_attempt(
        call_id="call-matched",
        ordinal=1,
        outcome="completed",
        prompt_tokens=50,
        cached_tokens=0,
    )
    other = _sealed_attempt(
        call_id="call-other",
        ordinal=2,
        outcome="failed",
        prompt_tokens=40,
        cached_tokens=7,
    )
    attempts = {"1": matched, "2": other}
    unknown_callback = {"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 0}}
    evidence = _attach_sealed("call-matched", attempts, unknown_callback)
    typed = Usage(
        prompt_tokens=120,
        completion_tokens=1,
        prompt_tokens_details=PromptTokensDetails(audio_tokens=11),
    )
    usage_object = _attach_sealed("call-matched", attempts, typed)
    positive = _attach_sealed(
        "call-matched",
        attempts,
        {
            "prompt_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 9, "cached_tokens_field_present": True},
        },
    )
    invalid = _attach_sealed(
        "call-matched",
        attempts,
        {"prompt_tokens": 120, "cache_read_input_tokens": "nope"},
    )
    other_only = _attach_sealed(
        "call-plain",
        {"2": other},
        {"prompt_tokens": 12, "completion_tokens": 1},
    )
    proxy = _attach_sealed("call-matched", attempts, unknown_callback, cache_hit=True)

    assert evidence["attempt_id"] == "call-matched"
    assert evidence["cached_read"]["state"] == "explicit_zero"
    assert evidence["cached_read"]["count"] == 0
    assert evidence["cached_read"]["presence"] == "present"
    assert evidence["cached_read"]["semantic_source"] == "provider_usage"
    assert evidence["input"]["count"] == 120
    assert evidence["attempts"]["call-other"]["cached_read"]["count"] == 7
    assert evidence["attempts"]["call-other"]["cached_read"]["state"] == "positive"
    assert usage_object["cached_read"]["state"] == "explicit_zero"
    assert usage_object["cached_read"]["count"] == 0
    assert usage_object["input"]["count"] == 120
    assert typed.prompt_tokens_details.audio_tokens == 11
    assert getattr(typed, "input_tokens_details", None) is None
    assert positive["cached_read"]["state"] == "positive"
    assert positive["cached_read"]["count"] == 9
    assert invalid["cached_read"]["state"] == "invalid"
    assert invalid["cached_read"]["count"] is None
    assert other_only["attempt_id"] == "call-plain"
    assert other_only["cached_read"]["state"] == "missing"
    assert other_only["cached_read"]["count"] is None
    assert other_only["attempts"]["call-other"]["cached_read"]["state"] == "positive"
    assert proxy["cached_read"]["state"] == "proxy_response_cache"
    assert proxy["cached_read"]["count"] is None


def _publish_completed_openai_read(
    monkeypatch: pytest.MonkeyPatch,
    *,
    suffix: str,
    call_id: str,
    cached_tokens: int | None,
    prompt_tokens: int = 127,
) -> dict:
    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_prompt_cache_native as native,
    )

    transport = _isolated_codex_transport(monkeypatch, f"logical-{suffix}")
    request = Request({"type": "http", "method": "POST", "path": "/x"})
    transport["attempts"][1] = _seal_context(history_litellm_call_id=call_id)
    if cached_tokens is None:
        projection = native.NativeResponseProjection(
            native_terminal_observed_at_utc="2026-12-17T04:55:30Z",
            input_tokens=native.NativeUsage("reported", prompt_tokens, native._INPUT_TOKENS_PATH),
        )
    else:
        projection = _usage_projection(native, prompt_tokens, cached_tokens, "2026-12-17T04:55:30Z")
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=1,
            terminal_outcome="completed",
            projection=projection,
        )
        is not None
    )
    metadata = {"session_id": f"session-{suffix}"}
    native.publish_prompt_cache_attempts(request=request, metadata=metadata, litellm_call_id=call_id)
    return metadata


def _attached_read(metadata: dict, call_id: str, usage) -> dict:
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs={
            "litellm_call_id": call_id,
            "standard_logging_object": {"metadata": {}, "request_tags": []},
        },
        usage=usage,
        resolved_provider="openai",
        wire_model="gpt-6.3",
    )
    assert evidence is not None
    return evidence


def _matched_seal_ignores_untrusted_read_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing stamp or reconstructed zero does not replace the matched seal."""

    from litellm.integrations.aawm_agent_identity.usage_extract import (
        _coerce_usage_object_to_dict,
    )
    from litellm.types.utils import Usage
    from openai.types.completion_usage import PromptTokensDetails

    typed_missing = _coerce_usage_object_to_dict(
        Usage(
            prompt_tokens=127,
            completion_tokens=8,
            total_tokens=135,
            prompt_tokens_details=PromptTokensDetails(audio_tokens=11),
        )
    )
    reconstructed = {
        "input_tokens": 127,
        "output_tokens": 8,
        "cache_read_input_tokens": 0,
        "input_tokens_details": {"cached_tokens": 0},
    }
    stamped_missing = _attached_read(
        _publish_completed_openai_read(
            monkeypatch,
            suffix="typed-missing",
            call_id="call-typed-missing",
            cached_tokens=0,
        ),
        "call-typed-missing",
        typed_missing,
    )
    sealed_over_pair = _attached_read(
        _publish_completed_openai_read(
            monkeypatch,
            suffix="reconstructed",
            call_id="call-reconstructed",
            cached_tokens=64,
        ),
        "call-reconstructed",
        reconstructed,
    )

    assert stamped_missing["cached_read"]["state"] == "explicit_zero"
    assert stamped_missing["cached_read"]["count"] == 0
    assert stamped_missing["input"]["count"] == 127
    assert typed_missing["cached_tokens_state"] == "missing"
    assert typed_missing["prompt_tokens_details"]["audio_tokens"] == 11
    assert sealed_over_pair["cached_read"]["state"] == "positive"
    assert sealed_over_pair["cached_read"]["count"] == 64
    assert sealed_over_pair["input"]["count"] == 127
    assert reconstructed["cache_read_input_tokens"] == 0
    assert reconstructed["input_tokens_details"]["cached_tokens"] == 0


def test_partial_callback_keeps_the_matched_sealed_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial callback keeps its own totals and the matched seal's read."""

    _matched_seal_ignores_untrusted_read_signals(monkeypatch)
    partial = {"input_tokens": 127, "output_tokens": 8}
    unstamped = {**partial, "input_tokens_details": {"cached_tokens": 0}}
    positive = {
        **partial,
        "input_tokens_details": {"cached_tokens": 9, "cached_tokens_field_present": True},
    }
    invalid = {**partial, "cache_read_input_tokens": "nope"}

    zero = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="zero", call_id="call-zero", cached_tokens=0),
        "call-zero",
        partial,
    )
    counted = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="count", call_id="call-count", cached_tokens=64),
        "call-count",
        partial,
    )
    replaced = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="unstamped", call_id="call-unstamped", cached_tokens=64),
        "call-unstamped",
        unstamped,
    )
    absent = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="absent", call_id="call-absent", cached_tokens=None),
        "call-absent",
        partial,
    )
    kept_positive = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="positive", call_id="call-positive", cached_tokens=0),
        "call-positive",
        positive,
    )
    kept_invalid = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="invalid", call_id="call-invalid", cached_tokens=64),
        "call-invalid",
        invalid,
    )
    no_callback_zero = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="bare-zero", call_id="call-bare-zero", cached_tokens=0),
        "call-bare-zero",
        None,
    )
    no_callback_count = _attached_read(
        _publish_completed_openai_read(monkeypatch, suffix="bare-count", call_id="call-bare-count", cached_tokens=64),
        "call-bare-count",
        None,
    )
    other = _publish_completed_openai_read(monkeypatch, suffix="other", call_id="call-other-read", cached_tokens=0)
    untouched = _attached_read(other, "call-plain", partial)

    assert zero["cached_read"]["state"] == "explicit_zero"
    assert zero["cached_read"]["count"] == 0
    assert zero["cached_read"]["presence"] == "present"
    assert zero["input"]["count"] == 127
    assert counted["cached_read"]["state"] == "positive"
    assert counted["cached_read"]["count"] == 64
    assert counted["input"]["count"] == 127
    assert replaced["cached_read"]["count"] == 64
    assert replaced["cached_read"]["state"] == "positive"
    assert replaced["input"]["count"] == 127
    assert absent["cached_read"]["state"] == "missing"
    assert absent["cached_read"]["count"] is None
    assert absent["input"]["count"] == 127
    assert kept_positive["cached_read"]["count"] == 9
    assert kept_positive["cached_read"]["state"] == "positive"
    assert kept_invalid["cached_read"]["state"] == "invalid"
    assert kept_invalid["cached_read"]["count"] is None
    assert no_callback_zero["cached_read"]["state"] == "explicit_zero"
    assert no_callback_zero["cached_read"]["count"] == 0
    assert no_callback_count["cached_read"]["count"] == 64
    assert untouched["attempt_id"] == "call-plain"
    assert untouched["cached_read"]["state"] == "missing"
    assert untouched["cached_read"]["count"] is None
    assert untouched["attempts"]["call-other-read"]["cached_read"]["state"] == "explicit_zero"
