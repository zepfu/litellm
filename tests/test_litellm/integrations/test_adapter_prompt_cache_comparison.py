"""Consecutive-request cache diagnosis for Kimi and Z.AI adapters."""

from __future__ import annotations

import base64

import pytest

from litellm.integrations.aawm_session_history.adapter_prompt_cache import (
    compare_adapter_prompt_cache,
)
from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
    _mapping,
    attach_adapter_cache_comparison,
    comparison_from_session_rows,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    PromptCacheKeyConfig,
    SessionScope,
)

_SECRET_MARKERS = (
    "do not persist this prompt",
    "tool result secret",
    "cache-key-secret",
    "session-header-secret",
)


def _usage(cached: int | None, input_tokens: int, *, state: str | None = None) -> dict:
    if state is None:
        if cached is None:
            state = "missing"
        elif cached == 0:
            state = "explicit_zero"
        else:
            state = "positive"
    return {
        "cached_tokens": cached,
        "cached_tokens_state": state,
        "input_tokens": input_tokens,
    }


def _pair(**current_overrides) -> dict:
    prior = {
        "usage": _usage(80_000, 90_000),
        "request_order": 1,
        "request_id": "req-prior",
        "route": "codex_kimi_chat_completions_adapter",
        "lane": "kimi",
        "account_identity": "account-opaque",
    }
    current = {
        "usage": _usage(80_000, 90_000),
        "request_order": 2,
        "request_id": "req-current",
        "route": "codex_kimi_chat_completions_adapter",
        "lane": "kimi",
        "account_identity": "account-opaque",
        "idle_gap_seconds": 1.0,
        "compaction": False,
        "immediate_resume": False,
        "retry": False,
        "failover": False,
    }
    current.update(current_overrides)
    return compare_adapter_prompt_cache(prior, current)


def test_compaction_and_immediate_resume_keep_token_costs_visible() -> None:
    diagnosis = _pair(
        compaction=True,
        immediate_resume=True,
        usage=_usage(0, 12_000, state="explicit_zero"),
        request_order=3,
    )
    assert diagnosis["compaction"] is True
    assert diagnosis["immediate_resume"] is True
    assert diagnosis["request_order"] == 3
    assert diagnosis["prior_request_order"] == 1
    assert diagnosis["compaction_tokens_visible"] is True
    assert diagnosis["uncached_compaction_tokens_hidden"] is False
    assert diagnosis["token_change"]["current_cached_tokens"] == 0
    assert diagnosis["token_change"]["current_input_tokens"] == 12_000


def test_prompt_growth_is_not_lost_reuse() -> None:
    diagnosis = compare_adapter_prompt_cache(
        {"usage": _usage(54_400, 60_000), "request_order": 4},
        {
            "usage": _usage(55_296, 82_767),
            "request_order": 5,
            "idle_gap_seconds": 2.0,
        },
    )
    change = diagnosis["token_change"]
    assert diagnosis["classification"] == "prompt_growth"
    assert change["cached_tokens_fell"] is False
    assert change["input_grew"] is True
    assert change["prior_cached_tokens"] == 54_400
    assert change["current_cached_tokens"] == 55_296
    assert change["current_input_tokens"] - change["prior_input_tokens"] == 22_767
    assert diagnosis["rapid_cached_token_loss"] is False


def test_idle_cached_token_loss_is_lost_reuse() -> None:
    diagnosis = _pair(
        usage=_usage(20_000, 90_000),
        idle_gap_seconds=30.0,
    )
    assert diagnosis["classification"] == "lost_reuse"
    assert diagnosis["idle_gap_seconds"] == 30.0
    assert diagnosis["token_change"]["cached_tokens_fell"] is True
    assert diagnosis["rapid_cached_token_loss"] is False


@pytest.mark.parametrize(
    ("prior_cached", "current_input"),
    (
        (96_448, 96_448),
        (88_256, 88_256),
    ),
)
def test_zai_sub_second_drop_below_100k_input_is_rapid_loss(
    prior_cached, current_input
) -> None:
    diagnosis = compare_adapter_prompt_cache(
        {
            "usage": _usage(prior_cached, current_input),
            "request_order": 8,
            "route": "codex_zai_coding_plan_chat_completions_adapter",
            "lane": "zai",
            "zcode_session_header_present": True,
        },
        {
            "usage": _usage(0, current_input, state="explicit_zero"),
            "request_order": 9,
            "idle_gap_seconds": 0.4,
            "route": "codex_zai_coding_plan_chat_completions_adapter",
            "lane": "zai",
            "zcode_session_header_present": True,
            "zcode_session_header_stable": True,
        },
    )
    assert diagnosis["classification"] == "lost_reuse"
    assert diagnosis["rapid_cached_token_loss"] is True
    assert current_input < 100_000
    assert diagnosis["zcode_session_header_present"] is True
    assert diagnosis["zcode_session_header_stable"] is True


def test_missing_usage_is_unavailable_not_reported_zero() -> None:
    diagnosis = compare_adapter_prompt_cache(
        {"usage": _usage(None, 90_000), "request_order": 1},
        {"usage": _usage(0, 90_000, state="explicit_zero"), "request_order": 2},
    )
    assert diagnosis["availability"] == "unavailable"
    assert diagnosis["unavailable_reason"] == "cached_token_usage_missing"
    assert diagnosis["classification"] == "unavailable"
    assert diagnosis["rapid_cached_token_loss"] is False


def test_unavailable_prefix_comparison_returns_explicit_marker() -> None:
    diagnosis = compare_adapter_prompt_cache(
        {
            "usage": _usage(10_000, 12_000),
            "prepared_body": {"input": "not-a-list"},
            "fingerprint_key_config": PromptCacheKeyConfig(
                key=b"k" * 32,
                key_id="key-1",
                environment="dev",
                namespace="ns",
            ),
            "fingerprint_scope": SessionScope(
                environment="dev",
                tenant="tenant",
                principal="principal",
                session_id="session",
            ),
        },
        {
            "usage": _usage(10_000, 12_000),
            "prepared_body": {"input": [{"type": "message", "role": "user"}]},
        },
    )
    assert diagnosis["prefix_comparison"]["availability"] == "unavailable"
    assert (
        diagnosis["prefix_comparison"]["unavailable_reason"]
        == "snapshot_unbuildable"
    )


def test_prefix_comparison_reuses_keyed_fingerprint_without_raw_content() -> None:
    key = PromptCacheKeyConfig(
        key=base64.b64decode("AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8="),
        key_id="epoch-1",
        environment="dev",
        namespace="adapter-cache",
    )
    scope = SessionScope(
        environment="dev",
        tenant="tenant",
        principal="principal",
        session_id="session-1",
    )
    prior_body = {
        "model": "kimi-k2",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": "do not persist this prompt",
            }
        ],
        "tools": [{"type": "function", "name": "bash", "result": "tool result secret"}],
        "prompt_cache_key": "cache-key-secret",
    }
    current_body = {
        **prior_body,
        "input": [
            *prior_body["input"],
            {"type": "message", "role": "user", "content": "next"},
        ],
    }
    diagnosis = compare_adapter_prompt_cache(
        {
            "usage": _usage(54_400, 60_000),
            "prepared_body": prior_body,
            "fingerprint_key_config": key,
            "fingerprint_scope": scope,
            "captured_at_epoch": 1,
            "zcode_session_header_present": True,
        },
        {
            "usage": _usage(55_296, 82_767),
            "prepared_body": current_body,
            "captured_at_epoch": 2,
            "zcode_session_header_present": True,
            "zcode_session_header_stable": True,
            "request_id": "req-2",
        },
    )
    assert diagnosis["prefix_comparison"]["availability"] == "available"
    assert diagnosis["prefix_comparison"]["relation"] == "appended"
    rendered = str(diagnosis)
    for marker in _SECRET_MARKERS:
        assert marker not in rendered
    assert "session-header-secret" not in rendered


def test_session_rows_mark_compaction_then_immediate_resume() -> None:
    compaction = {
        "input_tokens": 12_000,
        "cache_read_input_tokens": 0,
        "is_compact_summary": True,
        "compact_summary_role": "event",
        "start_time": 10.0,
        "end_time": 11.0,
        "provider": "kimi_code",
        "provider_response_id": "resp-compact",
        "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
    }
    resume = {
        "input_tokens": 12_400,
        "cache_read_input_tokens": 12_000,
        "is_compact_summary": False,
        "compact_summary_role": None,
        "start_time": 11.2,
        "end_time": 12.0,
        "provider": "kimi_code",
        "provider_response_id": "resp-resume",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 12_000},
    }
    prior = {
        "input_tokens": 90_000,
        "cache_read_input_tokens": 80_000,
        "is_compact_summary": False,
        "compact_summary_role": None,
        "start_time": 8.0,
        "end_time": 9.0,
        "provider": "kimi_code",
        "provider_response_id": "resp-prior",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 80_000},
    }
    event = comparison_from_session_rows(prior, compaction)
    follow = comparison_from_session_rows(compaction, resume)
    assert event["compaction"] is True
    assert event["immediate_resume"] is False
    assert event["token_change"]["prior_cached_tokens"] == 80_000
    assert event["token_change"]["current_cached_tokens"] == 0
    assert event["token_change"]["current_input_tokens"] == 12_000
    assert follow["immediate_resume"] is True
    assert follow["compaction"] is False
    assert follow["token_change"]["classification"] == "retained"
    assert follow["token_change"]["prior_cached_tokens"] == 0
    assert follow["token_change"]["current_cached_tokens"] == 12_000
    assert follow["token_change"]["prior_input_tokens"] == 12_000
    assert follow["token_change"]["current_input_tokens"] == 12_400

    later = {
        **resume,
        "compact_summary_role": "resume_context",
        "provider_response_id": "resp-later",
        "start_time": 13.0,
        "end_time": 14.0,
    }
    carried = comparison_from_session_rows(resume, later)
    assert carried["immediate_resume"] is False
    assert carried["compaction"] is False


def test_zai_session_rows_report_rapid_loss_without_the_header_value() -> None:
    digest = "a" * 64
    header_value = "session-header-secret"
    diagnosis = comparison_from_session_rows(
        {
            "input_tokens": 96_448,
            "cache_read_input_tokens": 96_448,
            "is_compact_summary": False,
            "start_time": 1.0,
            "end_time": 2.0,
            "provider": "zai_coding_plan",
            "provider_response_id": "resp-prior",
            "metadata": {
                "cached_tokens_state": "positive",
                "cached_tokens": 96_448,
                "zcode_session_header_present": True,
                "zcode_session_header_digest": digest,
                "x-session-id": header_value,
            },
        },
        {
            "input_tokens": 90_000,
            "cache_read_input_tokens": 0,
            "is_compact_summary": False,
            "start_time": 2.5,
            "end_time": 3.0,
            "provider": "zai_coding_plan",
            "provider_response_id": "resp-current",
            "metadata": {
                "cached_tokens_state": "explicit_zero",
                "cached_tokens": 0,
                "zcode_session_header_present": True,
                "zcode_session_header_digest": digest,
                "x-session-id": header_value,
            },
        },
    )
    assert diagnosis["rapid_cached_token_loss"] is True
    assert diagnosis["zcode_session_header_stable"] is True
    rendered = str(diagnosis)
    assert header_value not in rendered
    assert "x-session-id" not in rendered


class _Record:
    """Mapping-like row that is not a dict. ``dict(record)`` is not used."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def keys(self):
        return self._payload.keys()

    def __getitem__(self, key: str):
        return self._payload[key]

    def items(self):
        return self._payload.items()


def test_record_like_rows_produce_one_pair_diagnosis() -> None:
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        _pair_diagnoses,
    )

    prior = _Record(
        {
            "session_id": "session-record",
            "input_tokens": 90_000,
            "cache_read_input_tokens": 80_000,
            "is_compact_summary": False,
            "start_time": 1.0,
            "end_time": 2.0,
            "provider": "zai_coding_plan",
            "litellm_call_id": "call-prior",
            "provider_response_id": "resp-prior",
            "metadata": {"cached_tokens_state": "positive", "cached_tokens": 80_000},
        }
    )
    current = _Record(
        {
            "session_id": "session-record",
            "input_tokens": 90_000,
            "cache_read_input_tokens": 80_000,
            "is_compact_summary": False,
            "start_time": 3.0,
            "end_time": 4.0,
            "provider": "zai_coding_plan",
            "litellm_call_id": "call-current",
            "provider_response_id": "resp-current",
            "metadata": {"cached_tokens_state": "positive", "cached_tokens": 80_000},
        }
    )
    diagnoses = _pair_diagnoses([_mapping(prior), _mapping(current)])
    assert len(diagnoses) == 1
    assert diagnoses[0]["classification"] == "retained"


def test_unfinished_zero_row_does_not_take_the_pair_slot() -> None:
    """An open 0/0 row is not a completed call, even with a missing stamp."""
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        ADAPTER_PROMPT_CACHE_RECENT_PAIRS_SQL,
        _pair_diagnoses,
        _row_is_finished_pair_candidate,
    )

    sql = ADAPTER_PROMPT_CACHE_RECENT_PAIRS_SQL
    ranged_sql = sql.split("adapter_sessions AS", 1)[0]
    assert "sh.end_time IS NOT NULL" in sql
    assert "sh.input_tokens > 0" in sql
    assert "PARTITION BY ranged.session_id\n" in sql
    assert "PARTITION BY ranged.session_id, ranged.provider" not in sql
    assert "sh.input_tokens IS NOT NULL" not in sql
    assert "kimi_code" not in ranged_sql
    assert "openai/deployments/[^/]+/embeddings" in ranged_sql
    assert "threads/[^/]+/runs" in ranged_sql
    assert "!~*" not in ranged_sql
    assert "grok_prompt_cache_v1" in ranged_sql
    assert "side_channel" in ranged_sql
    warm = {
        "session_id": "session-drop",
        "provider": "zai_coding_plan",
        "input_tokens": 90_000,
        "cache_read_input_tokens": 88_000,
        "start_time": 1.0,
        "end_time": 2.0,
        "litellm_call_id": "warm",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 88_000},
    }
    explicit = {
        "session_id": "session-drop",
        "provider": "zai_coding_plan",
        "input_tokens": 91_000,
        "cache_read_input_tokens": 0,
        "start_time": 3.0,
        "end_time": 4.0,
        "litellm_call_id": "drop",
        "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
    }
    unfinished = {
        "session_id": "session-drop",
        "provider": "zai_coding_plan",
        "input_tokens": 0,
        "cache_read_input_tokens": 0,
        "start_time": 5.0,
        "end_time": None,
        "litellm_call_id": "unfinished",
        "metadata": {"cached_tokens_state": "missing"},
    }
    completed_missing = {
        "session_id": "session-missing",
        "provider": "zai_coding_plan",
        "input_tokens": 12_000,
        "cache_read_input_tokens": 0,
        "start_time": 6.0,
        "end_time": 7.0,
        "litellm_call_id": "completed-missing",
        "metadata": {"cached_tokens_state": "missing"},
    }
    eligible = [
        row
        for row in (warm, unfinished, explicit, completed_missing)
        if _row_is_finished_pair_candidate(row)
    ]
    assert [row["litellm_call_id"] for row in eligible] == [
        "warm",
        "drop",
        "completed-missing",
    ]
    diagnosis = _pair_diagnoses([warm, unfinished, explicit])[0]
    assert diagnosis["classification"] == "lost_reuse"
    assert diagnosis["rapid_cached_token_loss"] is True
    assert diagnosis["token_change"]["prior_cached_tokens"] == 88_000
    assert diagnosis["token_change"]["current_cached_tokens"] == 0
    assert _row_is_finished_pair_candidate(unfinished) is False
    assert _row_is_finished_pair_candidate(completed_missing) is True


def test_cross_provider_pair_is_not_a_reuse_loss() -> None:
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        _pair_diagnoses,
    )

    kimi = {
        "session_id": "shared-session",
        "provider": "kimi_code",
        "input_tokens": 90_000,
        "cache_read_input_tokens": 88_000,
        "start_time": 1.0,
        "end_time": 2.0,
        "litellm_call_id": "kimi",
        "provider_response_id": "resp-kimi",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 88_000},
    }
    zai = {
        "session_id": "shared-session",
        "provider": "zai_coding_plan",
        "input_tokens": 91_000,
        "cache_read_input_tokens": 0,
        "start_time": 3.0,
        "end_time": 4.0,
        "litellm_call_id": "zai",
        "provider_response_id": "resp-zai",
        "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
    }
    diagnoses = _pair_diagnoses([kimi, zai])
    assert len(diagnoses) == 1
    public = diagnoses[0]
    assert public["classification"] == "unavailable"
    assert public["unavailable_reason"] == "provider_scope_mismatch"
    assert public["rapid_cached_token_loss"] is False
    assert public["immediate_resume"] is False
    assert public["request_id"] == "resp-zai"
    assert public["prior_request_id"] == "resp-kimi"
    assert public["provider"] == "zai_coding_plan"
    assert public["prior_provider"] == "kimi_code"
    assert public["token_change"]["prior_cached_tokens"] == 88_000
    assert public["token_change"]["current_cached_tokens"] == 0
    mixed = comparison_from_session_rows(kimi, zai)
    assert mixed["classification"] == "unavailable"
    assert mixed["unavailable_reason"] == "provider_scope_mismatch"
    assert mixed["rapid_cached_token_loss"] is False
    assert mixed["request_id"] == "resp-zai"
    assert mixed["prior_request_id"] == "resp-kimi"


def test_intervening_provider_is_not_an_immediate_resume() -> None:
    """Session order, not same-provider order, decides the next request."""
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        _pair_diagnoses,
    )

    compaction = {
        "session_id": "resume-session",
        "provider": "kimi_code",
        "input_tokens": 12_000,
        "cache_read_input_tokens": 0,
        "is_compact_summary": True,
        "compact_summary_role": "event",
        "start_time": 1.0,
        "end_time": 2.0,
        "litellm_call_id": "compact",
        "provider_response_id": "resp-compact",
        "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
    }
    zai = {
        "session_id": "resume-session",
        "provider": "zai_coding_plan",
        "input_tokens": 12_200,
        "cache_read_input_tokens": 0,
        "is_compact_summary": False,
        "start_time": 3.0,
        "end_time": 4.0,
        "litellm_call_id": "zai",
        "provider_response_id": "resp-zai",
        "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
    }
    kimi = {
        "session_id": "resume-session",
        "provider": "kimi_code",
        "input_tokens": 12_400,
        "cache_read_input_tokens": 12_000,
        "is_compact_summary": False,
        "start_time": 5.0,
        "end_time": 6.0,
        "litellm_call_id": "kimi",
        "provider_response_id": "resp-kimi",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 12_000},
    }
    diagnoses = _pair_diagnoses([compaction, zai, kimi])
    assert len(diagnoses) == 1
    latest = diagnoses[0]
    assert latest["request_id"] == "resp-kimi"
    assert latest["prior_request_id"] == "resp-zai"
    assert latest["immediate_resume"] is False
    assert latest["unavailable_reason"] == "provider_scope_mismatch"
    assert latest["rapid_cached_token_loss"] is False
    assert latest["provider"] == "kimi_code"
    assert latest["prior_provider"] == "zai_coding_plan"


def test_native_predecessor_blocks_immediate_resume() -> None:
    """A completed non-adapter row is the predecessor, not a skipped one."""
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        _pair_diagnoses,
    )

    compaction = {
        "session_id": "native-gap",
        "provider": "kimi_code",
        "input_tokens": 12_000,
        "cache_read_input_tokens": 0,
        "is_compact_summary": True,
        "compact_summary_role": "event",
        "start_time": 1.0,
        "end_time": 2.0,
        "litellm_call_id": "r8",
        "provider_response_id": "resp-r8",
        "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
    }
    native = {
        "session_id": "native-gap",
        "provider": "openai",
        "input_tokens": 40_000,
        "cache_read_input_tokens": 20_000,
        "is_compact_summary": False,
        "start_time": 3.0,
        "end_time": 4.0,
        "litellm_call_id": "r9",
        "provider_response_id": "resp-r9",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 20_000},
    }
    kimi = {
        "session_id": "native-gap",
        "provider": "kimi_code",
        "input_tokens": 12_400,
        "cache_read_input_tokens": 12_000,
        "is_compact_summary": False,
        "start_time": 5.0,
        "end_time": 6.0,
        "litellm_call_id": "r10",
        "provider_response_id": "resp-r10",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 12_000},
    }
    diagnoses = _pair_diagnoses([compaction, native, kimi])
    assert len(diagnoses) == 1
    latest = diagnoses[0]
    assert latest["request_id"] == "resp-r10"
    assert latest["prior_request_id"] == "resp-r9"
    assert latest["immediate_resume"] is False
    assert latest["unavailable_reason"] == "provider_scope_mismatch"
    assert latest["rapid_cached_token_loss"] is False
    assert latest["provider"] == "kimi_code"
    assert latest["prior_provider"] == "openai"
    assert latest["token_change"]["prior_input_tokens"] == 40_000
    assert latest["token_change"]["current_input_tokens"] == 12_400

    trailing_native = {
        **native,
        "litellm_call_id": "r11",
        "provider_response_id": "resp-r11",
        "start_time": 7.0,
        "end_time": 8.0,
    }
    assert _pair_diagnoses([compaction, kimi, trailing_native]) == []


def test_embedding_is_not_a_generation_predecessor() -> None:
    """An embedding is not the next request. A native completion still is."""
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        _pair_diagnoses,
    )

    compaction = {
        "session_id": "embed-gap",
        "provider": "kimi_code",
        "call_type": "acompletion",
        "input_tokens": 12_000,
        "cache_read_input_tokens": 0,
        "is_compact_summary": True,
        "compact_summary_role": "event",
        "start_time": 1.0,
        "end_time": 2.0,
        "litellm_call_id": "r17",
        "provider_response_id": "resp-r17",
        "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
    }
    embedding = {
        "session_id": "embed-gap",
        "provider": "openai",
        "call_type": "aembedding",
        "input_tokens": 100,
        "cache_read_input_tokens": 0,
        "is_compact_summary": False,
        "start_time": 3.0,
        "end_time": 4.0,
        "litellm_call_id": "r18",
        "provider_response_id": "resp-r18",
        "metadata": {"cached_tokens_state": "missing"},
    }
    kimi = {
        "session_id": "embed-gap",
        "provider": "kimi_code",
        "call_type": "acompletion",
        "input_tokens": 12_400,
        "cache_read_input_tokens": 12_000,
        "is_compact_summary": False,
        "start_time": 5.0,
        "end_time": 6.0,
        "litellm_call_id": "r19",
        "provider_response_id": "resp-r19",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 12_000},
    }
    diagnoses = _pair_diagnoses([compaction, embedding, kimi])
    assert len(diagnoses) == 1
    latest = diagnoses[0]
    assert latest["request_id"] == "resp-r19"
    assert latest["prior_request_id"] == "resp-r17"
    assert latest["immediate_resume"] is True
    assert latest["rapid_cached_token_loss"] is False

    native = {
        **embedding,
        "session_id": "native-gen",
        "call_type": "acompletion",
        "input_tokens": 40_000,
        "cache_read_input_tokens": 20_000,
        "litellm_call_id": "r9",
        "provider_response_id": "resp-r9",
        "metadata": {"cached_tokens_state": "positive", "cached_tokens": 20_000},
    }
    native_kimi = {**kimi, "session_id": "native-gen", "litellm_call_id": "r10"}
    native_compact = {**compaction, "session_id": "native-gen", "litellm_call_id": "r8"}
    native_pair = _pair_diagnoses([native_compact, native, native_kimi])
    assert len(native_pair) == 1
    assert native_pair[0]["prior_request_id"] == "resp-r9"
    assert native_pair[0]["immediate_resume"] is False
    assert native_pair[0]["unavailable_reason"] == "provider_scope_mismatch"

    nested_side = {
        **embedding,
        "session_id": "nested-side",
        "provider": "xai",
        "call_type": "acompletion",
        "litellm_call_id": "side",
        "metadata": {"grok_prompt_cache_v1": {"side_channel": True}},
    }
    side_pair = _pair_diagnoses(
        [
            {**compaction, "session_id": "nested-side"},
            nested_side,
            {**kimi, "session_id": "nested-side"},
        ]
    )
    assert len(side_pair) == 1
    assert side_pair[0]["prior_request_id"] == "resp-r17"
    assert side_pair[0]["immediate_resume"] is True


def test_image_edit_and_search_are_not_conversational_predecessors() -> None:
    """Operation names and request routes share one non-conversational gate."""
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        _pair_diagnoses,
    )

    def _row(session_id: str, call_id: str, provider: str, call_type: str, **extra: object) -> dict:
        row = {
            "session_id": session_id,
            "provider": provider,
            "call_type": call_type,
            "input_tokens": 12_000,
            "cache_read_input_tokens": 0,
            "is_compact_summary": False,
            "start_time": 3.0,
            "end_time": 4.0,
            "litellm_call_id": call_id,
            "provider_response_id": f"resp-{call_id}",
            "metadata": {"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
        }
        row.update(extra)
        return row

    compaction = _row(
        "image-gap",
        "compact",
        "kimi_code",
        "acompletion",
        is_compact_summary=True,
        compact_summary_role="event",
        start_time=1.0,
        end_time=2.0,
        provider_response_id="resp-compact",
    )
    resume = _row(
        "image-gap",
        "resume",
        "kimi_code",
        "acompletion",
        input_tokens=12_400,
        cache_read_input_tokens=12_000,
        start_time=5.0,
        end_time=6.0,
        metadata={"cached_tokens_state": "positive", "cached_tokens": 12_000},
        provider_response_id="resp-resume",
    )
    for middle_type in (
        "aimage_edit",
        "/v1/images/edits",
        "/openai/deployments/model-a/embeddings",
    ):
        middle = _row("image-gap", "middle", "openai", middle_type)
        diagnoses = _pair_diagnoses([compaction, middle, resume])
        assert len(diagnoses) == 1
        assert diagnoses[0]["prior_request_id"] == "resp-compact"
        assert diagnoses[0]["request_id"] == "resp-resume"
        assert diagnoses[0]["immediate_resume"] is True

    thread_run = _row(
        "thread-gap",
        "thread-run",
        "openai",
        "/v1/threads/thread-fixture/runs",
        input_tokens=40_000,
        cache_read_input_tokens=20_000,
        metadata={"cached_tokens_state": "positive", "cached_tokens": 20_000},
        provider_response_id="resp-thread",
    )
    thread_pair = _pair_diagnoses(
        [
            {**compaction, "session_id": "thread-gap"},
            thread_run,
            {**resume, "session_id": "thread-gap"},
        ]
    )
    assert len(thread_pair) == 1
    assert thread_pair[0]["prior_request_id"] == "resp-thread"
    assert thread_pair[0]["immediate_resume"] is False
    assert thread_pair[0]["unavailable_reason"] == "provider_scope_mismatch"

    warm = _row(
        "search-gap",
        "warm",
        "zai_coding_plan",
        "acompletion",
        input_tokens=90_000,
        cache_read_input_tokens=88_000,
        start_time=1.0,
        end_time=2.0,
        metadata={"cached_tokens_state": "positive", "cached_tokens": 88_000},
        provider_response_id="resp-warm",
    )
    drop = _row(
        "search-gap",
        "drop",
        "zai_coding_plan",
        "acompletion",
        input_tokens=91_000,
        cache_read_input_tokens=0,
        start_time=5.0,
        end_time=6.0,
        metadata={"cached_tokens_state": "explicit_zero", "cached_tokens": 0},
        provider_response_id="resp-drop",
    )
    for middle_type in ("asearch", "/search"):
        middle = _row("search-gap", "middle", "openai", middle_type, input_tokens=20)
        diagnoses = _pair_diagnoses([warm, middle, drop])
        assert len(diagnoses) == 1
        assert diagnoses[0]["classification"] == "lost_reuse"
        assert diagnoses[0]["rapid_cached_token_loss"] is True
        assert diagnoses[0]["prior_request_id"] == "resp-warm"
        assert diagnoses[0]["token_change"]["prior_cached_tokens"] == 88_000

    blank = _row("blank-gap", "blank", "openai", "", input_tokens=40_000, cache_read_input_tokens=20_000)
    blank["call_type"] = None
    blank["metadata"] = {"cached_tokens_state": "positive", "cached_tokens": 20_000}
    blank["provider_response_id"] = "resp-blank"
    diagnoses = _pair_diagnoses(
        [
            {**compaction, "session_id": "blank-gap"},
            blank,
            {**resume, "session_id": "blank-gap"},
        ]
    )
    assert len(diagnoses) == 1
    assert diagnoses[0]["prior_request_id"] == "resp-blank"
    assert diagnoses[0]["immediate_resume"] is False

    passthrough = _row(
        "pass-gap",
        "pass",
        "openai",
        "pass_through_endpoint",
        input_tokens=40_000,
        cache_read_input_tokens=20_000,
        metadata={"cached_tokens_state": "positive", "cached_tokens": 20_000},
        provider_response_id="resp-pass",
    )
    diagnoses = _pair_diagnoses(
        [
            {**compaction, "session_id": "pass-gap"},
            passthrough,
            {**resume, "session_id": "pass-gap"},
        ]
    )
    assert diagnoses[0]["prior_request_id"] == "resp-pass"
    assert diagnoses[0]["unavailable_reason"] == "provider_scope_mismatch"


def test_json_string_metadata_keeps_cached_token_counts() -> None:
    """asyncpg can return the metadata column as a JSON string."""
    from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
        comparison_from_session_rows,
    )

    prior = {
        "provider": "zai_coding_plan",
        "input_tokens": 88_353,
        "cache_read_input_tokens": 88_256,
        "is_compact_summary": False,
        "start_time": 1.0,
        "end_time": 2.0,
        "litellm_call_id": "prior-json",
        "metadata": '{"cached_tokens_state": "positive"}',
    }
    current = {
        "provider": "zai_coding_plan",
        "input_tokens": 88_480,
        "cache_read_input_tokens": 0,
        "is_compact_summary": False,
        "compact_summary_role": "resume_context",
        "start_time": 2.4,
        "end_time": 3.0,
        "litellm_call_id": "current-json",
        "metadata": "{}",
    }
    diagnosis = comparison_from_session_rows(prior, current)
    change = diagnosis["token_change"]
    assert change["prior_cached_tokens"] == 88_256
    assert change["classification"] == "unavailable"
    assert "current_cached_tokens" not in change
    assert diagnosis["rapid_cached_token_loss"] is False
    assert diagnosis["immediate_resume"] is False

    reported_zero = {
        **current,
        "litellm_call_id": "current-explicit-zero",
        "metadata": '{"cached_tokens_state": "explicit_zero", "cached_tokens": 0}',
    }
    reported = comparison_from_session_rows(prior, reported_zero)
    reported_change = reported["token_change"]
    assert reported_change["current_cached_tokens"] == 0
    assert reported["classification"] == "lost_reuse"
    assert reported["rapid_cached_token_loss"] is True


def test_changed_outbound_tools_change_the_stored_fingerprint() -> None:
    """Identical messages with different outbound tools must not compare identical."""
    from litellm.llms.zai_coding_plan.adapters.adapter import (
        _store_final_request_prefix,
    )

    messages = [{"role": "user", "content": "same"}]
    first: dict = {}
    second: dict = {}
    _store_final_request_prefix(
        first,
        None,
        messages,
        tools=[{"type": "function", "function": {"name": "pwd"}}],
        model="glm-5.3-flash",
    )
    _store_final_request_prefix(
        second,
        None,
        messages,
        tools=[{"type": "function", "function": {"name": "ls"}}],
        model="glm-5.3-flash",
    )
    assert first["prefix_item_fingerprints"] == second["prefix_item_fingerprints"]
    assert first["tools_digest"] != second["tools_digest"]
    assert "pwd" not in str(first["tools_digest"])
    diagnosis = comparison_from_session_rows(
        {
            "provider": "zai_coding_plan",
            "input_tokens": 100,
            "cache_read_input_tokens": 80,
            "metadata": {
                "cached_tokens_state": "positive",
                "cached_tokens": 80,
                **{key: first[key] for key in (
                    "prefix_item_types",
                    "prefix_item_fingerprints",
                    "model_digest",
                    "tools_digest",
                )},
            },
        },
        {
            "provider": "zai_coding_plan",
            "input_tokens": 100,
            "cache_read_input_tokens": 80,
            "metadata": {
                "cached_tokens_state": "positive",
                "cached_tokens": 80,
                **{key: second[key] for key in (
                    "prefix_item_types",
                    "prefix_item_fingerprints",
                    "model_digest",
                    "tools_digest",
                )},
            },
        },
    )
    assert diagnosis["prefix_comparison"]["settings_changed"] == ["tools"]


def test_kimi_mapped_effort_is_stored_after_reasoning_mapping() -> None:
    """The digest is written after Kimi maps the effort it will send."""
    from litellm.llms.kimi_code.adapters import adapter as kimi_adapter

    def _mapped(effort: str) -> dict:
        metadata: dict = {}
        completion = {"reasoning_effort": effort, "metadata": metadata}
        kimi_adapter._apply_kimi_reasoning_effort(
            request_body={"reasoning_effort": effort},
            upstream_model="k3.1-pro",
            forced_effort=None,
            completion_kwargs=completion,
        )
        return metadata

    low_metadata = _mapped("low")
    high_metadata = _mapped("max")
    assert low_metadata["reasoning_effort_digest"] != high_metadata["reasoning_effort_digest"]
    fields = ("prefix_item_types", "prefix_item_fingerprints", "reasoning_effort_digest")
    shared = {
        "prefix_item_types": ["message"],
        "prefix_item_fingerprints": ["ab" * 32],
    }
    diagnosis = comparison_from_session_rows(
        {
            "provider": "kimi_code",
            "input_tokens": 100,
            "cache_read_input_tokens": 80,
            "metadata": {
                "cached_tokens_state": "positive",
                "cached_tokens": 80,
                **shared,
                "reasoning_effort_digest": low_metadata["reasoning_effort_digest"],
            },
        },
        {
            "provider": "kimi_code",
            "input_tokens": 100,
            "cache_read_input_tokens": 80,
            "metadata": {
                "cached_tokens_state": "positive",
                "cached_tokens": 80,
                **shared,
                "reasoning_effort_digest": high_metadata["reasoning_effort_digest"],
            },
        },
    )
    assert "reasoning_effort" in diagnosis["prefix_comparison"]["settings_changed"]


def test_changed_outbound_reasoning_effort_is_a_settings_change() -> None:
    from litellm.llms.zai_coding_plan.adapters.adapter import (
        _store_final_request_prefix,
    )

    messages = [{"role": "user", "content": "same"}]
    tools = [{"type": "function", "function": {"name": "pwd"}}]
    low: dict = {}
    high: dict = {}
    _store_final_request_prefix(low, None, messages, tools=tools, reasoning_effort="low")
    _store_final_request_prefix(high, None, messages, tools=tools, reasoning_effort="max")
    assert low["tools_digest"] == high["tools_digest"]
    assert low["reasoning_effort_digest"] != high["reasoning_effort_digest"]
    fields = (
        "prefix_item_types",
        "prefix_item_fingerprints",
        "tools_digest",
        "reasoning_effort_digest",
    )
    diagnosis = comparison_from_session_rows(
        {
            "provider": "zai_coding_plan",
            "input_tokens": 100,
            "cache_read_input_tokens": 80,
            "metadata": {"cached_tokens_state": "positive", "cached_tokens": 80, **{key: low[key] for key in fields}},
        },
        {
            "provider": "zai_coding_plan",
            "input_tokens": 100,
            "cache_read_input_tokens": 80,
            "metadata": {"cached_tokens_state": "positive", "cached_tokens": 80, **{key: high[key] for key in fields}},
        },
    )
    assert diagnosis["prefix_comparison"]["settings_changed"] == ["reasoning_effort"]
    # Ordered messages are identical. The tool change is a settings change,
    # which compare_snapshots reports beside the item relation.
    assert diagnosis["prefix_comparison"]["relation"] == "identical"


def test_stored_prefix_fingerprints_compare_without_a_prepared_body() -> None:
    shared = "ab" * 32
    changed = "cd" * 32
    message = "do not persist this prompt"
    diagnosis = comparison_from_session_rows(
        {
            "input_tokens": 90_000,
            "cache_read_input_tokens": 80_000,
            "is_compact_summary": False,
            "start_time": 1.0,
            "end_time": 2.0,
            "provider": "zai_coding_plan",
            "provider_response_id": "resp-prior",
            "metadata": {
                "cached_tokens_state": "positive",
                "cached_tokens": 80_000,
                "prefix_item_types": ["message"],
                "prefix_item_fingerprints": [shared],
                "message_text": message,
            },
        },
        {
            "input_tokens": 91_000,
            "cache_read_input_tokens": 80_000,
            "is_compact_summary": False,
            "start_time": 3.0,
            "end_time": 4.0,
            "provider": "zai_coding_plan",
            "provider_response_id": "resp-current",
            "metadata": {
                "cached_tokens_state": "positive",
                "cached_tokens": 80_000,
                "prefix_item_types": ["message", "message"],
                "prefix_item_fingerprints": [shared, changed],
            },
        },
    )
    prefix = diagnosis["prefix_comparison"]
    assert prefix["availability"] == "available"
    assert prefix["relation"] == "appended"
    assert prefix["append_only"] is True
    assert message not in str(diagnosis)


def test_attach_drops_smuggled_body_and_session_header() -> None:
    metadata: dict = {}
    stored = attach_adapter_cache_comparison(
        metadata,
        {
            "availability": "available",
            "classification": "retained",
            "rapid_cached_token_loss": False,
            "prepared_body": {"input": "do not persist this prompt"},
            "x-session-id": "session-header-secret",
            "prefix_comparison": {
                "availability": "available",
                "relation": "equal",
                "append_only": True,
                "settings_changed": [],
                "prepared_body": {"input": "do not persist this prompt"},
            },
        },
    )
    rendered = str(metadata["adapter_prompt_cache_v1"])
    assert stored is metadata["adapter_prompt_cache_v1"]
    assert "prepared_body" not in stored
    assert "x-session-id" not in stored
    assert "do not persist this prompt" not in rendered
    assert "session-header-secret" not in rendered
    assert stored["prefix_comparison"]["relation"] == "equal"
    assert stored["prefix_comparison"]["append_only"] is True
