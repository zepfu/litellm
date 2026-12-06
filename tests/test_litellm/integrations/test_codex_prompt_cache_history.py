"""D1-802: ``codex_prompt_cache_v1`` write gate, protected merge, readback."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest

from litellm.integrations import aawm_agent_identity
from litellm.integrations.aawm_session_history import codex_prompt_cache as d1
from litellm.integrations.aawm_session_history.record import (
    _build_session_history_record,
    _build_session_history_db_payload,
    _persist_session_history_record_with_receipts,
    _persist_session_history_records_with_receipts,
)
from tests.test_litellm.integrations.test_aawm_agent_identity import _FakePool, _base_kwargs

CALL_ID = "call-d1-0001"
T0 = "2026-12-06T12:00:00Z"


def _usage(state: str = "absent") -> dict[str, Any]:
    if state == "reported":
        return {
            "state": "reported",
            "value": 0,
            "source": "response.usage.input_tokens_details.cached_tokens",
        }
    return {"state": state, "value": None, "source": None}


def _comparison_unavailable() -> dict[str, Any]:
    return {
        "availability": "missing",
        "unavailable_reason": "no_baseline",
        "matched_prior_item_count": None,
        "relation": None,
        "append_only": None,
        "first_changed_index": None,
        "prior_item_type": None,
        "current_item_type": None,
        "settings_changed": [],
    }


def _attempt(
    ordinal: int = 1,
    *,
    call_id: str = CALL_ID,
    ticket: str | None = None,
) -> dict[str, Any]:
    return {
        "ordinal": ordinal,
        "litellm_call_id": call_id,
        "retry_parent": None,
        "state": "sealed",
        "terminal_outcome": "completed",
        "dispatched_at_utc": T0,
        "followup_started_at_utc": T0,
        "account_label": "acct",
        "account_hash": "h",
        "model": "gpt-6",
        "is_follow_up": False,
        "turn_state_stages": {
            "received": True,
            "verified": True,
            "final_header_present": True,
            "forwarded": True,
        },
        "upstream_request_id": "req-1",
        "upstream_request_id_source": "x-request-id",
        "provider_response_id": "resp-1",
        "native_terminal_observed_at_utc": T0,
        "input_tokens": _usage("reported"),
        "cached_tokens": _usage("reported"),
        "provider_diagnostic": None,
        "comparison": _comparison_unavailable(),
        "promotion_ticket": ticket,
    }


def _namespace(attempt: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "version": 1,
        "logical_request_id": "lr-1",
        "followup_started_at_utc": T0,
        "canonical_session_id": "sess-1",
        "environment": "codex",
        "predecessor": None,
        "attempts": {"1": attempt if attempt is not None else _attempt()},
    }


class _StubConn:
    """Asyncpg-shaped connection double recording SQL and bind positions."""

    def __init__(self, rows: list[Any] | None = None):
        self.rows = list(rows or [])
        self.executed: list[Any] = []
        self.fetched: list[Any] = []

    async def execute(self, sql, *args):
        self.executed.append(("execute", sql, args))

    async def executemany(self, sql, args):
        self.executed.append(("executemany", sql, list(args)))

    async def fetch(self, sql, *args):
        self.fetched.append((sql, args))
        return list(self.rows)


def _patch_pool(monkeypatch, conn) -> None:
    monkeypatch.setattr(
        aawm_agent_identity,
        "_get_aawm_session_history_pool",
        AsyncMock(return_value=_FakePool(conn)),
    )
    monkeypatch.setattr(aawm_agent_identity, "_ensure_session_history_schema", AsyncMock())
    monkeypatch.setattr(
        aawm_agent_identity,
        "_apply_claude_auto_review_parent_identity_from_store",
        AsyncMock(),
    )
    monkeypatch.setattr(aawm_agent_identity, "_update_session_history_previous_gap_ms", AsyncMock())
    monkeypatch.setattr(aawm_agent_identity, "_persist_codex_review_decisions", AsyncMock())


def _base_record(call_id: str = CALL_ID, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "litellm_call_id": call_id,
        "session_id": "session-1",
        "trace_id": "trace-1",
        "provider_response_id": "resp-1",
        "provider": "openai",
        "model": "gpt-6",
        "model_group": "gpt-6",
        "agent_name": "eyes",
        "tenant_id": "litellm",
        "call_type": "pass_through_endpoint",
        "start_time": None,
        "end_time": None,
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "reasoning_tokens_reported": None,
        "reasoning_tokens_estimated": None,
        "reasoning_tokens_source": "not_applicable",
        "reasoning_present": False,
        "thinking_signature_present": False,
        "tool_call_count": 0,
        "tool_names": [],
        "file_read_count": 0,
        "file_modified_count": 0,
        "git_commit_count": 0,
        "git_push_count": 0,
        "tool_activity": [],
        "response_cost_usd": 0.0,
        "metadata": metadata if metadata is not None else {},
    }


# --- write-side validator -------------------------------------------------


def test_validator_normalizes_a_complete_v1_namespace() -> None:
    namespace = _namespace()
    normalized = d1.validate_codex_prompt_cache_v1_for_write(namespace, call_id=CALL_ID)

    assert normalized is not None
    assert set(normalized) == d1._NAMESPACE_KEYS
    assert normalized["conflicts"] == {}
    assert normalized["attempts"]["1"]["ordinal"] == 1
    assert normalized["attempts"]["1"]["promotion_ticket"] is None
    assert "conflicts" not in namespace  # input is never mutated


def test_validator_normalizes_settings_changed_to_declaration_order() -> None:
    attempt = _attempt()
    attempt["comparison"] = {
        **_comparison_unavailable(),
        "availability": "available",
        "unavailable_reason": None,
        "matched_prior_item_count": 0,
        "relation": "changed",
        "append_only": False,
        "first_changed_index": 0,
        "prior_item_type": "message",
        "current_item_type": "function_call",
        "settings_changed": ["prepared_body", "tools", "model"],
    }
    normalized = d1.validate_codex_prompt_cache_v1_for_write(_namespace(attempt), call_id=CALL_ID)

    assert normalized is not None
    assert normalized["attempts"]["1"]["comparison"]["settings_changed"] == [
        "model",
        "tools",
        "prepared_body",
    ]


@pytest.mark.parametrize(
    "mutate,label",
    [
        (lambda a: a.update(version=2), "version"),
        (lambda a: a.update(version="1"), "version"),
        (lambda a: a.update(logical_request_id=""), "logical_request_id"),
        (lambda a: a.update(followup_started_at_utc="2026-12-06T12:00:00"), "timestamp"),
        (lambda a: a.update(followup_started_at_utc="2026-13-06T12:00:00Z"), "timestamp"),
        (lambda a: a.update(environment=""), "environment"),
        (lambda a: a.update(turn_state={"x": 1}), "unexpected keys"),
        (lambda a: a.pop("predecessor"), "missing required keys"),
        (lambda a: a.update(attempts={}), "attempts"),
        (lambda a: a.update(attempts={"0": _attempt(0)}), "attempts"),
        (lambda a: a.update(attempts={"01": _attempt(1)}), "attempts"),
        (lambda a: a.update(attempts={"1": "sealed"}), "expected object"),
    ],
)
def test_validator_rejects_malformed_namespace(mutate, label: str) -> None:
    namespace = _namespace()
    mutate(namespace)

    with pytest.raises(d1.CodexPromptCacheWriteError) as excinfo:
        d1.validate_codex_prompt_cache_v1_for_write(namespace, call_id=CALL_ID)
    assert label in str(excinfo.value)


@pytest.mark.parametrize(
    "mutate,label",
    [
        (lambda a: a.update(litellm_call_id="call-other"), "does not match owning row"),
        (lambda a: a.update(ordinal=2), "does not match its map key"),
        (lambda a: a.update(state="sealed!"), "closed enum"),
        (lambda a: a.update(terminal_outcome="ok"), "closed enum"),
        (lambda a: a.update(dispatched_at_utc=None), "must be null iff"),
        (lambda a: a.update(terminal_outcome="synthetic"), "must be null iff"),
        (lambda a: a.update(followup_started_at_utc=None), "required"),
        (lambda a: a.update(model=""), "non-empty text"),
        (lambda a: a.update(is_follow_up="no"), "boolean"),
        (lambda a: a.update(upstream_request_id=None), "null iff"),
        (lambda a: a.update(upstream_request_id_source=None), "null iff"),
        (lambda a: a.update(upstream_request_id_source="header"), "closed enum"),
        (lambda a: a.update(provider_diagnostic="exploded"), "closed enum"),
        (lambda a: a.update(promotion_ticket="has space"), "opaque ticket"),
        (lambda a: a.update(promotion_ticket="x" * 513), "opaque ticket"),
        (lambda a: a.update(input_tokens="state"), "expected object"),
        (lambda a: a.pop("retry_parent"), "missing required keys"),
    ],
)
def test_validator_rejects_malformed_attempt(mutate, label: str) -> None:
    attempt = _attempt()
    mutate(attempt)

    with pytest.raises(d1.CodexPromptCacheWriteError) as excinfo:
        d1.validate_codex_prompt_cache_v1_for_write(_namespace(attempt), call_id=CALL_ID)
    assert label in str(excinfo.value)


def test_validator_accepts_a_never_dispatched_attempt() -> None:
    attempt = _attempt()
    attempt["terminal_outcome"] = "synthetic"
    attempt["dispatched_at_utc"] = None
    attempt["native_terminal_observed_at_utc"] = None

    normalized = d1.validate_codex_prompt_cache_v1_for_write(_namespace(attempt), call_id=CALL_ID)

    assert normalized is not None
    assert normalized["attempts"]["1"]["dispatched_at_utc"] is None


def test_validator_rejects_native_terminal_observed_before_dispatch() -> None:
    attempt = _attempt()
    attempt["terminal_outcome"] = "synthetic"
    attempt["dispatched_at_utc"] = None
    # native_terminal_observed_at_utc stays set, so it would precede dispatch.
    with pytest.raises(d1.CodexPromptCacheWriteError) as excinfo:
        d1.validate_codex_prompt_cache_v1_for_write(_namespace(attempt), call_id=CALL_ID)
    assert "cannot precede dispatch" in str(excinfo.value)


@pytest.mark.parametrize(
    "bad",
    [
        {"state": "reported", "value": -1, "source": "response.usage.input_tokens"},
        {"state": "reported", "value": None, "source": "response.usage.input_tokens"},
        {"state": "reported", "value": True, "source": "response.usage.input_tokens"},
        {"state": "reported", "value": 1.5, "source": "response.usage.input_tokens"},
        {"state": "reported", "value": 1, "source": "response.usage"},
        {"state": "absent", "value": 3, "source": None},
        {"state": "absent", "value": None, "source": "response.usage.input_tokens"},
        {"state": "invalid", "value": None, "source": None},
        {"state": "bogus", "value": None, "source": None},
        {"state": "absent", "value": None, "source": None, "value_path": "x"},
        "not-an-object",
    ],
)
def test_validator_rejects_bad_usage(bad: Any) -> None:
    attempt = _attempt()
    attempt["input_tokens"] = bad

    with pytest.raises(d1.CodexPromptCacheWriteError):
        d1.validate_codex_prompt_cache_v1_for_write(_namespace(attempt), call_id=CALL_ID)


def test_validator_rejects_bad_comparison() -> None:
    cases: list[dict[str, Any]] = []
    # ``reason`` is not a v1 key; the reader uses ``unavailable_reason``.
    cases.append({**_comparison_unavailable(), "reason": "no_baseline"})
    # Available comparisons cannot carry a reason.
    cases.append(
        {
            **_comparison_unavailable(),
            "availability": "available",
            "unavailable_reason": "no_baseline",
        }
    )
    # ``changed`` requires ``first_changed_index``.
    cases.append(
        {
            **_comparison_unavailable(),
            "availability": "available",
            "unavailable_reason": None,
            "matched_prior_item_count": 3,
            "relation": "changed",
            "append_only": False,
            "first_changed_index": None,
            "prior_item_type": "message",
            "current_item_type": "function_call",
        }
    )
    # Non-available comparisons cannot carry results.
    cases.append({**_comparison_unavailable(), "matched_prior_item_count": 1})
    # ``settings_changed`` must stay inside the closed enum.
    cases.append({**_comparison_unavailable(), "settings_changed": ["temperature"]})
    # A reason that belongs to another availability is rejected.
    cases.append({**_comparison_unavailable(), "availability": "unavailable", "unavailable_reason": "no_baseline"})
    for comparison in cases:
        attempt = _attempt()
        attempt["comparison"] = comparison
        with pytest.raises(d1.CodexPromptCacheWriteError):
            d1.validate_codex_prompt_cache_v1_for_write(_namespace(attempt), call_id=CALL_ID)


def test_validator_conflicts_must_be_subset_of_supplied_attempts() -> None:
    namespace = _namespace()
    namespace["conflicts"] = {"2": True}
    with pytest.raises(d1.CodexPromptCacheWriteError) as excinfo:
        d1.validate_codex_prompt_cache_v1_for_write(namespace, call_id=CALL_ID)
    assert "may only reference supplied ordinals" in str(excinfo.value)


# --- metadata sanitizer and payload builder --------------------------------


def test_sanitizer_strips_only_the_d1_key_from_a_malformed_record() -> None:
    record = _base_record(metadata={"request_tags": ["a"], d1.CODEX_PROMPT_CACHE_METADATA_KEY: {"version": 1}})

    sanitized = d1.sanitized_codex_prompt_cache_metadata(record)

    assert sanitized == {"request_tags": ["a"]}
    # The input record is never mutated.
    assert record["metadata"][d1.CODEX_PROMPT_CACHE_METADATA_KEY] == {"version": 1}


def test_sanitizer_returns_the_original_mapping_when_valid_or_absent() -> None:
    valid = _base_record(metadata={"x": 1, d1.CODEX_PROMPT_CACHE_METADATA_KEY: _namespace()})
    assert d1.sanitized_codex_prompt_cache_metadata(valid) is valid["metadata"]

    absent = _base_record(metadata={"x": 1})
    assert d1.sanitized_codex_prompt_cache_metadata(absent) is absent["metadata"]


def test_payload_builder_strips_malformed_d1_and_keeps_the_rest() -> None:
    record = _base_record(metadata={"request_tags": ["keep"], d1.CODEX_PROMPT_CACHE_METADATA_KEY: {"version": 9}})

    payload = _build_session_history_db_payload(record)

    assert len(payload) == 129
    stored = json.loads(payload[52])
    assert stored["request_tags"] == ["keep"]
    assert d1.CODEX_PROMPT_CACHE_METADATA_KEY not in stored
    assert record["metadata"][d1.CODEX_PROMPT_CACHE_METADATA_KEY] == {"version": 9}


def test_live_record_preserves_valid_d1_namespace_and_rejects_malformed_evidence() -> None:
    namespace = _namespace(_attempt(ticket="awmpt1.opaque"))
    kwargs = _base_kwargs(trace_name="codex")
    kwargs.update(litellm_call_id=CALL_ID, custom_llm_provider="openai", model="gpt-6")
    metadata = kwargs["litellm_params"]["metadata"]
    metadata.update(session_id="sess-1", passthrough_route_family="codex_responses")
    metadata[d1.CODEX_PROMPT_CACHE_METADATA_KEY] = namespace
    result = {"id": "resp-1", "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}

    record = _build_session_history_record(kwargs, result, start_time=T0, end_time=T0)
    assert record is not None
    payload = _build_session_history_db_payload(record)

    stored = json.loads(payload[52])
    assert stored[d1.CODEX_PROMPT_CACHE_METADATA_KEY]["attempts"]["1"]["promotion_ticket"] == ("awmpt1.opaque")

    metadata[d1.CODEX_PROMPT_CACHE_METADATA_KEY] = {**namespace, "prompt": "raw secret"}
    invalid_record = _build_session_history_record(kwargs, result, start_time=T0, end_time=T0)
    assert invalid_record is not None
    assert d1.CODEX_PROMPT_CACHE_METADATA_KEY not in invalid_record["metadata"]


# --- receipt extraction ----------------------------------------------------


def _readback_namespace(**attempt_overrides: Any) -> dict[str, Any]:
    attempt = {**_attempt(ticket="awmpt1.t"), **attempt_overrides}
    return _namespace(attempt)


def test_receipts_only_from_unconflicted_sealed_completed_attempts_with_a_ticket() -> None:
    assert d1.extract_codex_prompt_cache_receipts({CALL_ID: _readback_namespace()}) == [
        {"litellm_call_id": CALL_ID, "ordinal": 1, "promotion_ticket": "awmpt1.t"}
    ]
    suppressed: list[dict[str, Any]] = [
        _readback_namespace(state="dispatched"),
        _readback_namespace(terminal_outcome="failed"),
        {**_readback_namespace(), "conflicts": {"1": True}},
    ]
    for namespace in suppressed:
        assert d1.extract_codex_prompt_cache_receipts({CALL_ID: namespace}) == []


def test_receipts_skip_malformed_readback_rows() -> None:
    assert d1.extract_codex_prompt_cache_receipts({CALL_ID: "not-an-object"}) == []
    assert d1.extract_codex_prompt_cache_receipts({CALL_ID: _readback_namespace()}) != []


# --- in-transaction readback (mocked connection) ---------------------------


def _d1_record(call_id: str = CALL_ID, *, ticket: str | None = "awmpt1.t") -> dict[str, Any]:
    return _base_record(
        call_id,
        metadata={d1.CODEX_PROMPT_CACHE_METADATA_KEY: _namespace(_attempt(call_id=call_id, ticket=ticket))},
    )


@pytest.mark.asyncio
async def test_single_record_readback_runs_inside_transaction_and_returns_receipts(
    monkeypatch,
) -> None:
    conn = _StubConn(rows=[(CALL_ID, _readback_namespace())])
    _patch_pool(monkeypatch, conn)

    receipts = await _persist_session_history_record_with_receipts(_d1_record())

    assert receipts == [{"litellm_call_id": CALL_ID, "ordinal": 1, "promotion_ticket": "awmpt1.t"}]
    assert len(conn.fetched) == 1
    assert "metadata -> 'codex_prompt_cache_v1'" in conn.fetched[0][0]
    assert conn.fetched[0][1] == ([CALL_ID],)
    # The readback is issued only after the primary INSERT has been sent.
    assert conn.executed[0][0] == "execute"
    assert "INSERT INTO public.session_history" in conn.executed[0][1]


@pytest.mark.asyncio
async def test_single_record_readback_is_skipped_without_d1_metadata(monkeypatch) -> None:
    conn = _StubConn()
    _patch_pool(monkeypatch, conn)

    receipts = await _persist_session_history_record_with_receipts(_base_record())

    assert receipts == []
    assert conn.fetched == []


@pytest.mark.asyncio
async def test_readback_parses_the_text_jsonb_returned_by_the_production_pool(
    monkeypatch,
) -> None:
    """asyncpg without a jsonb codec returns the readback column as text."""
    conn = _StubConn(rows=[(CALL_ID, json.dumps(_readback_namespace()))])
    _patch_pool(monkeypatch, conn)

    receipts = await _persist_session_history_record_with_receipts(_d1_record())

    assert receipts == [{"litellm_call_id": CALL_ID, "ordinal": 1, "promotion_ticket": "awmpt1.t"}]


@pytest.mark.asyncio
async def test_batch_readback_runs_after_executemany_and_covers_every_d1_row(
    monkeypatch,
) -> None:
    conn = _StubConn(
        rows=[
            ("call-d1-0001", _readback_namespace()),
            (
                "call-d1-0002",
                _namespace(_attempt(call_id="call-d1-0002", ticket="awmpt1.u")),
            ),
        ]
    )
    _patch_pool(monkeypatch, conn)

    receipts = await _persist_session_history_records_with_receipts(
        [_d1_record("call-d1-0001"), _d1_record("call-d1-0002", ticket="awmpt1.u")]
    )

    assert receipts == [
        {"litellm_call_id": "call-d1-0001", "ordinal": 1, "promotion_ticket": "awmpt1.t"},
        {"litellm_call_id": "call-d1-0002", "ordinal": 1, "promotion_ticket": "awmpt1.u"},
    ]
    assert len(conn.fetched) == 1
    assert conn.fetched[0][1] == (["call-d1-0001", "call-d1-0002"],)
    kinds = [entry[0] for entry in conn.executed]
    assert kinds.index("executemany") < len(kinds)
    # The history executemany precedes the readback; nothing else does.
    assert any("INSERT INTO public.session_history (" in e[1] for e in conn.executed if e[0] == "executemany")


@pytest.mark.asyncio
async def test_batch_readback_is_skipped_when_no_record_carries_d1(monkeypatch) -> None:
    conn = _StubConn()
    _patch_pool(monkeypatch, conn)

    receipts = await _persist_session_history_records_with_receipts([_base_record()])

    assert receipts == []
    assert conn.fetched == []


@pytest.mark.asyncio
async def test_batch_readback_suppresses_receipt_when_readback_marks_conflict(
    monkeypatch,
) -> None:
    conflicted = _readback_namespace()
    conflicted["conflicts"] = {"1": True}
    conn = _StubConn(rows=[(CALL_ID, conflicted)])
    _patch_pool(monkeypatch, conn)

    receipts = await _persist_session_history_records_with_receipts([_d1_record()])

    assert receipts == []


@pytest.mark.asyncio
async def test_batch_readback_is_skipped_for_wait_checkpoints(monkeypatch) -> None:
    conn = _StubConn()
    _patch_pool(monkeypatch, conn)
    record = _d1_record()
    record["_wait_checkpoint"] = True
    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.waits.persist_wait_checkpoints",
        AsyncMock(),
    )

    receipts = await _persist_session_history_records_with_receipts([record])

    assert receipts == []
    assert conn.fetched == []


# --- real PostgreSQL: protected merge and rollback -------------------------
#
# These exercise the actual ``ON CONFLICT`` merge expression against a real
# JSONB engine. They are skipped unless ``D1_802_TEST_POSTGRES_DSN`` points at
# a disposable database; the fixture refuses the shared ``aawm_tristore``.

_PG_DSN = os.environ.get("D1_802_TEST_POSTGRES_DSN", "")
_PG_MARK = pytest.mark.skipif(not _PG_DSN, reason="D1_802_TEST_POSTGRES_DSN not set; real-PG merge tests skipped")


@pytest.fixture
async def pg_conn():
    if not _PG_DSN:
        pytest.skip("D1_802_TEST_POSTGRES_DSN not set")
    if "aawm_tristore" in _PG_DSN:
        pytest.fail("refusing to run destructive D1-802 tests against aawm_tristore")
    asyncpg = pytest.importorskip("asyncpg")
    from litellm.integrations.aawm_session_history import sql

    conn = await asyncpg.connect(_PG_DSN)
    try:
        await conn.execute("DROP TABLE IF EXISTS public.session_history_tool_activity")
        await conn.execute("DROP TABLE IF EXISTS public.session_history")
        await conn.execute(sql._AAWM_SESSION_HISTORY_TABLE_SQL)
        for statement in sql._AAWM_SESSION_HISTORY_ALTER_STATEMENTS:
            await conn.execute(statement)
        for statement in sql._AAWM_SESSION_HISTORY_INDEX_STATEMENTS:
            await conn.execute(statement)
        await conn.execute(sql._AAWM_SESSION_HISTORY_TOOL_ACTIVITY_TABLE_SQL)
        yield conn
    finally:
        await conn.close()


def _pg_payload(call_id: str, namespace: dict[str, Any], **extra) -> list[Any]:
    record = _base_record(call_id, metadata={d1.CODEX_PROMPT_CACHE_METADATA_KEY: namespace})
    record.update(extra)
    return list(_build_session_history_db_payload(record))


async def _pg_insert(conn, call_id: str, namespace: dict[str, Any]) -> None:
    await conn.execute(
        aawm_agent_identity._AAWM_SESSION_HISTORY_INSERT_SQL,
        *_pg_payload(call_id, namespace),
    )


async def _pg_d1(conn, call_id: str) -> Any:
    return await conn.fetchval(
        "SELECT metadata -> 'codex_prompt_cache_v1' FROM public.session_history WHERE litellm_call_id = $1",
        call_id,
    )


def _ticketed(*, call_id: str = CALL_ID, ordinal: int = 1, ticket: str = "awmpt1.t") -> dict[str, Any]:
    return _namespace(_attempt(ordinal, call_id=call_id, ticket=ticket))


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_merge_preserves_distinct_ordinals_from_both_sides(pg_conn) -> None:
    first = _ticketed()
    first["attempts"] = {"1": _attempt(1, ticket="awmpt1.a")}
    await _pg_insert(pg_conn, CALL_ID, first)
    second = _ticketed()
    second["attempts"] = {"2": _attempt(2, ticket="awmpt1.b")}
    await _pg_insert(pg_conn, CALL_ID, second)

    merged = json.loads(await _pg_d1(pg_conn, CALL_ID))

    assert sorted(merged["attempts"]) == ["1", "2"]
    assert merged["attempts"]["1"]["promotion_ticket"] == "awmpt1.a"
    assert merged["attempts"]["2"]["promotion_ticket"] == "awmpt1.b"
    assert not merged.get("conflicts")


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_merge_keeps_stored_namespace_headers(pg_conn) -> None:
    first = _ticketed()
    await _pg_insert(pg_conn, CALL_ID, first)
    replay = _ticketed()
    replay.update(
        logical_request_id="lr-reidentified",
        followup_started_at_utc="2026-12-06T12:00:01Z",
        canonical_session_id="sess-reidentified",
        environment="other-environment",
        predecessor={"litellm_call_id": "call-prior", "ordinal": 1},
    )
    replay["attempts"] = {"2": _attempt(2, ticket="awmpt1.second")}

    await _pg_insert(pg_conn, CALL_ID, replay)

    merged = json.loads(await _pg_d1(pg_conn, CALL_ID))
    for key in (
        "version",
        "logical_request_id",
        "followup_started_at_utc",
        "canonical_session_id",
        "environment",
        "predecessor",
    ):
        assert merged[key] == first[key]
    assert sorted(merged["attempts"]) == ["1", "2"]


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_recent_drop_projects_persisted_matching_prefix(pg_conn) -> None:
    from litellm.integrations.aawm_session_history import codex_prompt_cache_drops as drops

    prior_id = "call-d1-prior"
    prior = _attempt(call_id=prior_id)
    prior["input_tokens"] = {"state": "reported", "value": 150_000, "source": "response.usage.input_tokens"}
    prior["cached_tokens"]["value"] = 140_000
    prior["upstream_request_id"] = "req-prior"

    current = _attempt()
    current["input_tokens"] = {"state": "reported", "value": 151_000, "source": "response.usage.input_tokens"}
    current.update(
        upstream_request_id="req-current",
        followup_started_at_utc="2026-12-06T12:00:10Z",
        dispatched_at_utc="2026-12-06T12:00:10Z",
        native_terminal_observed_at_utc="2026-12-06T12:00:11Z",
        is_follow_up=True,
        comparison={
            **_comparison_unavailable(),
            "availability": "available",
            "unavailable_reason": None,
            "matched_prior_item_count": 5,
            "relation": "appended",
            "append_only": True,
            "first_changed_index": 5,
            "prior_item_type": "end_of_input",
            "current_item_type": "message",
            "settings_changed": ["prepared_body"],
        },
    )
    current_namespace = _namespace(current)
    current_namespace["followup_started_at_utc"] = current["followup_started_at_utc"]
    current_namespace["predecessor"] = {"litellm_call_id": prior_id, "ordinal": 1}
    for call_id, namespace in ((prior_id, _namespace(prior)), (CALL_ID, current_namespace)):
        await pg_conn.execute(
            aawm_agent_identity._AAWM_SESSION_HISTORY_INSERT_SQL,
            *_pg_payload(call_id, namespace, litellm_environment="codex"),
        )

    since = datetime.fromisoformat(T0)
    records = await drops._fetch_rows_with_timeout(
        pg_conn,
        since=since,
        until=since + timedelta(minutes=1),
        environment="codex",
        account_hash="h",
        model="gpt-6",
        canonical_session_id="sess-1",
        limit=2,
        timeout_ms=5000,
    )
    matches, exclusions = drops._project_fetched_rows(records)

    assert not exclusions
    (match,) = matches
    assert match["gap_seconds"] == 10
    assert match["upstream_request_id"] == "req-current"
    assert match["cached_tokens"] == 0
    assert match["predecessor"]["upstream_request_id"] == "req-prior"
    assert match["predecessor"]["cached_tokens"] == 140_000
    assert match["classification"] == drops.CLASSIFICATION_UNCHANGED_UNEXPLAINED


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_identical_replay_is_a_no_op(pg_conn) -> None:
    namespace = _ticketed()
    await _pg_insert(pg_conn, CALL_ID, namespace)
    before = json.loads(await _pg_d1(pg_conn, CALL_ID))

    await _pg_insert(pg_conn, CALL_ID, namespace)

    assert json.loads(await _pg_d1(pg_conn, CALL_ID)) == before


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_contradiction_keeps_first_payload_and_sets_sticky_conflict(
    pg_conn,
) -> None:
    await _pg_insert(pg_conn, CALL_ID, _ticketed(ticket="awmpt1.first"))
    contradicting = _ticketed(ticket="awmpt1.second")
    contradicting["attempts"]["1"]["account_label"] = "other-account"

    await _pg_insert(pg_conn, CALL_ID, contradicting)

    merged = json.loads(await _pg_d1(pg_conn, CALL_ID))
    assert merged["attempts"]["1"]["promotion_ticket"] == "awmpt1.first"
    assert merged["attempts"]["1"]["account_label"] == "acct"
    assert merged["conflicts"] == {"1": True}

    # A later identical replay of the FIRST payload cannot clear the flag.
    await _pg_insert(pg_conn, CALL_ID, _ticketed(ticket="awmpt1.first"))
    merged = json.loads(await _pg_d1(pg_conn, CALL_ID))
    assert merged["conflicts"] == {"1": True}


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_replay_without_d1_evidence_does_not_create_namespace(pg_conn) -> None:
    record = _base_record()
    for _ in range(2):
        await pg_conn.execute(
            aawm_agent_identity._AAWM_SESSION_HISTORY_INSERT_SQL,
            *_build_session_history_db_payload(record),
        )

    assert await _pg_d1(pg_conn, CALL_ID) is None


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_incoming_without_d1_cannot_erase_stored_attempts_or_legacy_metadata(
    pg_conn,
) -> None:
    await _pg_insert(pg_conn, CALL_ID, _ticketed(ticket="awmpt1.kept"))
    # An unrelated replay of the same call id carries no D1 namespace at all
    # but does carry ordinary metadata that the generic merge should still
    # accept.
    record = _base_record(CALL_ID, metadata={"request_tags": ["replay"]})
    await pg_conn.execute(
        aawm_agent_identity._AAWM_SESSION_HISTORY_INSERT_SQL,
        *_build_session_history_db_payload(record),
    )

    stored = json.loads(
        await pg_conn.fetchval(
            "SELECT metadata::text FROM public.session_history WHERE litellm_call_id = $1",
            CALL_ID,
        )
    )

    assert stored["codex_prompt_cache_v1"]["attempts"]["1"]["promotion_ticket"] == "awmpt1.kept"
    assert "replay" in stored["request_tags"]


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_non_v1_stored_namespace_survives_no_d1_incoming(pg_conn) -> None:
    # Seed a stored non-v1 namespace directly, bypassing the write gate.
    await pg_conn.execute(
        "INSERT INTO public.session_history (litellm_call_id, session_id, model, metadata)"
        " VALUES ($1, $2, $3, $4::jsonb)",
        CALL_ID,
        "session-1",
        "gpt-6",
        json.dumps({"codex_prompt_cache_v1": {"version": 0, "legacy": True}}),
    )

    record = _base_record(CALL_ID, metadata={"request_tags": ["replay"]})
    await pg_conn.execute(
        aawm_agent_identity._AAWM_SESSION_HISTORY_INSERT_SQL,
        *_build_session_history_db_payload(record),
    )

    merged = json.loads(await _pg_d1(pg_conn, CALL_ID))
    assert merged == {"version": 0, "legacy": True}


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_v1_incoming_replaces_a_non_v1_stored_namespace(pg_conn) -> None:
    await pg_conn.execute(
        "INSERT INTO public.session_history (litellm_call_id, session_id, model, metadata)"
        " VALUES ($1, $2, $3, $4::jsonb)",
        CALL_ID,
        "session-1",
        "gpt-6",
        json.dumps({"codex_prompt_cache_v1": {"version": 0, "legacy": True}}),
    )

    await _pg_insert(pg_conn, CALL_ID, _ticketed())

    merged = json.loads(await _pg_d1(pg_conn, CALL_ID))
    assert merged["version"] == 1
    assert "legacy" not in merged
    assert merged["attempts"]["1"]["promotion_ticket"] == "awmpt1.t"


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_rollback_leaves_no_row_and_yields_no_receipt(pg_conn) -> None:
    from litellm.integrations.aawm_session_history.record import (
        _readback_codex_prompt_cache_receipts,
    )

    receipts: list[dict[str, Any]] = []
    try:
        async with pg_conn.transaction():
            await _pg_insert(pg_conn, CALL_ID, _ticketed())
            receipts.extend(await _readback_codex_prompt_cache_receipts(pg_conn, [CALL_ID]))
            raise RuntimeError("force rollback")
    except RuntimeError:
        pass

    assert receipts  # visible inside the transaction
    # After rollback the row is gone, so nothing could be re-read or released.
    assert (
        await pg_conn.fetchval("SELECT count(*) FROM public.session_history WHERE litellm_call_id = $1", CALL_ID) == 0
    )
    assert await _readback_codex_prompt_cache_receipts(pg_conn, [CALL_ID]) == []


@_PG_MARK
@pytest.mark.asyncio
async def test_pg_same_batch_contradiction_suppresses_the_earlier_receipt(
    pg_conn,
) -> None:
    from litellm.integrations.aawm_session_history.record import (
        _readback_codex_prompt_cache_receipts,
    )

    first = _ticketed(ticket="awmpt1.first")
    contradicting = _ticketed(ticket="awmpt1.second")
    contradicting["attempts"]["1"]["account_label"] = "other-account"

    async with pg_conn.transaction():
        await _pg_insert(pg_conn, CALL_ID, first)
        await _pg_insert(pg_conn, CALL_ID, contradicting)
        # The final readback sees the contradiction and emits no receipt.
        receipts = await _readback_codex_prompt_cache_receipts(pg_conn, [CALL_ID])

    assert receipts == []
