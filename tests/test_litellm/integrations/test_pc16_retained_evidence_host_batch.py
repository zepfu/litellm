"""PC16 retained-evidence readback through the installed identity host.

Production calls ``aawm_agent_identity._persist_session_history_records``.
That object is rebound onto the identity module dict, so the PC16 helpers
and readback SQL must live there too. These tests call that host entry, not
the pre-rebind function.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from litellm.integrations import aawm_agent_identity
from tests.test_litellm.integrations.test_aawm_agent_identity import _FakePool

CALL_ID = "call-pc16-host-1"
_STORED = {
    "schema_version": 1,
    "attempt_id": "attempt-kept",
    "terminal_outcome": "completed",
    "marker": "stored-body",
}
_INCOMING = {
    "schema_version": 1,
    "attempt_id": "attempt-incoming",
    "terminal_outcome": "failed",
    "marker": "incoming-body",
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


def _history_record(
    call_id: str = CALL_ID,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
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


def _assert_host_entry(fn) -> None:
    assert fn.__globals__ is aawm_agent_identity.__dict__


def _persisted_history(conn: _StubConn) -> bool:
    return any(
        kind == "executemany" and "INSERT INTO public.session_history" in sql
        for kind, sql, _args in conn.executed
    )


def test_pc16_retained_evidence_names_are_bound_on_the_identity_host() -> None:
    persist = aawm_agent_identity._persist_session_history_records
    _assert_host_entry(persist)
    _assert_host_entry(aawm_agent_identity._persist_session_history_records_with_receipts)
    for name in (
        "_record_carries_pc16_evidence",
        "_pc16_retained_evidence_from_rows",
        "_readback_pc16_retained_evidence",
    ):
        helper = getattr(aawm_agent_identity, name)
        assert helper.__globals__ is aawm_agent_identity.__dict__
    assert (
        aawm_agent_identity._AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL
        == aawm_agent_identity._readback_pc16_retained_evidence.__globals__[
            "_AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL"
        ]
    )
    assert "json" in aawm_agent_identity.__dict__


@pytest.mark.asyncio
async def test_ordinary_history_batch_returns_empty_retained_map(monkeypatch) -> None:
    conn = _StubConn()
    _patch_pool(monkeypatch, conn)
    persist = aawm_agent_identity._persist_session_history_records
    _assert_host_entry(persist)

    result = await persist([_history_record()])

    assert result == {"pc16_retained_evidence": {}}
    assert _persisted_history(conn)


@pytest.mark.asyncio
async def test_pc16_batch_returns_only_the_stored_readback_object(monkeypatch) -> None:
    conn = _StubConn(rows=[(CALL_ID, json.dumps(_STORED))])
    _patch_pool(monkeypatch, conn)
    persist = aawm_agent_identity._persist_session_history_records
    _assert_host_entry(persist)
    record = _history_record(metadata={"pc16_cache_evidence_v1": dict(_INCOMING)})

    result = await persist([record])

    assert result == {"pc16_retained_evidence": {CALL_ID: _STORED}}
    assert result["pc16_retained_evidence"][CALL_ID] != _INCOMING
    assert conn.fetched == [
        (
            aawm_agent_identity._AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL,
            ([CALL_ID],),
        )
    ]


@pytest.mark.asyncio
async def test_pc16_readback_that_omits_the_call_has_no_entry(monkeypatch) -> None:
    conn = _StubConn(rows=[("other-call", json.dumps(_STORED))])
    _patch_pool(monkeypatch, conn)
    persist = aawm_agent_identity._persist_session_history_records
    _assert_host_entry(persist)

    result = await persist(
        [_history_record(metadata={"pc16_cache_evidence_v1": dict(_INCOMING)})]
    )

    assert CALL_ID not in result["pc16_retained_evidence"]
    assert result == {"pc16_retained_evidence": {"other-call": _STORED}}


@pytest.mark.asyncio
async def test_pc16_empty_readback_does_not_invent_retained_evidence(monkeypatch) -> None:
    conn = _StubConn(rows=[])
    _patch_pool(monkeypatch, conn)
    persist = aawm_agent_identity._persist_session_history_records
    _assert_host_entry(persist)

    result = await persist(
        [_history_record(metadata={"pc16_cache_evidence_v1": dict(_INCOMING)})]
    )

    assert result == {"pc16_retained_evidence": {}}
    assert conn.fetched


@pytest.mark.asyncio
async def test_legacy_receipt_persist_without_retained_argument(monkeypatch) -> None:
    conn = _StubConn()
    _patch_pool(monkeypatch, conn)
    persist = aawm_agent_identity._persist_session_history_records_with_receipts
    _assert_host_entry(persist)

    receipts = await persist([_history_record()])

    assert receipts == []
    assert _persisted_history(conn)
    assert conn.fetched == []
