"""PC16 predecessor seeding follows the retained attempt body, not a non-raising persist."""

import asyncio

import pytest

from litellm.integrations.aawm_session_history import runtime
from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
    clear_pc16_predecessor_registry,
)
from litellm.integrations.aawm_session_history.writer import (
    _flush_session_history_batch,
)
from tests.test_litellm.integrations.test_pc16_cache_evidence_wire import (
    _attach,
    _body,
    _message,
)


@pytest.fixture(autouse=True)
def _isolated_pc16_registry():
    clear_pc16_predecessor_registry()
    yield
    clear_pc16_predecessor_registry()


def _record(metadata, attempt_id, *, start_time=10, end_time=20):
    return {
        "metadata": metadata,
        "litellm_call_id": attempt_id,
        "start_time": start_time,
        "end_time": end_time,
    }


def _patch_persist(monkeypatch: pytest.MonkeyPatch, persist):
    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.writer._get_persist_session_history_records",
        lambda: persist,
    )


def test_failed_persist_does_not_seed_a_predecessor(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata, evidence = _attach(
        "fix-failure-unflushed",
        body=_body([_message("m0"), _message("m1")]),
        start_time=10,
        end_time=20,
    )
    record = _record(metadata, "fix-failure-unflushed")
    assert evidence["bounded_attempt"]["final_wire"] is True

    async def _fail(_records):
        raise RuntimeError("persist failed")

    _patch_persist(monkeypatch, _fail)
    assert _flush_session_history_batch([record]) is False

    _next_metadata, nxt = _attach(
        "fix-failure-after-failed-flush",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=30,
        end_time=40,
    )
    assert nxt["comparison"]["reason"] == "missing_baseline"
    assert nxt["comparison"]["predecessor_attempt_id"] is None
    del _next_metadata


def test_matching_retained_metadata_seeds_the_predecessor(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata, evidence = _attach(
        "fix-failure-retained",
        body=_body([_message("m0"), _message("m1")]),
        start_time=10,
        end_time=20,
    )
    record = _record(metadata, "fix-failure-retained")

    async def _persist(records):
        incoming = records[0]["metadata"]["pc16_cache_evidence_v1"]
        return {"pc16_retained_evidence": {records[0]["litellm_call_id"]: incoming}}

    _patch_persist(monkeypatch, _persist)
    assert _flush_session_history_batch([record]) is True

    _follow_metadata, follow = _attach(
        "fix-failure-after-retained",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=30,
        end_time=40,
    )
    assert follow["comparison"]["predecessor_attempt_id"] == evidence["attempt_id"]
    assert follow["comparison"]["append_only"] is True
    del _follow_metadata


def test_contradictory_replay_does_not_replace_the_retained_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept_metadata, kept = _attach(
        "fix-failure-kept",
        body=_body([_message("m0"), _message("m1")]),
        start_time=10,
        end_time=20,
    )
    kept_record = _record(kept_metadata, "fix-failure-kept")

    async def _persist_kept(_records):
        return None

    _patch_persist(monkeypatch, _persist_kept)
    assert _flush_session_history_batch([kept_record]) is True

    contradictory_metadata, _contradictory = _attach(
        "fix-failure-kept",
        body=_body([_message("m0"), _message("OTHER")]),
        start_time=10,
        end_time=20,
    )
    contradictory = _record(contradictory_metadata, "fix-failure-kept")

    async def _persist_conflict(_records):
        return {
            "pc16_retained_evidence": {
                "fix-failure-kept": kept_metadata["pc16_cache_evidence_v1"],
            }
        }

    _patch_persist(monkeypatch, _persist_conflict)
    assert _flush_session_history_batch([contradictory]) is True

    _follow_metadata, follow = _attach(
        "fix-failure-after-conflict",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=30,
        end_time=40,
    )
    assert follow["comparison"]["predecessor_attempt_id"] == kept["attempt_id"]
    assert follow["comparison"]["append_only"] is True
    del _follow_metadata


def test_same_process_replay_without_a_retention_report_does_not_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept_metadata, kept = _attach(
        "fix-failure-cached",
        body=_body([_message("m0"), _message("m1")]),
        start_time=10,
        end_time=20,
    )

    async def _persist(_records):
        return None

    _patch_persist(monkeypatch, _persist)
    assert _flush_session_history_batch([_record(kept_metadata, "fix-failure-cached")]) is True

    contradictory_metadata, _contradictory = _attach(
        "fix-failure-cached",
        body=_body([_message("m0"), _message("OTHER")]),
        start_time=10,
        end_time=20,
    )
    assert _flush_session_history_batch([_record(contradictory_metadata, "fix-failure-cached")]) is True

    _follow_metadata, follow = _attach(
        "fix-failure-after-cached-replay",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=30,
        end_time=40,
    )
    assert follow["comparison"]["predecessor_attempt_id"] == kept["attempt_id"]
    assert follow["comparison"]["append_only"] is True
    del _follow_metadata


def test_unseen_contradictory_report_does_not_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    stored_metadata, _stored = _attach(
        "fix-failure-foreign",
        body=_body([_message("m0"), _message("m1")]),
        start_time=10,
        end_time=20,
    )
    incoming_metadata, _incoming = _attach(
        "fix-failure-foreign",
        body=_body([_message("m0"), _message("OTHER")]),
        start_time=10,
        end_time=20,
    )

    async def _persist(_records):
        return {
            "pc16_retained_evidence": {
                "fix-failure-foreign": stored_metadata["pc16_cache_evidence_v1"],
            }
        }

    _patch_persist(monkeypatch, _persist)
    assert _flush_session_history_batch([_record(incoming_metadata, "fix-failure-foreign")]) is True

    _follow_metadata, follow = _attach(
        "fix-failure-after-foreign",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=30,
        end_time=40,
    )
    assert follow["comparison"]["reason"] == "missing_baseline"
    assert follow["comparison"]["predecessor_attempt_id"] is None
    del _follow_metadata


def test_running_event_loop_spool_does_not_seed_or_mark_persisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata, _evidence = _attach(
        "fix-failure-spool",
        body=_body([_message("m0"), _message("m1")]),
        start_time=10,
        end_time=20,
    )
    records = [_record(metadata, "fix-failure-spool")]
    drained_before = runtime._state("_aawm_session_history_shutdown_records_drained")
    inflight_before = runtime._state("_aawm_session_history_worker_inflight_records")
    shutdown_before = runtime._state("_aawm_session_history_shutdown_in_progress")
    runtime._set_state("_aawm_session_history_shutdown_in_progress", True)
    runtime._set_state("_aawm_session_history_worker_inflight_records", records)
    persist_calls = []

    def _spool(*_args, **_kwargs):
        return "spool.jsonl"

    async def _persist(batch):
        persist_calls.append(batch)
        return {"pc16_retained_evidence": {"fix-failure-spool": metadata["pc16_cache_evidence_v1"]}}

    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._spool_session_history_records",
        _spool,
    )
    _patch_persist(monkeypatch, _persist)

    async def _run():
        loop = asyncio.get_running_loop()
        return _flush_session_history_batch(records, loop=loop)

    try:
        assert asyncio.run(_run()) is True
        assert persist_calls == []
        assert runtime._state("_aawm_session_history_shutdown_records_drained") == drained_before
        assert runtime._state("_aawm_session_history_worker_inflight_records") is records
    finally:
        runtime._set_state("_aawm_session_history_shutdown_in_progress", shutdown_before)
        runtime._set_state("_aawm_session_history_worker_inflight_records", inflight_before)

    _follow_metadata, follow = _attach(
        "fix-failure-after-spool",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=30,
        end_time=40,
    )
    assert follow["comparison"]["reason"] == "missing_baseline"
    assert follow["comparison"]["predecessor_attempt_id"] is None
    del _follow_metadata
