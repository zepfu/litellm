"""Muse send receipts, attempt clocks, and native cache counts."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import Request

from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    _PC16_SEND_TOKEN,
    _side_channel,
    normalize_pc16_native_counts,
)
from litellm.proxy.pass_through_endpoints import muse_code_gateway
from litellm.types.utils import Usage


def _request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/responses",
            "raw_path": b"/responses",
            "query_string": b"",
            "headers": [
                (name.lower().encode("latin-1"), value.encode("latin-1"))
                for name, value in headers.items()
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )


def _native_request() -> Request:
    return _request(
        {
            "content-type": "application/json",
            "user-agent": "muse-build/1.4.25",
            "x-client-id": "tbh:exec",
            "x-tbh-session-id": "11111111-1111-1111-1111-111111111111",
            "authorization": "Bearer muse-client-secret",
        }
    )


@pytest.mark.asyncio
async def test_send_upstream_stamps_production_receipt_without_touching_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[httpx.Request] = []

    async def _fake_send(self: httpx.AsyncClient, request: httpx.Request, *args: Any, **kwargs: Any):
        del self, args, kwargs
        assert additional["pc16_provider_send"]["_token"] is _PC16_SEND_TOKEN
        sent.append(request)
        return httpx.Response(200, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send)
    monkeypatch.setattr(muse_code_gateway, "load_muse_code_server_bearer", lambda: None)
    envelope = {
        "messages": [{"role": "user", "content": "envelope-not-sent"}],
        "tools": [{"name": "not-sent"}],
        "prompt_cache_key": "envelope-cache-key",
    }
    additional: dict[str, Any] = {"complete_input_dict": envelope}
    logging_obj = SimpleNamespace(model_call_details={"additional_args": additional})
    secret = "secret-muse-body"
    cache_key = "tbh:main:secret-cache-key"
    body = {
        "model": "muse-spark-1.3-contributor",
        "input": [{"role": "user", "content": secret}],
        "tools": [{"type": "function", "name": "bash", "description": "secret-tool"}],
        "prompt_cache_key": cache_key,
    }

    client, response = await muse_code_gateway._send_upstream(
        request=_native_request(),
        upstream_url="https://api.meta.ai/v1/responses",
        request_body=json.dumps(body).encode("utf-8"),
        logging_obj=logging_obj,
    )
    await response.aclose()
    await client.aclose()

    assert len(sent) == 1
    assert additional["complete_input_dict"] is envelope
    assert envelope["messages"][0]["content"] == "envelope-not-sent"
    receipt = additional["pc16_provider_send"]
    assert receipt["_token"] is _PC16_SEND_TOKEN
    assert receipt["upstream_sent"] is True
    assert receipt["message_fingerprint"]
    rendered = json.dumps({key: value for key, value in receipt.items() if key != "_token"})
    assert secret not in rendered
    assert "secret-tool" not in rendered
    assert cache_key not in rendered
    assert "authorization" not in rendered
    assert "Bearer" not in rendered

    bare_client, bare_response = await muse_code_gateway._send_upstream(
        request=_native_request(),
        upstream_url="https://api.meta.ai/v1/responses",
        request_body=json.dumps(body).encode("utf-8"),
    )
    await bare_response.aclose()
    await bare_client.aclose()
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_native_recorder_keeps_attempt_clocks_and_nested_cached_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.aawm_agent_identity import _enqueue_session_history_record

    queued: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    del _enqueue_session_history_record
    completed = {
        "type": "response.completed",
        "response": {
            "id": "resp_muse_pc16",
            "status": "completed",
            "model": "muse-spark-1.3-contributor",
            "usage": {
                "input_tokens": 500,
                "input_tokens_details": {"cached_tokens": 120},
                "output_tokens": 8,
                "total_tokens": 508,
            },
        },
    }
    sse = (
        b"event: response.completed\ndata: "
        + json.dumps(completed, separators=(",", ":")).encode()
        + b"\n\ndata: [DONE]\n\n"
    )
    observer = muse_code_gateway._NativeMuseUsageObserver()
    observer.feed(sse)
    terminal = observer.finish()
    assert terminal is not None
    assert terminal["usage"]["prompt_tokens_details"]["cached_tokens"] == 120
    started = datetime(2026, 12, 16, 1, 2, 3, tzinfo=UTC)
    finished = datetime(2026, 12, 16, 1, 2, 9, tzinfo=UTC)

    await muse_code_gateway._record_native_muse_session_history_success(
        request=_native_request(),
        request_payload={"model": "muse-spark-1.3-contributor"},
        terminal=terminal,
        upstream_request_id=None,
        start_time=started,
        end_time=finished,
    )

    assert len(queued) == 1
    record = queued[0]
    assert record["provider"] == "muse_code"
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    attempt_id = "muse_code:response:resp_muse_pc16"
    assert evidence["attempt_id"] == attempt_id
    assert evidence["resolved_provider"] == "muse_code"
    assert evidence["started_at"] == pytest.approx(started.timestamp())
    assert evidence["completed_at"] == pytest.approx(finished.timestamp())
    assert evidence["cached_read"]["count"] == 120
    assert evidence["cached_read"]["state"] == "positive"
    assert evidence["input"]["count"] == 500
    attempt = evidence["attempts"][attempt_id]
    assert attempt["started_at"] == evidence["started_at"]
    assert attempt["completed_at"] == evidence["completed_at"]
    assert attempt["cached_read"]["count"] == 120
    assert "pc16_provider_send" not in record["metadata"]


def test_nested_cached_counts_survive_and_defaults_stay_unmeasured() -> None:
    nested = normalize_pc16_native_counts(
        {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 120}}
    )
    wrapped = normalize_pc16_native_counts(
        {
            "prompt_tokens": 500,
            "prompt_tokens_details": {"cached_tokens": {"cached_tokens": 120}},
        }
    )
    cohere = normalize_pc16_native_counts(
        {"prompt_tokens": 300, "prompt_tokens_details": {"cached_tokens": 44}}
    )
    stored_zero = normalize_pc16_native_counts(
        {"prompt_tokens": 8, "prompt_tokens_details": {"cached_tokens": 0}}
    )
    top_level_zero = normalize_pc16_native_counts({"prompt_tokens": 8, "cached_tokens": 0})
    explicit_zero = normalize_pc16_native_counts(
        {
            "prompt_tokens": 8,
            "prompt_tokens_details": {
                "cached_tokens": 0,
                "cached_tokens_field_present": True,
            },
        }
    )
    missing = normalize_pc16_native_counts({"prompt_tokens": 12, "completion_tokens": 1})
    absent = normalize_pc16_native_counts(
        {"prompt_tokens": 12, "prompt_tokens_details": {"audio_tokens": 0}}
    )

    assert nested["cached_read"]["count"] == 120
    assert nested["cached_read"]["state"] == "positive"
    assert nested["input"]["count"] == 500
    assert wrapped["cached_read"]["count"] == 120
    assert wrapped["input"]["count"] == 500
    assert cohere["cached_read"]["count"] == 44
    assert cohere["cached_read"]["state"] == "positive"
    assert cohere["input"]["count"] == 300
    assert stored_zero["cached_read"]["state"] == "unknown"
    assert stored_zero["cached_read"]["count"] is None
    assert stored_zero["cached_read"]["state"] != "explicit_zero"
    assert top_level_zero["cached_read"]["state"] == "unknown"
    assert explicit_zero["cached_read"]["state"] == "explicit_zero"
    assert explicit_zero["cached_read"]["count"] == 0
    assert missing["cached_read"]["state"] == "missing"
    assert missing["cached_read"]["count"] is None
    assert absent["cached_read"]["count"] is None
    assert absent["input"]["count"] == 12


def test_real_usage_instance_keeps_written_cache_counts_and_prompt_total() -> None:
    written = Usage(
        prompt_tokens=500,
        completion_tokens=10,
        total_tokens=510,
        cache_read_input_tokens=120,
        cache_creation_input_tokens=30,
    )
    plain = {
        "prompt_tokens": 500,
        "completion_tokens": 10,
        "total_tokens": 510,
        "cache_read_input_tokens": 120,
        "cache_creation_input_tokens": 30,
    }
    untouched = Usage(prompt_tokens=11, completion_tokens=1, total_tokens=12)

    for usage in (written, plain):
        counted = normalize_pc16_native_counts(usage)
        assert counted["cached_read"]["count"] == 120
        assert counted["cached_read"]["state"] == "positive"
        assert counted["cache_write"]["count"] == 30
        assert counted["cache_write"]["state"] == "cache_creation"
        assert counted["input"]["count"] == 500
    default = normalize_pc16_native_counts(untouched)
    assert default["cached_read"]["state"] == "unknown"
    assert default["cached_read"]["count"] is None
    assert default["cache_write"]["count"] is None
    assert default["input"]["count"] == 11


def test_spend_log_backfill_does_not_invent_or_rewrite_pc16_evidence() -> None:
    from litellm.integrations.aawm_agent_identity import (
        _build_session_history_record_from_spend_log_row,
    )

    stored_attempts = {
        "attempt-spend": {
            "attempt_id": "attempt-spend",
            "cached_read": {"count": 7, "state": "positive"},
            "started_at": 10,
        }
    }
    stored = {
        "schema_version": 1,
        "attempt_id": "attempt-spend",
        "attempts": stored_attempts,
        "cached_read": {"count": 7, "state": "positive"},
    }
    base = {
        "request_id": "spend-pc16",
        "model": "gpt-6-luna",
        "custom_llm_provider": "openai",
        "call_type": "completion",
        "session_id": "spend-session",
        "prompt_tokens": 12,
        "completion_tokens": 1,
        "total_tokens": 13,
        "startTime": "2026-12-16T00:00:00Z",
        "endTime": "2026-12-16T00:00:01Z",
    }
    bare = _build_session_history_record_from_spend_log_row(dict(base))
    assert bare is not None
    assert "pc16_cache_evidence_v1" not in bare["metadata"]
    assert bare["metadata"].get("cached_read") is None

    kept = _build_session_history_record_from_spend_log_row(
        {**base, "metadata": {"pc16_cache_evidence_v1": stored}}
    )
    assert kept is not None
    evidence = kept["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["attempts"] == stored_attempts
    assert evidence["cached_read"]["count"] == 7
    assert evidence["attempt_id"] == "attempt-spend"


def test_side_channel_requires_explicit_marker_not_missing_usage() -> None:
    assert _side_channel({"prompt_tokens": 0}, {"cached_read": {"count": 0}}) is False
    assert _side_channel(None, {"input": {"count": None, "state": "missing"}}) is False
    assert _side_channel({"grok_side_channel": False}, {"cached_tokens": 0}) is False
    assert _side_channel({"grok_side_channel": True}, {"cached_read": {"count": 0}}) is True
    assert (
        _side_channel(
            {"grok_prompt_cache_v1": {"side_channel": True}},
            {"cached_read": {"count": None}},
        )
        is True
    )
