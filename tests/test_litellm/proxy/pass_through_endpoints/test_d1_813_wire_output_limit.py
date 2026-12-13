"""D1-813: wire acceptance of response.completed + incomplete shape.

The Chat adapter emits ``event: response.completed`` with
``response.status: "incomplete"`` and ``incomplete_details`` when the
upstream finish reason is ``max_output_tokens``.  The wire parser must
accept this exact shape as a valid INCOMPLETE terminal rather than
rejecting it as malformed.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest

from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
    OpenAIResponsesWireDisposition,
    _parse_sse_block,
    _terminal_disposition,
    _rewrite_event_line,
    _synthetic_terminal,
)


# --- Exact deployed fixture shape ---

_D1_813_DEPLOYED_WIRE = json.dumps({
    "type": "response.completed",
    "response": {
        "id": "resp_d1_813_max_tokens_test",
        "object": "response",
        "created_at": 1734096000,
        "status": "incomplete",
        "model": "qwen4-max",
        "output": [
            {
                "type": "message",
                "id": "msg_test",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Partial response before output limit",
                        "annotations": [],
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 50,
            "output_tokens": 8,
            "total_tokens": 58,
        },
        "incomplete_details": {
            "reason": "max_output_tokens",
        },
    },
})


def _d1_813_sse_block() -> bytes:
    return f"event: response.completed\ndata: {_D1_813_DEPLOYED_WIRE}\n\n".encode("utf-8")


# ---------------------------------------------------------------------------
# _terminal_disposition
# ---------------------------------------------------------------------------

def test_terminal_disposition_accepts_completed_with_incomplete_status() -> None:
    """response.completed + incomplete status is a valid INCOMPLETE terminal."""
    payload = json.loads(_D1_813_DEPLOYED_WIRE)
    result = _terminal_disposition("response.completed", payload)
    assert result is OpenAIResponsesWireDisposition.INCOMPLETE


def test_terminal_disposition_completed_with_completed_stays_completed() -> None:
    """response.completed + completed status still maps to COMPLETED."""
    payload = {
        "type": "response.completed",
        "response": {"status": "completed"},
    }
    assert _terminal_disposition("response.completed", payload) is OpenAIResponsesWireDisposition.COMPLETED


def test_terminal_disposition_incomplete_with_incomplete_stays_incomplete() -> None:
    """response.incomplete + incomplete status is still INCOMPLETE."""
    payload = {
        "type": "response.incomplete",
        "response": {"status": "incomplete"},
    }
    assert _terminal_disposition("response.incomplete", payload) is OpenAIResponsesWireDisposition.INCOMPLETE


def test_terminal_disposition_failed_with_incomplete_returns_none() -> None:
    """response.failed + incomplete status is NOT a valid terminal."""
    payload = {
        "type": "response.failed",
        "response": {"status": "incomplete"},
    }
    assert _terminal_disposition("response.failed", payload) is None


def test_terminal_disposition_no_payload_returns_none() -> None:
    assert _terminal_disposition("response.completed", None) is None


# ---------------------------------------------------------------------------
# _parse_sse_block
# ---------------------------------------------------------------------------

def test_parse_d1_813_block_is_not_malformed() -> None:
    """The D1-813 deployed shape parses without malformed flag."""
    block = _d1_813_sse_block()
    event_type, payload, saw_done, malformed = _parse_sse_block(block)
    assert not malformed, f"Expected not malformed, got malformed=True"
    assert event_type == "response.completed"
    assert payload is not None
    assert payload["response"]["status"] == "incomplete"


def test_parse_d1_813_block_produces_valid_payload_with_identity() -> None:
    """The parsed payload preserves the response ID, usage, and incomplete_details."""
    block = _d1_813_sse_block()
    _event_type, payload, _saw_done, _malformed = _parse_sse_block(block)
    assert payload is not None
    response = payload["response"]
    assert response["id"] == "resp_d1_813_max_tokens_test"
    assert response["usage"]["output_tokens"] == 8
    assert response["incomplete_details"]["reason"] == "max_output_tokens"


def test_normal_completed_still_parses_clean() -> None:
    """A normal response.completed with completed status is not malformed."""
    block = (
        b'event: response.completed\n'
        b'data: {"type":"response.completed","response":{"id":"r","status":"completed"}}\n'
        b'\n'
    )
    _et, _p, _sd, malformed = _parse_sse_block(block)
    assert not malformed


def test_failed_still_parses_clean() -> None:
    """response.failed with failed status is not malformed."""
    block = (
        b'event: response.failed\n'
        b'data: {"type":"response.failed","response":{"id":"r","status":"failed"}}\n'
        b'\n'
    )
    _et, _p, _sd, malformed = _parse_sse_block(block)
    assert not malformed


def test_corrupt_json_is_malformed() -> None:
    block = (
        b'event: response.completed\n'
        b'data: {not valid json\n'
        b'\n'
    )
    _et, _p, _sd, malformed = _parse_sse_block(block)
    assert malformed


# ---------------------------------------------------------------------------
# _rewrite_event_line
# ---------------------------------------------------------------------------

def test_rewrite_event_line_preserves_data_payload() -> None:
    block = _d1_813_sse_block()
    rewritten = _rewrite_event_line(block, to_event="response.incomplete")
    # The event line must change
    assert b"event: response.incomplete" in rewritten
    assert b"event: response.completed" not in rewritten
    # The data payload must be preserved byte-for-byte (just the event line changes)
    data_part = block[block.find(b"data:"):]
    rewritten_data = rewritten[rewritten.find(b"data:"):]
    assert data_part == rewritten_data, "Data payload must be preserved exactly"


def test_rewrite_event_line_idempotent() -> None:
    block = _d1_813_sse_block()
    once = _rewrite_event_line(block, to_event="response.incomplete")
    twice = _rewrite_event_line(once, to_event="response.incomplete")
    assert once == twice


# ---------------------------------------------------------------------------
# _synthetic_terminal is unchanged and must not apply to D1-813
# ---------------------------------------------------------------------------

def test_synthetic_terminal_does_not_carry_original_payload() -> None:
    """A synthetic terminal is a generic event, not the provider response."""
    result = _synthetic_terminal(
        disposition=OpenAIResponsesWireDisposition.INCOMPLETE,
        model="test-model",
        reason="test_reason",
    )
    decoded = result.decode("utf-8")
    assert "event: response.incomplete" in decoded
    assert "test_reason" in decoded
    # Must not carry a real response ID
    assert "resp_d1_813" not in decoded


# ---------------------------------------------------------------------------
# Round-trip: parse + classify the D1-813 shape
# ---------------------------------------------------------------------------

def test_d1_813_full_round_trip() -> None:
    """Parse the fixture, classify, and assert the wire-accepted outcome."""
    block = _d1_813_sse_block()
    event_type, payload, saw_done, malformed = _parse_sse_block(block)
    assert not malformed
    assert not saw_done
    assert payload is not None

    disposition = _terminal_disposition(event_type, payload)
    assert disposition is OpenAIResponsesWireDisposition.INCOMPLETE

    # The coordinator rewrites the event line and emits the bytes
    # directly.  The rewritten block is intentionally type-mismatched
    # (event: response.incomplete vs data: {"type": "response.completed"})
    # so _parse_sse_block would flag it; the coordinator does not
    # re-parse the rewritten block.  Verify the rewrite at the byte
    # level instead.
    rewritten = _rewrite_event_line(block, to_event="response.incomplete")
    assert b"event: response.incomplete" in rewritten
    # Data payload preserved byte-for-byte
    data_start = block.find(b"data:")
    rewritten_data_start = rewritten.find(b"data:")
    assert block[data_start:] == rewritten[rewritten_data_start:]
    assert b"max_output_tokens" in rewritten
    assert b"resp_d1_813_max_tokens_test" in rewritten
