"""Focused coverage for the D1-802 native response projection and sealing.

Each case exercises a distinct contract: presence-bearing usage where a
reported zero survives but absent/invalid never fabricate one, closed
allowlisted fields only, first-terminal-wins idempotent sealing across the
native and local terminal outcomes, the synthetic/pre-send non-fabrication
boundary, and non-interference of the projector/sealer with delivery.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest
from starlette.requests import Request

from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_prompt_cache_native as native,
)

_TRANSPORT_MODULE_NAME = "litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_prompt_cache_transport"
_SESSION_ID = "0196c8c1-1111-7ccc-a1a1-000000000001"


@pytest.fixture
def transport_stub(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install a stand-in transport module with a mutable attempt table.

    The real transport module is owned by a sibling worktree and is not
    imported here; the native module only reads ``get_prompt_cache_attempt``
    and ``get_logical_prompt_cache_context`` lazily, so a structural stub is
    sufficient to exercise the sealing contract end to end.
    """

    attempts: dict[int, dict[str, Any]] = {}
    namespace = {
        "version": 1,
        "logical_request_id": "call-logical-1",
        "followup_started_at_utc": "2026-12-06T12:00:00Z",
        "canonical_session_id": _SESSION_ID,
        "environment": "alpha",
        "predecessor": None,
    }
    stub = ModuleType(_TRANSPORT_MODULE_NAME)

    def get_prompt_cache_attempt(request: Request, ordinal: int) -> Any:
        record = attempts.get(ordinal)
        if record is None:
            return None
        return SimpleNamespace(to_safe_mapping=lambda: dict(record))

    def get_logical_prompt_cache_context(request: Request) -> Any:
        return SimpleNamespace(to_namespace_mapping=lambda: dict(namespace))

    stub.get_prompt_cache_attempt = get_prompt_cache_attempt  # type: ignore[attr-defined]
    stub.get_logical_prompt_cache_context = get_logical_prompt_cache_context  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _TRANSPORT_MODULE_NAME, stub)
    from litellm.proxy.pass_through_endpoints import aawm_adapter_runtime

    monkeypatch.setattr(
        aawm_adapter_runtime,
        "codex_prompt_cache_transport",
        stub,
        raising=False,
    )
    return {"attempts": attempts, "namespace": namespace}


def _request() -> Request:
    return Request({"type": "http", "method": "POST", "path": "/x"})


def _context(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "logical_request_id": "call-logical-1",
        "followup_started_at_utc": "2026-12-06T12:00:00Z",
        "environment": "alpha",
        "canonical_session_id": _SESSION_ID,
        "logical_predecessor": None,
        "history_litellm_call_id": "call-row-1",
        "ordinal": 1,
        "retry_parent": None,
        "parent": None,
        "account_label": "acct-a",
        "account_hash": "hash-a",
        "account_fingerprint": "fp-a",
        "prepared_model": "gpt-6.2-sol",
        "model": "gpt-6.2-sol",
        "is_follow_up": False,
        "turn_state": {
            "received": "received",
            "verified": "verified",
            "final_header_present": True,
        },
        "dispatch_state": "dispatched",
        "dispatched_at_utc": "2026-12-06T12:00:01Z",
        "transport_outcome": "response_returned",
        "comparison": None,
    }
    base.update(overrides)
    return base


def _completed_payload(cached: Any = None, *, include_cached: bool = True) -> dict[str, Any]:
    details: dict[str, Any] = {}
    if include_cached:
        details["cached_tokens"] = cached
    return {
        "type": "response.completed",
        "response": {
            "id": "resp_abc123",
            "status": "completed",
            "usage": {
                "input_tokens": 1200,
                "input_tokens_details": details,
            },
        },
    }


def test_projection_keeps_reported_zero_and_never_fabricates_absent_or_invalid() -> None:
    reported_zero = native.project_native_response(
        decoded_payload=_completed_payload(0),
        observed_at_utc="2026-12-06T12:00:02Z",
    )
    assert reported_zero.cached_tokens == native.NativeUsage("reported", 0, native._CACHED_TOKENS_PATH)

    absent = native.project_native_response(
        decoded_payload=_completed_payload(include_cached=False),
        observed_at_utc="2026-12-06T12:00:02Z",
    )
    assert absent.cached_tokens == native.NativeUsage("absent", None, None)

    invalid = native.project_native_response(
        decoded_payload=_completed_payload("many"),
        observed_at_utc="2026-12-06T12:00:02Z",
    )
    assert invalid.cached_tokens == native.NativeUsage("invalid", None, native._CACHED_TOKENS_PATH)

    # A synthetic terminal has no native evidence to project: no time, no ID.
    synthetic = native.project_native_response(
        decoded_payload={"type": "response.completed", "response": {"status": "completed"}},
        observed_at_utc=None,
    )
    assert synthetic.native_terminal_observed_at_utc is None
    assert synthetic.provider_response_id is None
    assert synthetic.cached_tokens == native.NativeUsage("absent", None, None)


def test_projection_exposes_only_allowlisted_request_id_headers() -> None:
    response = SimpleNamespace(
        headers=httpx.Headers(
            {
                "x-request-id": "req_777",
                "x-oai-request-id": "oai_888",
                "authorization": "Bearer secret",
                "set-cookie": "session=secret",
            }
        )
    )
    projection = native.project_native_response(
        upstream_response=response,
        decoded_payload={"id": "resp_1"},
        observed_at_utc="2026-12-06T12:00:02Z",
    )
    assert projection.upstream_request_id == "req_777"
    assert projection.upstream_request_id_source == "x-request-id"
    assert projection.provider_response_id == "resp_1"
    assert "secret" not in repr(projection.to_attempt_fields())


def test_seal_is_idempotent_first_terminal_wins_and_fails_closed_without_session(
    transport_stub: dict[str, Any],
) -> None:
    request = _request()
    transport_stub["attempts"][1] = _context()
    projection = native.project_native_response(
        decoded_payload=_completed_payload(0),
        observed_at_utc="2026-12-06T12:00:02Z",
    )

    first = native.seal_prompt_cache_attempt(
        request=request,
        ordinal=1,
        terminal_outcome="completed",
        projection=projection,
    )
    assert first is not None
    assert first["state"] == "sealed"
    assert first["terminal_outcome"] == "completed"
    assert first["native_terminal_observed_at_utc"] == "2026-12-06T12:00:02Z"
    assert first["cached_tokens"] == {
        "state": "reported",
        "value": 0,
        "source": native._CACHED_TOKENS_PATH,
    }
    assert first["promotion_ticket"] is None
    assert first["dispatched_at_utc"] == "2026-12-06T12:00:01Z"

    # A later terminal path cannot replace the sealed entry or its time.
    again = native.seal_prompt_cache_attempt(
        request=request,
        ordinal=1,
        terminal_outcome="failed",
        projection=native.project_native_response(
            decoded_payload={"error": {"code": "server_error"}},
            observed_at_utc="2026-12-06T12:00:09Z",
        ),
    )
    assert again is first
    assert again["terminal_outcome"] == "completed"
    assert again["native_terminal_observed_at_utc"] == "2026-12-06T12:00:02Z"

    # Without a canonical session the namespace cannot be validated; the
    # sealer fails closed and publishes nothing rather than emitting a
    # record persistence would strip.
    transport_stub["namespace"]["canonical_session_id"] = None
    request2 = _request()
    assert native.seal_prompt_cache_attempt(request=request2, ordinal=1, terminal_outcome="completed") is None
    metadata: dict[str, Any] = {}
    native.publish_prompt_cache_attempts(
        request=request2,
        metadata=metadata,
        litellm_call_id="call-row-1",
    )
    assert metadata == {}


@pytest.mark.parametrize(
    ("dispatch_state", "dispatched_at", "caller_outcome", "expected_outcome"),
    [
        ("dispatched", "2026-12-06T12:00:01Z", "completed", "completed"),
        ("dispatched", "2026-12-06T12:00:01Z", "incomplete", "incomplete"),
        ("dispatched", "2026-12-06T12:00:01Z", "cancelled", "cancelled"),
        ("dispatched", "2026-12-06T12:00:01Z", "disconnected", "disconnected"),
        ("dispatched", "2026-12-06T12:00:01Z", "dispatch_exception", "dispatch_exception"),
        ("dispatched", "not-a-timestamp", "failed", None),
        ("pre_send_aborted", None, "failed", "pre_send_aborted"),
        ("synthetic", None, "synthetic", "synthetic"),
    ],
    ids=[
        "completed",
        "incomplete",
        "cancelled",
        "disconnected",
        "dispatch-exception",
        "malformed-dispatch-time-fails-closed",
        "pre-send-aborted-override",
        "synthetic",
    ],
    scope="module",
)
def test_seal_maps_each_native_and_delivery_outcome(
    transport_stub: dict[str, Any],
    dispatch_state: str,
    dispatched_at: Any,
    caller_outcome: str,
    expected_outcome: str,
) -> None:
    request = _request()
    transport_stub["attempts"][1] = _context(dispatch_state=dispatch_state, dispatched_at_utc=dispatched_at)
    entry = native.seal_prompt_cache_attempt(request=request, ordinal=1, terminal_outcome=caller_outcome)
    if expected_outcome is None:
        assert entry is None
        return
    assert entry is not None
    assert entry["terminal_outcome"] == expected_outcome
    assert entry["dispatched_at_utc"] == dispatched_at
    assert entry["native_terminal_observed_at_utc"] is None

    # Same evidence re-sealed after delivery must not move the native time.
    assert (
        native.seal_prompt_cache_attempt(request=request, ordinal=1, terminal_outcome="completed", projection=None)
        is entry
    )


@pytest.mark.parametrize(
    "dispatched_at",
    [None, "2026-12-06T12:00:01Z"],
)
def test_synthetic_and_pre_send_attempts_never_carry_native_evidence_or_dispatch_time(
    transport_stub: dict[str, Any],
    dispatched_at: Any,
) -> None:
    request = _request()
    transport_stub["attempts"][1] = _context(
        dispatch_state="synthetic",
        dispatched_at_utc=dispatched_at,
    )
    entry = native.seal_prompt_cache_attempt(
        request=request,
        ordinal=1,
        terminal_outcome="synthetic",
        # A stray projection must not attach to a never-dispatched attempt.
        projection=native.project_native_response(
            decoded_payload=_completed_payload(7),
            observed_at_utc="2026-12-06T12:00:02Z",
        ),
    )
    assert entry is not None
    assert entry["native_terminal_observed_at_utc"] is None
    assert entry["upstream_request_id"] is None
    assert entry["dispatched_at_utc"] is None


def test_pending_header_and_body_evidence_merge_at_seal_and_publish_closed_envelope(
    transport_stub: dict[str, Any],
) -> None:
    request = _request()
    transport_stub["attempts"][1] = _context(
        retry_parent={"litellm_call_id": "call-row-0", "ordinal": 1},
        is_follow_up=True,
    )

    # Buffered/precommit owners capture body evidence before any discard or
    # output-policy rewrite; the post-send seam captures the request ID.
    native.record_native_response_body(
        request,
        decoded_payload={
            "id": "resp_9",
            "status": "completed",
            "usage": {"input_tokens": 50, "input_tokens_details": {"cached_tokens": 0}},
        },
        ordinal=1,
        observed_at_utc="2026-12-06T12:00:02Z",
    )
    native.record_native_response_headers(
        request,
        response=SimpleNamespace(headers=httpx.Headers({"x-request-id": "req_1", "authorization": "Bearer sekrit"})),
        ordinal=1,
    )
    entry = native.seal_prompt_cache_attempt(request=request, ordinal=1, terminal_outcome="completed")
    assert entry is not None
    assert entry["upstream_request_id"] == "req_1"
    assert entry["upstream_request_id_source"] == "x-request-id"
    assert entry["provider_response_id"] == "resp_9"
    assert entry["input_tokens"] == {
        "state": "reported",
        "value": 50,
        "source": native._INPUT_TOKENS_PATH,
    }
    assert entry["cached_tokens"]["value"] == 0
    assert entry["native_terminal_observed_at_utc"] == "2026-12-06T12:00:02Z"
    assert entry["retry_parent"] == {"litellm_call_id": "call-row-0", "ordinal": 1}
    assert entry["is_follow_up"] is True

    # Closed attempt fields only, plus the process-local seal mark.
    # Durable validation strips that mark before JSON or the database.
    assert set(entry) - {"_pc16_attempt_token"} == {
        "ordinal",
        "litellm_call_id",
        "retry_parent",
        "state",
        "terminal_outcome",
        "followup_started_at_utc",
        "dispatched_at_utc",
        "account_label",
        "account_hash",
        "model",
        "is_follow_up",
        "turn_state_stages",
        "upstream_request_id",
        "upstream_request_id_source",
        "provider_response_id",
        "native_terminal_observed_at_utc",
        "input_tokens",
        "cached_tokens",
        "provider_diagnostic",
        "comparison",
        "promotion_ticket",
    }
    assert "sekrit" not in repr(entry)

    metadata: dict[str, Any] = {}
    native.publish_prompt_cache_attempts(
        request=request,
        metadata=metadata,
        litellm_call_id="call-row-1",
    )
    namespace = metadata["codex_prompt_cache_v1"]
    assert set(namespace) == {
        "version",
        "logical_request_id",
        "followup_started_at_utc",
        "canonical_session_id",
        "environment",
        "predecessor",
        "attempts",
    }
    assert namespace["attempts"] == {"1": entry}
    assert namespace["canonical_session_id"] == _SESSION_ID

    # Pending evidence was consumed at seal: a second seal is a no-op and a
    # later body observation cannot attach to the sealed entry.
    native.record_native_response_body(
        request,
        decoded_payload={"id": "resp_late", "usage": {"input_tokens_details": {"cached_tokens": 99}}},
        ordinal=1,
    )
    assert native.seal_prompt_cache_attempt(request=request, ordinal=1, terminal_outcome="failed") is entry
    assert native.take_native_response_projection(request=request, ordinal=1) is None


def test_publish_keeps_only_attempts_owned_by_the_current_history_row(
    transport_stub: dict[str, Any],
) -> None:
    request = _request()
    transport_stub["attempts"][1] = _context()
    transport_stub["attempts"][2] = _context(
        history_litellm_call_id="call-row-2",
        ordinal=2,
    )
    assert (
        native.seal_prompt_cache_attempt(
            request=request,
            ordinal=1,
            terminal_outcome="completed",
        )
        is not None
    )
    second = native.seal_prompt_cache_attempt(
        request=request,
        ordinal=2,
        terminal_outcome="completed",
    )
    assert second is not None

    metadata: dict[str, Any] = {}
    native.publish_prompt_cache_attempts(
        request=request,
        metadata=metadata,
        litellm_call_id="call-row-2",
    )

    assert metadata["codex_prompt_cache_v1"]["attempts"] == {"2": second}


def test_diagnostic_emits_only_the_shared_closed_vocabulary() -> None:
    def diagnostic(error: dict[str, Any]) -> Any:
        return native.project_native_response(
            decoded_payload={"type": "response.failed", "response": {"error": error}},
        ).provider_diagnostic

    assert diagnostic({"code": "rate_limit_exceeded"}) == "rate_limit_exceeded"
    assert diagnostic({"code": "server_error"}) == "server_error"
    assert diagnostic({"code": "context_length_exceeded"}) == "context_length_exceeded"
    # Unknown or free-text native codes never reach the open vocabulary.
    assert diagnostic({"code": "something_new"}) is None
    assert diagnostic({"message": "Rate limit reached for org_123"}) is None


def test_wire_trace_captures_native_terminal_once_before_rewrite(
    monkeypatch: pytest.MonkeyPatch, transport_stub: dict[str, Any]
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        openai_responses_wire as wire,
    )

    request = _request()
    transport_stub["attempts"][1] = _context()
    request.state.aawm_openai_send_ledger_ordinal = 1
    trace = wire.OpenAIResponsesWireTrace()
    wire.bind_openai_responses_wire_trace_to_request(request, trace)

    # A synthetic/local terminal must not manufacture native evidence.
    trace.observe_native_response(decoded_payload=None, upstream_response=None)
    assert trace._native_response_observed_at_utc is None

    trace.observe_native_response(
        decoded_payload=_completed_payload(0),
        upstream_response=SimpleNamespace(headers=httpx.Headers({"x-oai-request-id": "oai_7"})),
    )
    first_time = trace._native_response_observed_at_utc
    assert first_time is not None
    assert trace._native_response_projection.upstream_request_id == "oai_7"
    assert trace._native_response_projection.cached_tokens.value == 0

    # A second recognition (e.g. [DONE] or a re-emitted terminal) cannot
    # replace the first observation.
    trace.observe_native_response(
        decoded_payload=_completed_payload(42),
        upstream_response=SimpleNamespace(headers=httpx.Headers()),
    )
    assert trace._native_response_observed_at_utc is first_time
    assert trace._native_response_projection.cached_tokens.value == 0
    assert trace._native_response_projection.upstream_request_id == "oai_7"


@pytest.mark.asyncio
async def test_wire_disposition_seals_before_terminal_metadata_publication(
    transport_stub: dict[str, Any],
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        openai_responses_wire as wire,
    )

    request = _request()
    transport_stub["attempts"][1] = _context()
    request.state.aawm_openai_send_ledger_ordinal = 1
    trace = wire.OpenAIResponsesWireTrace()
    wire.bind_openai_responses_wire_trace_to_request(request, trace)
    trace.observe_native_response(decoded_payload=_completed_payload(0))
    metadata: dict[str, Any] = {}

    async def publish_after_seal(disposition: Any, *_: Any) -> None:
        native.publish_prompt_cache_attempts(
            request=request,
            metadata=metadata,
            litellm_call_id="call-row-1",
        )

    await trace._finalize_disposition(
        wire.OpenAIResponsesWireDisposition.COMPLETED,
        publish_after_seal,
    )

    attempt = metadata["codex_prompt_cache_v1"]["attempts"]["1"]
    assert attempt["terminal_outcome"] == "completed"
    assert attempt["provider_response_id"] == "resp_abc123"
    assert attempt["cached_tokens"]["value"] == 0


def test_seal_survives_a_faulting_projector_without_failing_delivery(
    transport_stub: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request()
    transport_stub["attempts"][1] = _context()

    def _boom(**_: Any) -> Any:
        raise RuntimeError("projector fault")

    monkeypatch.setattr(native, "project_native_response", _boom)
    # Body capture is non-raising; a projector fault degrades to no evidence.
    native.record_native_response_body(request, decoded_payload=_completed_payload(3), ordinal=1)
    entry = native.seal_prompt_cache_attempt(request=request, ordinal=1, terminal_outcome="completed")
    assert entry is not None
    assert entry["native_terminal_observed_at_utc"] is None
    assert entry["cached_tokens"]["state"] == "absent"


def test_seal_survives_a_faulting_transport_accessor(
    transport_stub: dict[str, Any],
) -> None:
    request = _request()
    transport_stub["attempts"][1] = _context()
    stub = sys.modules[_TRANSPORT_MODULE_NAME]

    def faulty(request: Request, ordinal: int) -> Any:
        raise RuntimeError("transport accessor fault")

    stub.get_prompt_cache_attempt = faulty  # type: ignore[attr-defined]
    assert native.seal_prompt_cache_attempt(request=request, ordinal=1, terminal_outcome="completed") is None
    metadata: dict[str, Any] = {}
    native.publish_prompt_cache_attempts(
        request=request,
        metadata=metadata,
        litellm_call_id="call-row-1",
    )
    assert metadata == {}
