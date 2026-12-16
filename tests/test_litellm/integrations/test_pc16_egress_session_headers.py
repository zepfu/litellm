"""Egress session-header digests come from the prepared request, not ingress."""

import json
from types import SimpleNamespace

from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    _PC16_PROVIDER_SEND,
    _shipped_comparison,
    note_pc16_provider_send,
)
from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
    bound_pc16_request,
    build_pc16_comparison,
    digest_pc16_text,
    lookup_pc16_registered_predecessor,
)

_BODY = {"model": "gpt-6-luna", "messages": [{"role": "user", "content": "m0"}]}
_SECRETS = (
    "egress-session",
    "egress-conv",
    "ingress-session",
    "ingress-conv",
    "secret-token",
    "raw-cookie",
    "other-secret",
    "envelope-not-sent",
    "should-not-matter",
)


def _header_digest(headers: dict[str, str]) -> str:
    digest = bound_pc16_request(
        {"attempt_id": "expected-headers", "session_headers": headers}
    )["session_headers_digest"]
    assert isinstance(digest, str)
    return digest


def _ship(prepared_headers: dict[str, str], ingress_headers: dict[str, str]):
    envelope = {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "envelope-not-sent"}],
    }
    additional = {"complete_input_dict": envelope}
    logging = SimpleNamespace(model_call_details={"additional_args": additional})
    note_pc16_provider_send(
        logging,
        SimpleNamespace(content=json.dumps(_BODY).encode("utf-8"), headers=prepared_headers),
    )
    kwargs = {
        "user_api_key_dict": SimpleNamespace(api_key_hash="principal-hash"),
        "additional_args": additional,
        "headers": ingress_headers,
        "litellm_params": {"metadata": {"session_id": "pc16-header-session"}},
    }
    identity = {
        "attempt_id": "header-attempt",
        "terminal_outcome": "completed",
        "dispatch_kind": "primary",
        "resolved_provider": "openai",
        "wire_model": "gpt-6-luna",
        "environment": "alpha",
    }
    comparison, stored, _dispatch = _shipped_comparison(
        build=build_pc16_comparison,
        bound=bound_pc16_request,
        digest=digest_pc16_text,
        lookup=lookup_pc16_registered_predecessor,
        identity=identity,
        metadata={"session_id": "pc16-header-session"},
        kwargs=kwargs,
    )
    return envelope, additional, comparison, stored


def test_outbound_session_header_digest_follows_the_prepared_request() -> None:
    envelope, additional, _comparison, stored = _ship(
        {
            "Authorization": "Bearer secret-token",
            "Cookie": "sid=raw-cookie",
            "content-type": "application/json",
            "x-request-id": "should-not-matter",
            "X-Session-Id": "egress-session",
            "x-grok-conv-id": "egress-conv",
        },
        {
            "authorization": "Bearer other-secret",
            "cookie": "other=cookie",
            "content-type": "text/plain",
            "x-session-id": "ingress-session",
            "x-grok-conv-id": "ingress-conv",
        },
    )
    receipt = {
        key: value
        for key, value in additional[_PC16_PROVIDER_SEND].items()
        if key != "_token"
    }
    rendered_receipt = json.dumps(receipt)
    egress = _header_digest(
        {"x-grok-conv-id": "egress-conv", "x-session-id": "egress-session"}
    )
    ingress = _header_digest(
        {"x-grok-conv-id": "ingress-conv", "x-session-id": "ingress-session"}
    )

    assert additional["complete_input_dict"] is envelope
    assert "session_headers" not in receipt
    assert receipt["session_headers_digest"] == egress
    for secret in _SECRETS:
        assert secret not in rendered_receipt
    assert stored["session_headers_digest"] == egress
    assert stored["ingress_session_headers_digest"] == ingress
    assert stored["session_headers_digest"] != stored["ingress_session_headers_digest"]
    assert "session_headers" not in stored
    rendered = json.dumps(stored)
    for secret in _SECRETS:
        assert secret not in rendered

    predecessor = {
        "attempt_id": "prior-headers",
        "message_fingerprint": stored["message_fingerprint"],
        "session_headers_digest": ingress,
    }
    changed = build_pc16_comparison(current=stored, predecessor=predecessor)
    predecessor["session_headers_digest"] = egress
    unchanged = build_pc16_comparison(current=stored, predecessor=predecessor)
    assert changed["fields"]["session_headers"] == "changed"
    assert unchanged["fields"]["session_headers"] == "equal"


def test_ingress_session_headers_do_not_fill_a_missing_egress_digest() -> None:
    _envelope, _additional, _comparison, stored = _ship(
        {"Authorization": "Bearer secret-token", "content-type": "application/json"},
        {"x-session-id": "ingress-session", "cookie": "other=cookie"},
    )
    ingress = _header_digest({"x-session-id": "ingress-session"})

    assert stored.get("session_headers_digest") is None
    assert stored["ingress_session_headers_digest"] == ingress
    predecessor = {
        "attempt_id": "prior-ingress",
        "message_fingerprint": stored["message_fingerprint"],
        "session_headers_digest": ingress,
    }
    comparison = build_pc16_comparison(current=stored, predecessor=predecessor)
    assert comparison["fields"]["session_headers"] == "removed"
