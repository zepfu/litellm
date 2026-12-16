"""PC16 principal threading, sticky-conflict seeding, and removed-field persistence."""

import sys
import types
from datetime import datetime
from typing import Optional

import pytest
from pydantic import ValidationError

from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    _authenticated_principal,
    build_pc16_attempt_evidence,
    build_pc16_attempt_identity,
)
from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
    build_pc16_comparison,
)
from litellm.integrations.aawm_session_history.sql import merge_pc16_cache_evidence
from litellm.integrations.aawm_session_history.writer import (
    _pc16_records_for_durable_acceptance,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    HttpPassThroughEndpointHelpers,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    PassthroughStandardLoggingPayload,
)


class _Request:
    def __init__(self, headers=None, *, unverified: bool = False):
        self.headers = headers or {}
        self.method = "POST"
        self.url = "http://localhost:4000/v1/chat/completions"
        self.state = types.SimpleNamespace(
            aawm_prompt_cache_auth_unverified=unverified
        )


def _logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="gpt-6-luna",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="pc16-fix-scope-call",
        function_id="pc16-fix-scope",
    )


def _attempt(attempt_id, *, messages, tools_digest, cache_key_digest):
    return {
        "attempt_id": attempt_id,
        "accepted": True,
        "dispatch_kind": "primary",
        "terminal_outcome": "completed",
        "provider": "openai",
        "model": "gpt-6-luna",
        "principal_digest": "principal-a",
        "account_scope_digest": "account-a",
        "environment": "dev",
        "session_digest": "session-a",
        "instruction_digest": "instructions-a",
        "tools_digest": tools_digest,
        "cache_key_digest": cache_key_digest,
        "session_headers_digest": "headers-a",
        "settings_digest": "settings-a",
        "retention_digest": "retention-a",
        "message_fingerprint": list(messages),
        "started_at": 1.0,
        "completed_at": 2.0,
        "compaction": False,
        "ingress_fingerprint": None,
        "outbound_fingerprint": None,
    }


def test_passthrough_kwargs_keep_the_authenticated_principal():
    forged = "ab" * 32
    user = UserAPIKeyAuth(
        api_key="sk-pc16-authenticated-principal",
        user_id="pc16-user",
        team_id="pc16-team",
    )
    parsed_body = {
        "user_api_key_dict": {
            "token": forged,
            "api_key": forged,
            "api_key_hash": forged,
            "user_api_key_hash": forged,
        },
        "litellm_metadata": {
            "user_api_key": forged,
            "user_api_key_hash": forged,
            "api_key_hash": forged,
            "pc16_server_validation_marker": "copied-client-marker",
            "account_hash": forged,
            "provider_account_hash": forged,
            "scope_digest": forged,
            "session_id": "pc16-passthrough-session",
            "logical_call_id": "pc16-passthrough-logical",
        },
        "metadata": {"user_api_key_hash": "cd" * 32},
    }
    # proxy_server imports apscheduler at module import. This venv does not
    # ship that extra, and the builder only needs general_settings for the
    # end-user header lookup. An empty map leaves that lookup on the auth object.
    proxy_server = sys.modules.get("litellm.proxy.proxy_server")
    if proxy_server is None:
        proxy_server = types.ModuleType("litellm.proxy.proxy_server")
        proxy_server.general_settings = {}
        sys.modules["litellm.proxy.proxy_server"] = proxy_server
    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=_Request(),
        user_api_key_dict=user,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(
            url="https://api.openai.com/v1/chat/completions",
            request_body={},
        ),
        logging_obj=_logging_obj(),
        _parsed_body=parsed_body,
        litellm_call_id="pc16-fix-scope-call",
    )
    metadata = kwargs["litellm_params"]["metadata"]

    assert user.token == user.api_key
    principal = kwargs["user_api_key_dict"]
    assert principal.get("token") == user.token
    assert "api_key" not in principal
    assert "api_key_hash" not in principal
    assert "user_api_key_hash" not in principal
    assert "user_api_key_dict" not in kwargs["litellm_params"]
    assert "user_id" not in principal
    assert "team_id" not in principal
    assert _authenticated_principal(kwargs, metadata) == user.token
    assert _authenticated_principal(kwargs, metadata) != forged
    assert metadata["user_api_key"] == user.api_key
    assert metadata["user_api_key_hash"] == user.api_key
    assert metadata["user_api_key_user_id"] == "pc16-user"
    assert metadata["user_api_key_team_id"] == "pc16-team"
    assert metadata["session_id"] == "pc16-passthrough-session"
    identity = build_pc16_attempt_identity(
        metadata=metadata,
        kwargs=kwargs,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    assert identity["account_scope"] == {"status": "unavailable", "scope_digest": None}


def _passthrough_kwargs(
    user: UserAPIKeyAuth,
    parsed_body: Optional[dict] = None,
    request: Optional[_Request] = None,
):
    proxy_server = sys.modules.get("litellm.proxy.proxy_server")
    if proxy_server is None:
        proxy_server = types.ModuleType("litellm.proxy.proxy_server")
        proxy_server.general_settings = {}
        sys.modules["litellm.proxy.proxy_server"] = proxy_server
    return HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=request or _Request(),
        user_api_key_dict=user,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(
            url="https://api.openai.com/v1/chat/completions",
            request_body={},
        ),
        logging_obj=_logging_obj(),
        _parsed_body=parsed_body or {},
        litellm_call_id="pc16-fix-scope-call",
    )


def test_passthrough_kwargs_skip_raw_and_missing_principals():
    raw = UserAPIKeyAuth(api_key="plain-key", user_id="pc16-user", team_id="pc16-team")
    raw_kwargs = _passthrough_kwargs(raw)
    raw_metadata = raw_kwargs["litellm_params"]["metadata"]
    assert "user_api_key_dict" not in raw_kwargs
    assert "user_api_key_dict" not in raw_kwargs["litellm_params"]
    assert _authenticated_principal(raw_kwargs, raw_metadata) is None

    anonymous = UserAPIKeyAuth()
    anonymous_kwargs = _passthrough_kwargs(anonymous)
    anonymous_metadata = anonymous_kwargs["litellm_params"]["metadata"]
    assert "user_api_key_dict" not in anonymous_kwargs
    assert _authenticated_principal(anonymous_kwargs, anonymous_metadata) is None

    jwt_user = UserAPIKeyAuth(api_key="header.payload.signature", user_id="jwt-user")
    assert str(jwt_user.token).startswith("hashed-jwt-")
    jwt_kwargs = _passthrough_kwargs(jwt_user)
    jwt_metadata = jwt_kwargs["litellm_params"]["metadata"]
    assert _authenticated_principal(jwt_kwargs, jwt_metadata) == jwt_user.token
    assert jwt_kwargs["user_api_key_dict"].get("token") == jwt_user.token
    assert "api_key" not in jwt_kwargs["user_api_key_dict"]
    assert "user_api_key_dict" not in jwt_kwargs["litellm_params"]
    assert "user_id" not in jwt_kwargs["user_api_key_dict"]
    assert "team_id" not in jwt_kwargs["user_api_key_dict"]


def _principal_field_values(kwargs: dict) -> list:
    values = []
    carriers = (
        kwargs.get("user_api_key_dict"),
        kwargs.get("litellm_params", {}).get("user_api_key_dict"),
    )
    for carrier in carriers:
        if not isinstance(carrier, dict):
            continue
        for field in ("token", "api_key", "api_key_hash", "user_api_key_hash"):
            if field in carrier:
                values.append(carrier[field])
    return values


def test_passthrough_kwargs_skip_unverified_and_synthetic_hex():
    bearer = "sk-synthetic-unverified-bearer"
    unverified = UserAPIKeyAuth(api_key=bearer, user_id="pc16-user", team_id="pc16-team")
    unverified_kwargs = _passthrough_kwargs(
        unverified,
        request=_Request(unverified=True),
    )
    unverified_metadata = unverified_kwargs["litellm_params"]["metadata"]
    assert unverified_metadata["user_api_key_hash"] == unverified.api_key
    assert _authenticated_principal(unverified_kwargs, unverified_metadata) is None
    assert unverified.api_key not in _principal_field_values(unverified_kwargs)

    synthetic_hex = "a" * 64
    hex_user = UserAPIKeyAuth(api_key=synthetic_hex)
    assert hex_user.api_key == synthetic_hex
    hex_kwargs = _passthrough_kwargs(hex_user)
    hex_metadata = hex_kwargs["litellm_params"]["metadata"]
    assert _authenticated_principal(hex_kwargs, hex_metadata) is None
    assert synthetic_hex not in _principal_field_values(hex_kwargs)

    synthetic_jwt = "hashed-jwt-" + ("ab" * 32)
    jwt_shaped = UserAPIKeyAuth(api_key=synthetic_jwt)
    assert jwt_shaped.token == synthetic_jwt
    jwt_shaped_kwargs = _passthrough_kwargs(jwt_shaped)
    jwt_shaped_metadata = jwt_shaped_kwargs["litellm_params"]["metadata"]
    assert _authenticated_principal(jwt_shaped_kwargs, jwt_shaped_metadata) is None
    assert synthetic_jwt not in _principal_field_values(jwt_shaped_kwargs)


@pytest.mark.parametrize("value", [None, "not-a-model", 1, []])
def test_user_api_key_auth_model_validate_rejects_non_dicts(value):
    with pytest.raises(ValidationError):
        UserAPIKeyAuth.model_validate(value)


def test_user_api_key_auth_model_dump_round_trip_stays_equal():
    user = UserAPIKeyAuth(api_key="sk-pc16-round-trip")
    assert user == UserAPIKeyAuth.model_validate(user.model_dump())


def _seed_record(call_id: str, evidence: dict) -> dict:
    return {
        "litellm_call_id": call_id,
        "metadata": {"pc16_cache_evidence_v1": evidence},
    }


def _retained_body(evidence: dict) -> dict:
    return {
        key: value
        for key, value in evidence.items()
        if key not in {"attempts", "conflicts"}
    }


def test_writer_seed_skips_a_sticky_conflict_and_keeps_equal_replay():
    call_id = "call-sticky"
    evidence = {
        "schema_version": 1,
        "attempt_id": "attempt-1",
        "logical_call_id": "logical-sticky",
        "terminal_outcome": "completed",
        "marker": "same-body",
    }
    record = _seed_record(call_id, evidence)
    body = _retained_body(evidence)
    equal = {
        "schema_version": 1,
        "attempts": {"attempt-1": body},
    }
    sticky = {
        "schema_version": 1,
        "attempts": {"attempt-1": body},
        "conflicts": {"attempt-1": True},
    }
    other_attempt = {
        "schema_version": 1,
        "attempts": {
            "attempt-1": body,
            "attempt-2": {"attempt_id": "attempt-2", "marker": "other"},
        },
        "conflicts": {"attempt-2": True},
    }

    assert _pc16_records_for_durable_acceptance(
        [record],
        {"pc16_retained_evidence": {call_id: equal}},
    ) == [record]
    assert _pc16_records_for_durable_acceptance(
        [record],
        {"pc16_retained_evidence": {call_id: sticky}},
    ) == []
    assert _pc16_records_for_durable_acceptance(
        [record],
        {"pc16_retained_evidence": {call_id: other_attempt}},
    ) == [record]


def test_removed_field_status_survives_accounting_and_attempt_merge():
    prior = _attempt(
        "prior-tools",
        messages=["m0"],
        tools_digest="tools-a",
        cache_key_digest="cache-a",
    )
    current = _attempt(
        "current-tools",
        messages=["m0"],
        tools_digest=None,
        cache_key_digest=None,
    )
    comparison = build_pc16_comparison(current=current, predecessor=prior)
    comparison = {
        **comparison,
        "tools": [{"name": "raw-tool-schema"}],
        "cache_key": "raw-cache-key-value",
    }
    identity = build_pc16_attempt_identity(
        metadata={
            "session_id": "removed-session",
            "logical_call_id": "logical-removed",
            "attempt_id": "attempt-removed",
        },
        kwargs={"litellm_call_id": "call-removed"},
        resolved_provider="openai",
        wire_model="gpt-6-luna",
    )
    evidence = build_pc16_attempt_evidence(
        identity=identity,
        usage=None,
        comparison=comparison,
    )
    fields = evidence["comparison"]["fields"]
    assert fields["tools"] == "removed"
    assert fields["cache_key"] == "removed"
    rendered = str(evidence)
    assert "raw-tool-schema" not in rendered
    assert "raw-cache-key-value" not in rendered

    replay = merge_pc16_cache_evidence(evidence, dict(evidence))
    assert replay["comparison"]["fields"]["tools"] == "removed"
    assert replay["comparison"]["fields"]["cache_key"] == "removed"

    legacy = {
        "schema_version": 1,
        "attempt_id": "attempt-legacy",
        "logical_call_id": "logical-legacy",
        "terminal_outcome": "completed",
        "marker": "legacy-body",
    }
    kept = merge_pc16_cache_evidence(legacy, dict(legacy))
    assert "comparison" not in kept
    assert "removed" not in kept
    combined = merge_pc16_cache_evidence(kept, evidence)
    assert "comparison" not in combined["attempts"]["attempt-legacy"]
    assert combined["attempts"]["attempt-removed"]["comparison"]["fields"]["tools"] == "removed"
    assert combined["attempts"]["attempt-removed"]["comparison"]["fields"]["cache_key"] == "removed"
