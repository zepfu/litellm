"""MS-042: keep Kimi failure kind and scope through retry and cooldown policy."""

from litellm.llms.kimi_code.failure_classification import (
    KimiCodeManagedEndpoint,
    classify_kimi_code_exception,
    classify_kimi_code_failure,
)
from litellm.llms.kimi_code.failure_policy import (
    apply_kimi_code_failure_policy,
    policy_for_kimi_code_failure,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.error_signals import (
    _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS,
    _get_codex_auto_agent_candidate_cooldown_scope,
    _get_codex_auto_agent_cooldown_seconds,
    configure_error_signals_runtime,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
)

_SECRET = "SECRET_BODY_MS042"


def setup_module() -> None:
    if _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS is None:
        configure_error_signals_runtime(
            get_passthrough_handled_http_error_summary=lambda exc, status_code=None: str(exc),
            is_known_grok_build_usage_balance_exhausted_response=lambda **_kwargs: False,
            is_known_grok_personal_team_spending_limit_response=lambda **_kwargs: False,
            durable_cooldown_error_classes=frozenset(),
            capacity_error_tokens=frozenset(),
            rate_limit_error_tokens=frozenset(),
            openai_alpha_capacity_error_tokens=frozenset(),
        )
_KIMI_CANDIDATE = {"provider": "kimi_code", "model": "kimi_code/k3"}
_OPENAI_CANDIDATE = {"provider": "openai", "model": "gpt-5.4"}

_ROWS = (
    {
        "label": "auth",
        "status_code": 401,
        "error_code": "invalid_token",
        "message": f"credential expired {_SECRET}",
        "kind": "refresh_required_auth",
        "scope": "managed_account",
        "retryable": False,
        "http_status": 401,
        "error_code_policy": "kimi_code_auth_refresh_required",
        "cooldown_seconds": 0.0,
    },
    {
        "label": "quota",
        "status_code": 429,
        "error_code": "insufficient_quota",
        "message": f"message quota exceeded {_SECRET}",
        "kind": "quota",
        "scope": "managed_account",
        "retryable": False,
        "http_status": 429,
        "error_code_policy": "kimi_code_quota_exhausted",
        "cooldown_seconds": 300.0,
    },
    {
        "label": "capacity",
        "status_code": 529,
        "error_code": "server_busy",
        "message": f"provider capacity {_SECRET}",
        "kind": "provider_capacity",
        "scope": "managed_account",
        "retryable": True,
        "http_status": 503,
        "error_code_policy": "kimi_code_provider_capacity",
        "cooldown_seconds": 30.0,
    },
    {
        "label": "transient",
        "status_code": 503,
        "error_code": "timeout",
        "message": f"temporarily unavailable {_SECRET}",
        "kind": "transient",
        "scope": "candidate",
        "retryable": True,
        "http_status": 503,
        "error_code_policy": "kimi_code_transient",
        "cooldown_seconds": 5.0,
    },
    {
        "label": "unsupported_model",
        "status_code": 400,
        "error_code": "model_not_found",
        "message": f"model not found {_SECRET}",
        "kind": "unsupported_model",
        "scope": "candidate",
        "retryable": False,
        "http_status": 404,
        "error_code_policy": "kimi_code_unsupported_model",
        "cooldown_seconds": 0.0,
    },
    {
        "label": "malformed",
        "status_code": 400,
        "error_code": "malformed",
        "message": f"malformed {_SECRET}",
        "kind": "malformed",
        "scope": "none",
        "retryable": False,
        "http_status": 400,
        "error_code_policy": "kimi_code_malformed",
        "cooldown_seconds": 0.0,
    },
)


class _ProbeFailure(Exception):
    def __init__(self, *, status_code, error_code, message, metadata) -> None:
        super().__init__(f"unstructured {_SECRET}")
        self.status_code = status_code
        self.code = error_code
        self.message = message
        self.body = {
            "error": {
                "code": error_code,
                "message": message,
            }
        }
        if metadata is not None:
            self.kimi_code_probe_failure_metadata = metadata


def _metadata_for(row):
    failure = classify_kimi_code_failure(
        status_code=row["status_code"],
        error_code=row["error_code"],
        message=row["message"],
        upstream_id="k3",
        headers={"X-Trace-Id": "trace-ms042"},
    )
    exception_failure = classify_kimi_code_exception(
        _ProbeFailure(
            status_code=row["status_code"],
            error_code=row["error_code"],
            message=row["message"],
            metadata=None,
        ),
        upstream_id="k3",
    )
    assert exception_failure.kind.value == failure.kind.value
    assert exception_failure.scope.value == failure.scope.value
    return failure.to_safe_metadata()


def test_policy_matrix_preserves_kind_and_classifier_scope():
    for row in _ROWS:
        metadata = _metadata_for(row)
        policy = policy_for_kimi_code_failure(metadata)

        assert policy is not None, row["label"]
        assert policy.kind == row["kind"]
        assert policy.scope == row["scope"]
        assert policy.retryable is row["retryable"]
        assert policy.http_status == row["http_status"]
        assert policy.error_code == row["error_code_policy"]
        assert policy.cooldown_scope == policy.scope
        assert policy.cooldown_scope == metadata["scope"]
        assert policy.cooldown_scope != "kimi_code_managed_account"
        assert policy.cooldown_seconds == row["cooldown_seconds"]
        assert policy.cross_provider_fallback is False
        assert policy.fallback_providers == ()
        assert "body" not in policy.telemetry
        assert "response" not in policy.telemetry
        assert set(policy.telemetry) == {
            "kind",
            "scope",
            "upstream_id",
            "metadata_gate",
            "status_code",
            "trace_id",
            "reset_reason",
        }
        assert _SECRET not in str(policy.telemetry)
        assert _SECRET not in str(policy)


def test_malformed_usages_scope_is_telemetry_not_a_collapsed_alias():
    metadata = classify_kimi_code_failure(
        status_code=400,
        error_code="malformed",
        message=f"empty {_SECRET}",
        upstream_id="k3",
        endpoint=KimiCodeManagedEndpoint.USAGES,
    ).to_safe_metadata()
    policy = policy_for_kimi_code_failure(metadata)

    assert policy is not None
    assert policy.kind == "malformed"
    assert policy.scope == "telemetry"
    assert policy.cooldown_scope == "telemetry"
    assert policy.http_status == 400
    assert policy.error_code == "kimi_code_malformed"
    assert policy.cooldown_seconds == 0.0
    assert policy.retryable is False
    assert policy.cross_provider_fallback is False
    assert _SECRET not in str(policy)


def test_unsupported_effort_and_capability_keep_candidate_scope():
    rows = (
        (
            "unsupported_reasoning_effort",
            "reasoning effort is not supported",
            "unsupported_effort",
            "kimi_code_unsupported_effort",
        ),
        (
            "unsupported_capability",
            "capability is not supported",
            "unsupported_capability",
            "kimi_code_unsupported_capability",
        ),
    )
    for error_code, message, kind, policy_code in rows:
        metadata = classify_kimi_code_failure(
            status_code=400,
            error_code=error_code,
            message=f"{message} {_SECRET}",
            upstream_id="k3",
        ).to_safe_metadata()
        policy = policy_for_kimi_code_failure(metadata)
        exc = _ProbeFailure(
            status_code=400,
            error_code=error_code,
            message=message,
            metadata=metadata,
        )

        assert policy is not None
        assert policy.kind == kind
        assert policy.scope == "candidate"
        assert policy.cooldown_scope == "candidate"
        assert policy.retryable is False
        assert policy.http_status == 400
        assert policy.error_code == policy_code
        assert policy.cooldown_seconds == 0.0
        assert policy.cross_provider_fallback is False
        assert _SECRET not in str(policy)
        assert _get_codex_auto_agent_cooldown_seconds(exc, candidate=_KIMI_CANDIDATE) == 0.0
        assert (
            _get_codex_auto_agent_candidate_cooldown_scope(
                "kimi_code_candidate_failure",
                candidate=_KIMI_CANDIDATE,
                kimi_failure_metadata=metadata,
            )
            == "candidate"
        )


def test_unknown_failure_uses_none_scope_and_502():
    metadata = classify_kimi_code_failure(
        status_code=418,
        message=f"unclassified {_SECRET}",
        upstream_id="k3",
    ).to_safe_metadata()
    policy = policy_for_kimi_code_failure(metadata)

    assert policy is not None
    assert policy.kind == "unknown"
    assert policy.scope == "none"
    assert policy.cooldown_scope == "none"
    assert policy.http_status == 502
    assert policy.error_code == "kimi_code_unknown"
    assert policy.retryable is False
    assert policy.cross_provider_fallback is False


def test_invalid_metadata_returns_none():
    assert policy_for_kimi_code_failure(None) is None
    assert policy_for_kimi_code_failure({}) is None
    assert policy_for_kimi_code_failure({"kind": "quota", "scope": "candidate"}) is None


def test_cooldown_helpers_use_kind_matrix_for_kimi_code_only():
    for row in _ROWS:
        metadata = _metadata_for(row)
        exc = _ProbeFailure(
            status_code=row["status_code"],
            error_code=row["error_code"],
            message=row["message"],
            metadata=metadata,
        )
        error_class = {
            "managed_account": "kimi_code_managed_account",
            "candidate": "kimi_code_candidate_failure",
        }.get(row["scope"], "kimi_code_no_cooldown")

        assert (
            _get_codex_auto_agent_cooldown_seconds(exc, candidate=_KIMI_CANDIDATE)
            == row["cooldown_seconds"]
        )
        assert (
            _get_codex_auto_agent_candidate_cooldown_scope(
                error_class,
                candidate=_KIMI_CANDIDATE,
                kimi_failure_metadata=metadata,
            )
            == row["scope"]
        )
        assert _SECRET not in str(metadata)


def test_non_kimi_candidate_keeps_generic_cooldown():
    metadata = _metadata_for(_ROWS[2])
    exc = _ProbeFailure(
        status_code=503,
        error_code="timeout",
        message="temporarily unavailable",
        metadata=metadata,
    )
    exc.status_code = 503

    seconds = _get_codex_auto_agent_cooldown_seconds(exc, candidate=_OPENAI_CANDIDATE)
    scope = _get_codex_auto_agent_candidate_cooldown_scope(
        "upstream_transient_internal",
        candidate=_OPENAI_CANDIDATE,
        kimi_failure_metadata=metadata,
    )

    assert seconds == CODEX_AUTO_AGENT_DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS
    assert scope != "managed_account"
    assert scope != "telemetry"
    assert policy_for_kimi_code_failure(metadata).cooldown_seconds != seconds


def test_apply_policy_sets_status_and_code_without_body():
    row = _ROWS[1]
    metadata = _metadata_for(row)
    exc = _ProbeFailure(
        status_code=row["status_code"],
        error_code=row["error_code"],
        message=row["message"],
        metadata=metadata,
    )
    exc.detail = {"error": {"message": f"raw {_SECRET}", "code": "upstream", "body": _SECRET}}

    assert apply_kimi_code_failure_policy(exc, _KIMI_CANDIDATE) is True
    assert exc.status_code == 429
    assert exc.detail["error"]["code"] == "kimi_code_quota_exhausted"
    assert _SECRET not in str(exc.detail)
    assert "body" not in exc.detail["error"]
    assert apply_kimi_code_failure_policy(exc, _OPENAI_CANDIDATE) is False
