"""MS-043: classify Kimi failures from structured exception and HTTP fields."""

import json

import httpx
import pytest

import litellm
from litellm.llms.kimi_code.failure_classification import (
    KimiCodeFailureKind,
    KimiCodeFailureScope,
    classify_kimi_code_exception,
    classify_kimi_code_http_failure,
)
from litellm.llms.openai.common_utils import OpenAIError

_SECRET = "sentinel-secret-ms043-body"


class _StructuredFailure(Exception):
    def __init__(
        self,
        *,
        status_code=None,
        status=None,
        code=None,
        body=None,
        headers=None,
        message=None,
        response=None,
    ) -> None:
        super().__init__("unstructured exception text")
        if status_code is not None:
            self.status_code = status_code
        if status is not None:
            self.status = status
        if code is not None:
            self.code = code
        if body is not None:
            self.body = body
        if headers is not None:
            self.headers = headers
        if message is not None:
            self.message = message
        if response is not None:
            self.response = response


class _LiteLLMStyleResponse:
    def __init__(self, status_code, payload, headers) -> None:
        self.status_code = status_code
        self.headers = headers
        self._payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self):
        if isinstance(self._payload, str):
            return json.loads(self._payload)
        return self._payload


def _assert_secret_absent(metadata) -> None:
    safe_metadata = metadata.to_safe_metadata()
    assert "body" not in safe_metadata
    assert "response" not in safe_metadata
    assert "authorization" not in safe_metadata
    rendered = f"{metadata} {safe_metadata}"
    assert _SECRET not in rendered
    assert _SECRET not in str(metadata)
    assert _SECRET not in str(safe_metadata)


def test_should_classify_nested_json_error_body():
    exc = _StructuredFailure(
        status_code=400,
        body={
            "error": {
                "error": {
                    "code": "model_not_found",
                    "message": f"nested unavailable {_SECRET}",
                }
            }
        },
        headers={"Authorization": f"Bearer {_SECRET}"},
    )

    failure = classify_kimi_code_exception(exc, upstream_id="k3")

    assert failure.kind == KimiCodeFailureKind.UNSUPPORTED_MODEL
    assert failure.scope == KimiCodeFailureScope.CANDIDATE
    assert failure.status_code == 400
    _assert_secret_absent(failure)


def test_should_classify_nested_json_string_body():
    exc = _StructuredFailure(
        status=429,
        body=json.dumps(
            {
                "error": {
                    "error": {
                        "code": "insufficient_quota",
                        "message": f"quota marker {_SECRET}",
                    }
                }
            }
        ),
    )

    failure = classify_kimi_code_exception(exc, upstream_id="kimi_code/k3")

    assert failure.kind == KimiCodeFailureKind.QUOTA
    assert failure.scope == KimiCodeFailureScope.MANAGED_ACCOUNT
    assert failure.status_code == 429
    assert failure.reset_reason == "quota_exhausted"
    _assert_secret_absent(failure)


def test_should_classify_malformed_body_without_retaining_text():
    exc = _StructuredFailure(
        status_code=500,
        body=f"not-json {_SECRET}",
        message=f"message also has {_SECRET}",
    )

    failure = classify_kimi_code_exception(exc, upstream_id="k3")

    assert failure.kind == KimiCodeFailureKind.MALFORMED
    assert failure.reset_reason == "malformed_provider_response"
    assert failure.status_code == 500
    _assert_secret_absent(failure)


def test_should_classify_empty_body_as_malformed():
    exc = _StructuredFailure(status_code=400, body="", message=f"ignored {_SECRET}")

    failure = classify_kimi_code_exception(exc, upstream_id="k3")

    assert failure.kind == KimiCodeFailureKind.MALFORMED
    assert failure.reset_reason == "malformed_provider_response"
    _assert_secret_absent(failure)


def test_should_map_x_trace_id_and_ignore_generic_request_id():
    exc = _StructuredFailure(
        status_code=503,
        headers={
            "X-Trace-Id": "trace.safe-1",
            "x-request-id": "request-should-not-win",
            "Authorization": f"Bearer {_SECRET}",
        },
        message="timeout",
    )

    failure = classify_kimi_code_exception(exc, upstream_id="k3")

    assert failure.kind == KimiCodeFailureKind.TRANSIENT
    assert failure.trace_id == "trace.safe-1"
    assert "request-should-not-win" not in str(failure.to_safe_metadata())
    _assert_secret_absent(failure)


def test_should_map_generic_request_id_only_when_trace_header_is_absent_and_safe():
    safe = _StructuredFailure(
        code=503,
        headers={"Request-Id": "req_safe.123"},
        message="temporarily unavailable",
    )
    unsafe = _StructuredFailure(
        status_code=503,
        headers={"x-request-id": f"req {_SECRET}"},
        message="timeout",
    )
    present_but_unsafe_trace = _StructuredFailure(
        status_code=503,
        headers={
            "x-trace-id": "trace with spaces",
            "request-id": "fallback-should-not-apply",
        },
        message="timeout",
    )

    safe_failure = classify_kimi_code_exception(safe, upstream_id="k3")
    unsafe_failure = classify_kimi_code_exception(unsafe, upstream_id="k3")
    blocked_failure = classify_kimi_code_exception(present_but_unsafe_trace, upstream_id="k3")

    assert safe_failure.trace_id == "req_safe.123"
    assert unsafe_failure.trace_id is None
    assert blocked_failure.trace_id is None
    assert "fallback-should-not-apply" not in str(blocked_failure)
    _assert_secret_absent(unsafe_failure)


def test_should_classify_quota_and_capacity_markers_from_structured_fields():
    quota = _StructuredFailure(
        status_code=429,
        body={"error": {"code": "insufficient_quota", "message": f"billing {_SECRET}"}},
    )
    capacity = _StructuredFailure(
        status_code=500,
        body={"code": "provider_capacity", "message": f"overloaded {_SECRET}"},
    )

    quota_failure = classify_kimi_code_exception(quota, upstream_id="k3")
    capacity_failure = classify_kimi_code_exception(capacity, upstream_id="k3")

    assert quota_failure.kind == KimiCodeFailureKind.QUOTA
    assert quota_failure.reset_reason == "quota_exhausted"
    assert capacity_failure.kind == KimiCodeFailureKind.PROVIDER_CAPACITY
    assert capacity_failure.reset_reason == "provider_capacity"
    _assert_secret_absent(quota_failure)
    _assert_secret_absent(capacity_failure)


def test_should_classify_status_only_without_a_body():
    auth = _StructuredFailure(status_code=401)
    limited = _StructuredFailure(status=429)
    capacity = _StructuredFailure(code=529)

    auth_failure = classify_kimi_code_exception(auth, upstream_id="k3")
    limited_failure = classify_kimi_code_exception(limited, upstream_id="k3")
    capacity_failure = classify_kimi_code_exception(capacity, upstream_id="k3")

    assert auth_failure.kind == KimiCodeFailureKind.REFRESH_REQUIRED_AUTH
    assert auth_failure.status_code == 401
    assert limited_failure.kind == KimiCodeFailureKind.TRANSIENT
    assert limited_failure.status_code == 429
    assert capacity_failure.kind == KimiCodeFailureKind.PROVIDER_CAPACITY
    assert capacity_failure.status_code == 529


def test_should_prefer_attached_httpx_response_over_exception_message():
    response = httpx.Response(
        status_code=429,
        headers={"x-request-id": "req_from_response"},
        json={"error": {"code": "insufficient_quota", "message": f"body {_SECRET}"}},
    )
    exc = _StructuredFailure(
        status_code=500,
        message=f"unrelated timeout {_SECRET}",
        response=response,
    )

    failure = classify_kimi_code_exception(exc, upstream_id="k3")

    assert failure.kind == KimiCodeFailureKind.QUOTA
    assert failure.status_code == 429
    assert failure.trace_id == "req_from_response"
    _assert_secret_absent(failure)


@pytest.mark.parametrize("source_status_code", [429, 503])
def test_should_classify_mapped_rate_limit_only_from_a_429_provider_wrapper(
    source_status_code,
):
    provider_body = {
        "error": {
            "message": f"You've reached your usage limit {_SECRET}",
            "type": "exceeded_current_quota_error",
        }
    }
    wrapper = OpenAIError(
        status_code=source_status_code,
        message=f"mapped provider wrapper {_SECRET}",
        body=provider_body,
        headers={"x-trace-id": "trace-from-provider"},
    )
    mapped = litellm.RateLimitError(
        message="RateLimitError: Kimi_codeException - mapped wrapper",
        llm_provider="kimi_code",
        model="k3",
    )
    mapped.__context__ = wrapper

    failure = classify_kimi_code_exception(mapped, upstream_id="k3")

    if source_status_code != 429:
        # A non-429 wrapper cannot explain a mapped 429, so the structured
        # body stays unread and the empty synthetic response stays malformed.
        assert failure.kind == KimiCodeFailureKind.MALFORMED
        assert failure.trace_id is None
        _assert_secret_absent(failure)
        return
    assert failure.kind == KimiCodeFailureKind.QUOTA
    assert failure.scope == KimiCodeFailureScope.MANAGED_ACCOUNT
    assert failure.status_code == 429
    assert failure.reset_reason == "quota_exhausted"
    assert failure.trace_id == "trace-from-provider"
    _assert_secret_absent(failure)


def test_should_prefer_litellm_style_response_object():
    response = _LiteLLMStyleResponse(
        529,
        {"error": {"message": f"server busy {_SECRET}", "type": "overloaded"}},
        {"X-Trace-Id": "trace-from-object"},
    )
    exc = _StructuredFailure(status_code=400, message=f"bad request {_SECRET}", response=response)

    failure = classify_kimi_code_exception(exc, upstream_id="k3")

    assert failure.kind == KimiCodeFailureKind.PROVIDER_CAPACITY
    assert failure.status_code == 529
    assert failure.trace_id == "trace-from-object"
    _assert_secret_absent(failure)


def test_should_classify_http_failure_nested_body_without_retaining_it():
    response = httpx.Response(
        status_code=503,
        headers={"request-id": "http-req-1", "Authorization": f"Bearer {_SECRET}"},
        json={"error": {"error": {"code": "overloaded", "message": f"capacity {_SECRET}"}}},
    )

    failure = classify_kimi_code_http_failure(response, upstream_id="k3")

    assert failure.kind == KimiCodeFailureKind.PROVIDER_CAPACITY
    assert failure.trace_id == "http-req-1"
    assert set(failure.to_safe_metadata()) == {
        "kind",
        "scope",
        "upstream_id",
        "metadata_gate",
        "status_code",
        "trace_id",
        "reset_reason",
    }
    _assert_secret_absent(failure)
