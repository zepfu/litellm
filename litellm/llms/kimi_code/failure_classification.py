"""Safe failure classification for managed Kimi Code provider calls.

This module only classifies provider failures for later consumers. It does not
perform retries, candidate routing, cooldowns, logging, or credential refresh.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Mapping, Optional

import httpx

from .model_metadata import is_managed_kimi_code_model_id


class KimiCodeFailureKind(str, Enum):
    """Normalized managed-provider failure categories."""

    REFRESH_REQUIRED_AUTH = "refresh_required_auth"
    QUOTA = "quota"
    PROVIDER_CAPACITY = "provider_capacity"
    TRANSIENT = "transient"
    MALFORMED = "malformed"
    UNSUPPORTED_MODEL = "unsupported_model"
    UNSUPPORTED_EFFORT = "unsupported_effort"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNKNOWN = "unknown"


class KimiCodeFailureScope(str, Enum):
    """The narrowest future recovery scope supported by the evidence."""

    MANAGED_ACCOUNT = "managed_account"
    CANDIDATE = "candidate"
    TELEMETRY = "telemetry"
    NONE = "none"


class KimiCodeMetadataGate(str, Enum):
    """The `/models` metadata gate relevant to a candidate-specific failure."""

    NONE = "none"
    MODEL_ID = "model_id"
    THINK_EFFORT = "think_effort"
    CAPABILITY = "capability"


class KimiCodeManagedEndpoint(str, Enum):
    """Managed Kimi Code endpoint families with distinct failure semantics."""

    CHAT_COMPLETIONS = "chat_completions"
    USAGES = "usages"


@dataclass(frozen=True)
class KimiCodeFailureMetadata:
    """Safe, normalized metadata for a managed Kimi Code failure.

    `upstream_id` is limited to known managed model IDs. `trace_id` is copied
    only from a valid `X-Trace-Id`; no authorization, `X-Msh-*`, or payload
    fields are retained.
    """

    kind: KimiCodeFailureKind
    scope: KimiCodeFailureScope
    upstream_id: Optional[str]
    metadata_gate: KimiCodeMetadataGate
    status_code: Optional[int]
    trace_id: Optional[str]
    reset_reason: str

    @property
    def is_account_scoped(self) -> bool:
        """Return whether this result concerns the shared managed account."""

        return self.scope == KimiCodeFailureScope.MANAGED_ACCOUNT

    @property
    def is_candidate_scoped(self) -> bool:
        """Return whether this result concerns only the selected candidate."""

        return self.scope == KimiCodeFailureScope.CANDIDATE

    def to_safe_metadata(self) -> dict[str, object]:
        """Return the allowlisted representation suitable for later telemetry."""

        return {
            "kind": self.kind.value,
            "scope": self.scope.value,
            "upstream_id": self.upstream_id,
            "metadata_gate": self.metadata_gate.value,
            "status_code": self.status_code,
            "trace_id": self.trace_id,
            "reset_reason": self.reset_reason,
        }


_AUTH_MARKERS: Final[tuple[str, ...]] = (
    "authentication",
    "authorization",
    "unauthorized",
    "forbidden",
    "invalid token",
    "invalid credential",
    "credential expired",
    "token expired",
    "token is expired",
    "refresh token",
)
_QUOTA_MARKERS: Final[tuple[str, ...]] = (
    "insufficient_quota",
    "quota exceeded",
    "quota exhausted",
    "usage limit",
    "credit exhausted",
)
_CAPACITY_MARKERS: Final[tuple[str, ...]] = (
    "provider_capacity",
    "capacity exceeded",
    "server busy",
    "high demand",
    "overloaded",
    "overload",
)
_TRANSIENT_MARKERS: Final[tuple[str, ...]] = (
    "timeout",
    "temporarily unavailable",
    "temporary failure",
    "internal server error",
    "upstream error",
    "try again",
)
_MALFORMED_MARKERS: Final[tuple[str, ...]] = (
    "malformed",
    "invalid json",
    "parse error",
    "invalid_request",
    "bad request",
)
_UNSUPPORTED_MODEL_MARKERS: Final[tuple[str, ...]] = (
    "model_not_found",
    "unsupported_model",
    "unsupported model",
    "model not found",
    "invalid_model",
    "invalid model",
)
_UNSUPPORTED_EFFORT_MARKERS: Final[tuple[str, ...]] = (
    "unsupported_reasoning_effort",
    "unsupported_effort",
    "unsupported reasoning effort",
    "reasoning effort is not supported",
    "thinking effort is not supported",
)
_UNSUPPORTED_CAPABILITY_MARKERS: Final[tuple[str, ...]] = (
    "unsupported_capability",
    "unsupported capability",
    "capability is not supported",
    "does not support capability",
)
_SAFE_TRACE_CHARACTERS: Final[frozenset[str]] = frozenset(
    "abcdefghijklmnopqrstuvwxyz" "ABCDEFGHIJKLMNOPQRSTUVWXYZ" "0123456789" "._-"
)
_GENERIC_TRACE_HEADER_NAMES: Final[frozenset[str]] = frozenset({"request-id", "x-request-id"})


def classify_kimi_code_failure(
    *,
    status_code: object,
    error_code: object = None,
    message: object = None,
    upstream_id: object = None,
    endpoint: KimiCodeManagedEndpoint = KimiCodeManagedEndpoint.CHAT_COMPLETIONS,
    headers: Optional[Mapping[str, object]] = None,
) -> KimiCodeFailureMetadata:
    """Classify an OpenAI-compatible Kimi error without retaining raw details."""

    normalized_status_code = _safe_status_code(status_code)
    detail = _normalized_detail(error_code, message)
    kind, scope, metadata_gate, reset_reason = _classify_failure(
        status_code=normalized_status_code,
        detail=detail,
        endpoint=endpoint,
    )
    return KimiCodeFailureMetadata(
        kind=kind,
        scope=scope,
        upstream_id=_safe_upstream_id(upstream_id),
        metadata_gate=metadata_gate,
        status_code=normalized_status_code,
        trace_id=_safe_trace_id(headers),
        reset_reason=reset_reason,
    )


def classify_kimi_code_http_failure(
    response: httpx.Response,
    *,
    upstream_id: object = None,
    endpoint: KimiCodeManagedEndpoint = KimiCodeManagedEndpoint.CHAT_COMPLETIONS,
) -> KimiCodeFailureMetadata:
    """Classify one HTTP response while discarding its untrusted payload."""

    error_code, message = _extract_openai_compatible_error(response)
    return classify_kimi_code_failure(
        status_code=response.status_code,
        error_code=error_code,
        message=message,
        upstream_id=upstream_id,
        endpoint=endpoint,
        headers=response.headers,
    )


def classify_kimi_code_exception(
    exc: BaseException,
    *,
    upstream_id: object = None,
    endpoint: KimiCodeManagedEndpoint = KimiCodeManagedEndpoint.CHAT_COMPLETIONS,
) -> KimiCodeFailureMetadata:
    """Classify a structured exception without retaining its body or response.

    An attached provider HTTP response is preferred. A mapped ``litellm``
    429 replaces that response with a synthetic empty one, so the structured
    provider error kept on its immediate wrapper is classified instead.
    Otherwise status, nested error code/message/type, and a safe trace header
    are normalized locally. Raw bodies, response objects, and non-allowlisted
    headers are discarded.
    """

    mapped_error = _mapped_rate_limit_provider_error(exc)
    if mapped_error is not None:
        error_code, message, headers = mapped_error
        return classify_kimi_code_failure(
            status_code=429,
            error_code=error_code,
            message=message,
            upstream_id=upstream_id,
            endpoint=endpoint,
            headers=headers,
        )

    response = _attached_response(exc)
    if response is not None:
        return classify_kimi_code_http_failure(
            response,
            upstream_id=upstream_id,
            endpoint=endpoint,
        )

    status_code = _first_present(
        getattr(exc, "status_code", None),
        getattr(exc, "status", None),
        getattr(exc, "code", None),
    )
    error_code, message, body_malformed = _structured_exception_error(exc)
    if body_malformed:
        error_code, message = "malformed_response", None
    headers = _exception_headers(exc)
    return classify_kimi_code_failure(
        status_code=status_code,
        error_code=error_code,
        message=message,
        upstream_id=upstream_id,
        endpoint=endpoint,
        headers=headers,
    )


def _classify_failure(
    *,
    status_code: Optional[int],
    detail: str,
    endpoint: KimiCodeManagedEndpoint,
) -> tuple[
    KimiCodeFailureKind,
    KimiCodeFailureScope,
    KimiCodeMetadataGate,
    str,
]:
    if status_code == 401:
        return _result(
            KimiCodeFailureKind.REFRESH_REQUIRED_AUTH,
            KimiCodeFailureScope.MANAGED_ACCOUNT,
            reset_reason="refresh_required",
        )
    if status_code in {400, 404} and _contains_any(detail, _UNSUPPORTED_MODEL_MARKERS):
        return _result(
            KimiCodeFailureKind.UNSUPPORTED_MODEL,
            KimiCodeFailureScope.CANDIDATE,
            KimiCodeMetadataGate.MODEL_ID,
            "unsupported_model",
        )
    if _contains_any(detail, _UNSUPPORTED_EFFORT_MARKERS):
        return _result(
            KimiCodeFailureKind.UNSUPPORTED_EFFORT,
            KimiCodeFailureScope.CANDIDATE,
            KimiCodeMetadataGate.THINK_EFFORT,
            "unsupported_effort",
        )
    if _contains_any(detail, _UNSUPPORTED_CAPABILITY_MARKERS):
        return _result(
            KimiCodeFailureKind.UNSUPPORTED_CAPABILITY,
            KimiCodeFailureScope.CANDIDATE,
            KimiCodeMetadataGate.CAPABILITY,
            "unsupported_capability",
        )
    if _contains_any(detail, _QUOTA_MARKERS):
        return _result(
            KimiCodeFailureKind.QUOTA,
            KimiCodeFailureScope.MANAGED_ACCOUNT,
            reset_reason="quota_exhausted",
        )
    if status_code == 529 or _contains_any(detail, _CAPACITY_MARKERS):
        return _result(
            KimiCodeFailureKind.PROVIDER_CAPACITY,
            KimiCodeFailureScope.MANAGED_ACCOUNT,
            reset_reason="provider_capacity",
        )
    if status_code == 403 or _contains_any(detail, _AUTH_MARKERS):
        return _result(
            KimiCodeFailureKind.REFRESH_REQUIRED_AUTH,
            KimiCodeFailureScope.MANAGED_ACCOUNT,
            reset_reason="refresh_required",
        )
    if _contains_any(detail, _MALFORMED_MARKERS) or status_code in {400, 422}:
        malformed_scope = (
            KimiCodeFailureScope.TELEMETRY if endpoint == KimiCodeManagedEndpoint.USAGES else KimiCodeFailureScope.NONE
        )
        return _result(
            KimiCodeFailureKind.MALFORMED,
            malformed_scope,
            reset_reason="malformed_provider_response",
        )
    if status_code == 500 and _contains_any(detail, _UNSUPPORTED_MODEL_MARKERS):
        return _result(
            KimiCodeFailureKind.UNKNOWN,
            KimiCodeFailureScope.NONE,
            reset_reason="unclassified_failure",
        )
    if _contains_any(detail, _TRANSIENT_MARKERS) or status_code in {408, 425, 429, 500, 502, 503, 504}:
        return _result(
            KimiCodeFailureKind.TRANSIENT,
            KimiCodeFailureScope.CANDIDATE,
            reset_reason="transient_upstream_failure",
        )
    return _result(
        KimiCodeFailureKind.UNKNOWN,
        KimiCodeFailureScope.NONE,
        reset_reason="unclassified_failure",
    )


def _result(
    kind: KimiCodeFailureKind,
    scope: KimiCodeFailureScope,
    metadata_gate: KimiCodeMetadataGate = KimiCodeMetadataGate.NONE,
    reset_reason: str = "",
) -> tuple[
    KimiCodeFailureKind,
    KimiCodeFailureScope,
    KimiCodeMetadataGate,
    str,
]:
    return kind, scope, metadata_gate, reset_reason


def _safe_status_code(value: object) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
        return value
    return None


def _safe_upstream_id(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    model_id = value.removeprefix("kimi_code/")
    return model_id if is_managed_kimi_code_model_id(model_id) else None


def _accepted_trace_id(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    trace_id = value.strip()
    if 1 <= len(trace_id) <= 128 and all(character in _SAFE_TRACE_CHARACTERS for character in trace_id):
        return trace_id
    return None


def _header_value(headers: Mapping[str, object], name: str) -> object:
    for header_name, value in headers.items():
        if str(header_name).lower() == name:
            return value
    return None


def _safe_trace_id(headers: Optional[Mapping[str, object]]) -> Optional[str]:
    if headers is None:
        return None
    trace_id = _accepted_trace_id(_header_value(headers, "x-trace-id"))
    if trace_id is not None:
        return trace_id
    # Generic request ids are traces only when X-Trace-Id is absent and the
    # value already matches the safe trace charset and length.
    if _header_value(headers, "x-trace-id") is not None:
        return None
    for name in _GENERIC_TRACE_HEADER_NAMES:
        trace_id = _accepted_trace_id(_header_value(headers, name))
        if trace_id is not None:
            return trace_id
    return None


def _normalized_detail(error_code: object, message: object) -> str:
    return " ".join(value.lower() for value in (error_code, message) if isinstance(value, str))


def _contains_any(detail: str, markers: tuple[str, ...]) -> bool:
    return any(marker in detail for marker in markers)


def _extract_openai_compatible_error(response: object) -> tuple[object, object]:
    payload = _response_payload(response)
    return _error_fields_from_payload(payload)


def _response_payload(response: object) -> object:
    json_method = getattr(response, "json", None)
    if callable(json_method):
        try:
            return json_method()
        except (ValueError, TypeError, json.JSONDecodeError):
            return "malformed_response"
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return _parse_json_body(text)
    return "malformed_response"


def _error_fields_from_payload(payload: object) -> tuple[object, object]:
    if payload == "malformed_response" or not isinstance(payload, Mapping):
        return "malformed_response", None
    if len(payload) == 0:
        return "malformed_response", None

    error: object = payload.get("error", payload)
    if isinstance(error, str):
        parsed_error = _parse_json_body(error)
        error = parsed_error if isinstance(parsed_error, Mapping) else error
    if isinstance(error, Mapping) and isinstance(error.get("error"), Mapping):
        error = error.get("error")
    if not isinstance(error, Mapping):
        return "malformed_response", None

    error_code = error.get("code", error.get("type"))
    message = error.get("message")
    if error_code is None and message is None:
        return "malformed_response", None
    return error_code, message


def _parse_json_body(value: str) -> object:
    stripped = value.strip()
    if not stripped:
        return "malformed_response"
    try:
        return json.loads(stripped)
    except (ValueError, TypeError, json.JSONDecodeError):
        return "malformed_response"


def _attached_response(exc: BaseException) -> Optional[Any]:
    response = getattr(exc, "response", None)
    if isinstance(response, httpx.Response):
        return response
    if response is None:
        return None
    status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        return None
    if not hasattr(response, "headers"):
        return None
    if not callable(getattr(response, "json", None)) and not hasattr(response, "text"):
        return None
    return response


def _mapped_rate_limit_provider_error(
    exc: BaseException,
) -> Optional[tuple[object, object, Optional[Mapping[str, object]]]]:
    """Read the structured provider error behind a mapped ``litellm`` 429.

    ``litellm.RateLimitError`` always replaces the provider response with a
    synthetic empty 429 that keeps only the headers, so the normal response
    preference cannot classify it. The OpenAI adapter keeps the provider body
    on the immediate ``OpenAIError`` wrapper. Only that mapped shape is
    handled; every other exception keeps the existing response, status, and
    text classification.
    """

    from litellm.exceptions import RateLimitError
    from litellm.llms.openai.common_utils import OpenAIError

    if not isinstance(exc, RateLimitError):
        return None
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 429:
        return None
    source = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if not isinstance(source, OpenAIError):
        return None
    if getattr(source, "status_code", None) != 429:
        return None
    body = getattr(source, "body", None)
    if body is None:
        return None
    if isinstance(body, str):
        body = _parse_json_body(body)
    error_code, message = _error_fields_from_payload(body)
    if error_code == "malformed_response":
        return None
    return error_code, message, _exception_headers(source)


def _first_present(*values: object) -> object:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _structured_exception_error(exc: BaseException) -> tuple[object, object, bool]:
    """Return code, message, and whether the structured body was unusable.

    Message and error_code attributes are ignored when a body field is present
    so an empty or malformed body cannot leak through those strings.
    """

    body = _first_present(
        getattr(exc, "body", None),
        getattr(exc, "error", None),
    )
    if body is None:
        message = _first_present(getattr(exc, "message", None), _exception_text(exc))
        return (
            _first_present(getattr(exc, "error_code", None), getattr(exc, "type", None)),
            message,
            False,
        )
    if isinstance(body, str):
        body = _parse_json_body(body)
    error_code, message = _error_fields_from_payload(body)
    return error_code, message, error_code == "malformed_response" and message is None


def _exception_text(exc: BaseException) -> Optional[str]:
    try:
        text = str(exc)
    except Exception:
        return None
    if not text or text == type(exc).__name__:
        return None
    return text


def _exception_headers(exc: BaseException) -> Optional[Mapping[str, object]]:
    headers = getattr(exc, "headers", None)
    if isinstance(headers, Mapping):
        return headers
    response = getattr(exc, "response", None)
    response_headers = getattr(response, "headers", None)
    if isinstance(response_headers, Mapping):
        return response_headers
    return None
