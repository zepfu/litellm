"""Error-signal extraction, classification, and retry planning for alias routing.

Wave 5C extraction from ``llm_passthrough_endpoints.py``.  Behavior-preserving
relocation only; no logic changes.

Host dependencies (exception detail/status/header extraction, JSON parsing,
handled-error summaries, provider-limit classifiers) are injected via
:func:`configure_error_signals_runtime`.  Shared constants that remain
authoritative in the god module are likewise injected.  Direct imports from
sibling package modules (``lane_keys``, ``policy``, ``codex_oauth``) and the
Grok side-channel module are used where those modules own the symbols.
"""

from __future__ import annotations

import ast
import math
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Literal, Mapping, Optional

import httpx

import litellm
from litellm.llms.kimi_code.failure_policy import policy_for_kimi_code_failure
from litellm.llms.xai.route_descriptors import (
    XAI_NATIVE_GROK_CONTINUATION_RETRY_CAPABILITY,
    has_grok_native_route_capability,
)
from litellm.llms.zai_coding_plan.failure_classification import (
    ZAICodingPlanFailureKind,
    classify_zai_coding_plan_failure,
)
from litellm.llms.anthropic.experimental_pass_through.providers.grok import (
    side_channel as _grok_side_channel,
)

from .codex_oauth import _clean_codex_auth_value
from . import classification as _classification
from . import failure_actions as _failure_actions
from .failure_vocabulary import OPENROUTER_CREDIT_EXHAUSTED, ZenFailure
from .lane_keys import (
    _codex_auto_agent_candidate_key,
    _CODEX_AUTO_AGENT_MALFORMED_TOOL_CALL_COOLDOWN_SECONDS,
    _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_MAX_ATTEMPTS,
    _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_MAX_ATTEMPTS_ENV,
    _CODEX_AUTO_AGENT_SPARK_DURABLE_COOLDOWN_SECONDS,
    _CODEX_AUTO_AGENT_SPARK_MODEL,
    _CODEX_AUTO_AGENT_TRANSIENT_UPSTREAM_STATUS_CODES,
)
from .policy import (
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTED_ERROR_CLASSES as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTED_ERROR_CLASSES,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTION_BASE_COOLDOWN_SECONDS as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTION_BASE_COOLDOWN_SECONDS,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_FIVE_HOUR_EXHAUSTED_ERROR_CLASS as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_FIVE_HOUR_EXHAUSTED_ERROR_CLASS,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_WEEKLY_EXHAUSTED_ERROR_CLASS as _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_WEEKLY_EXHAUSTED_ERROR_CLASS,
    CODEX_AUTO_AGENT_DEFAULT_CAPACITY_COOLDOWN_SECONDS as _CODEX_AUTO_AGENT_DEFAULT_CAPACITY_COOLDOWN_SECONDS,
    CODEX_AUTO_AGENT_DEFAULT_COOLDOWN_SECONDS as _CODEX_AUTO_AGENT_DEFAULT_COOLDOWN_SECONDS,
    CODEX_AUTO_AGENT_DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS as _CODEX_AUTO_AGENT_DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
    CODEX_AUTO_AGENT_DEFAULT_TRANSIENT_COOLDOWN_SECONDS as _CODEX_AUTO_AGENT_DEFAULT_TRANSIENT_COOLDOWN_SECONDS,
    CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS as _CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS,
    CODEX_AUTO_AGENT_CONTINUATION_STATE_UNAVAILABLE_ERROR_CLASS as _CODEX_AUTO_AGENT_CONTINUATION_STATE_UNAVAILABLE_ERROR_CLASS,
    CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY as _CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY,
    CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER as _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER,
    CODEX_AUTO_AGENT_NATIVE_PROVIDER as _CODEX_AUTO_AGENT_NATIVE_PROVIDER,
    CODEX_AUTO_AGENT_NVIDIA_PROVIDER as _CODEX_AUTO_AGENT_NVIDIA_PROVIDER,
    CODEX_AUTO_AGENT_OPENROUTER_PROVIDER as _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER,
    CODEX_AUTO_AGENT_OPENCODE_PROVIDER as _CODEX_AUTO_AGENT_OPENCODE_PROVIDER,
    CODEX_AUTO_AGENT_XAI_PROVIDER as _CODEX_AUTO_AGENT_XAI_PROVIDER,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY as _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS as _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CODES as _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CODES,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER as _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
    nvidia_completion_adapter_upstream_model as _nvidia_completion_adapter_upstream_model,
)
from .interfaces import CooldownPublicationPlan, ProviderAttributedModelUnavailableMatch
from .types import Payload
from .retry import (
    OpenAIAlphaCapacityRetryBudget,
    openai_alpha_capacity_retry_wait_seconds,
)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
_NativeGrokContinuationRetryMetadata = dict[str, Any]

# ---------------------------------------------------------------------------
# Grok side-channel constants (authoritative source is the side_channel module)
# ---------------------------------------------------------------------------
_CODEX_AUTO_AGENT_GROK_ACCOUNT_QUOTA_DURABLE_COOLDOWN_SECONDS = (
    _grok_side_channel._CODEX_AUTO_AGENT_GROK_ACCOUNT_QUOTA_DURABLE_COOLDOWN_SECONDS
)
_CODEX_AUTO_AGENT_GROK_BUILD_USAGE_BALANCE_EXHAUSTED_TOKEN = (
    _grok_side_channel._CODEX_AUTO_AGENT_GROK_BUILD_USAGE_BALANCE_EXHAUSTED_TOKEN
)
_CODEX_AUTO_AGENT_GROK_PERSONAL_TEAM_SPENDING_LIMIT_TOKEN = (
    _grok_side_channel._CODEX_AUTO_AGENT_GROK_PERSONAL_TEAM_SPENDING_LIMIT_TOKEN
)
_CODEX_AUTO_AGENT_GROK_BUILD_USAGE_BALANCE_EXHAUSTED_UPSTREAM_URL = (
    _grok_side_channel._CODEX_AUTO_AGENT_GROK_BUILD_USAGE_BALANCE_EXHAUSTED_UPSTREAM_URL
)
_CODEX_AUTO_AGENT_XAI_MODEL_UNAVAILABLE_ERROR_CLASS = "xai_model_unavailable"
_CODEX_AUTO_AGENT_XAI_MODEL_UNAVAILABLE_ROUTE_FAMILIES = frozenset(
    {
        "codex_grok_native_responses_adapter",
        "codex_xai_oauth_responses_adapter",
    }
)

# ---------------------------------------------------------------------------
# Kimi safe-metadata allowlist constants (owned by this module)
# ---------------------------------------------------------------------------
_KIMI_CODE_SAFE_FAILURE_KINDS = frozenset(
    {
        "refresh_required_auth",
        "quota",
        "provider_capacity",
        "transient",
        "malformed",
        "unsupported_model",
        "unsupported_effort",
        "unsupported_capability",
        "unknown",
    }
)
_KIMI_CODE_SAFE_FAILURE_SCOPES = frozenset({"managed_account", "candidate", "telemetry", "none"})
_KIMI_CODE_SAFE_FAILURE_SCOPES_BY_KIND = {
    "refresh_required_auth": frozenset({"managed_account"}),
    "quota": frozenset({"managed_account"}),
    "provider_capacity": frozenset({"managed_account"}),
    "transient": frozenset({"candidate"}),
    "malformed": frozenset({"telemetry", "none"}),
    "unsupported_model": frozenset({"candidate"}),
    "unsupported_effort": frozenset({"candidate"}),
    "unsupported_capability": frozenset({"candidate"}),
    "unknown": frozenset({"none"}),
}
_KIMI_CODE_SAFE_METADATA_GATES = frozenset({"none", "model_id", "think_effort", "capability"})
_KIMI_CODE_SAFE_RESET_REASONS = frozenset(
    {
        "refresh_required",
        "quota_exhausted",
        "provider_capacity",
        "transient_upstream_failure",
        "malformed_provider_response",
        "unsupported_model",
        "unsupported_effort",
        "unsupported_capability",
        "unclassified_failure",
    }
)
_KIMI_CODE_SAFE_UPSTREAM_IDS = frozenset({"k3", "kimi-for-coding", "kimi-for-coding-highspeed"})
_KIMI_CODE_MANAGED_ACCOUNT_COOLDOWN_MODEL = "__managed_account__"

# ---------------------------------------------------------------------------
# Owner-local header / JSON helpers (D1-591)
#
# Exact-semantics copies of the six god-module helpers that error_signals
# previously received as host callbacks.  Defining them here lets a later
# integrator remove ~103 lines from llm_passthrough_endpoints.py without a
# god-module import or mixed host/owner lookup.
# ---------------------------------------------------------------------------


def _extract_adapter_upstream_headers(exc: Any) -> dict[str, Any]:
    upstream_headers = getattr(exc, "upstream_headers", None)
    if isinstance(upstream_headers, dict):
        return {
            str(header_name): header_value
            for header_name, header_value in upstream_headers.items()
            if header_value is not None
        }
    response = getattr(exc, "response", None)
    response_headers = getattr(response, "headers", None)
    if response_headers is None:
        return {}
    return {str(header_name): str(header_value) for header_name, header_value in response_headers.items()}


def _get_adapter_header_value(headers: dict[str, Any], header_name: str) -> Optional[str]:
    if not headers:
        return None
    for key, value in headers.items():
        if not isinstance(key, str):
            continue
        if key.lower() != header_name.lower():
            continue
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return str(value)
    return None


def _parse_retry_after_seconds_from_headers(headers: dict[str, Any]) -> Optional[float]:
    retry_after_value = _get_adapter_header_value(headers, "Retry-After")
    if retry_after_value is None:
        return None
    try:
        return max(0.0, float(retry_after_value))
    except Exception:
        return None


def _parse_rate_limit_reset_wait_seconds_from_headers(headers: dict[str, Any]) -> Optional[float]:
    reset_value = _get_adapter_header_value(headers, "X-RateLimit-Reset")
    if reset_value is None:
        return None
    try:
        reset_number = float(reset_value)
    except Exception:
        return None
    if reset_number > 1_000_000_000_000:
        reset_epoch_seconds = reset_number / 1000.0
    else:
        reset_epoch_seconds = reset_number
    return max(0.0, reset_epoch_seconds - time.time())


_XAI_RATE_LIMIT_RESET_HEADERS = {
    "requests": (
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-request",
    ),
    "tokens": (
        "x-ratelimit-reset-tokens",
        "x-ratelimit-reset-token",
    ),
}
_XAI_RATE_LIMIT_GENERIC_RESET_HEADERS = (
    "x-ratelimit-reset",
    "x-rate-limit-reset",
)
_XAI_RATE_LIMIT_DURATION_RE = re.compile(
    r"^(?P<value>[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>ms|s|m|h|d)?$",
    re.IGNORECASE,
)


def _xai_rate_limit_max_wait_seconds() -> float:
    return max(1.0, _resolve_codex_auto_agent_usage_limit_cooldown_max_seconds())


def _parse_xai_rate_limit_reset_wait_seconds(
    value: Any,
    *,
    now_epoch: Optional[float] = None,
) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    current_epoch = time.time() if now_epoch is None else now_epoch
    match = _XAI_RATE_LIMIT_DURATION_RE.fullmatch(text)
    if match is not None:
        try:
            numeric_value = float(match.group("value"))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(numeric_value) or numeric_value < 0:
            return None

        unit = (match.group("unit") or "").lower()
        if unit:
            multiplier = {
                "ms": 0.001,
                "s": 1.0,
                "m": 60.0,
                "h": 3600.0,
                "d": 86400.0,
            }[unit]
            wait_seconds = numeric_value * multiplier
        elif numeric_value >= 1_000_000_000_000:
            wait_seconds = (numeric_value / 1000.0) - current_epoch
        elif numeric_value >= 1_000_000_000:
            wait_seconds = numeric_value - current_epoch
        else:
            # xAI has emitted both epoch timestamps and short duration values.
            # Treat small unitless values as durations; bounded validation below
            # prevents them from becoming durable cooldowns.
            wait_seconds = numeric_value
    else:
        parsed_at: Optional[datetime] = None
        try:
            iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
            parsed_at = datetime.fromisoformat(iso_text)
        except (TypeError, ValueError):
            try:
                parsed_at = parsedate_to_datetime(text)
            except (IndexError, OverflowError, TypeError, ValueError):
                return None
        if parsed_at is None:
            return None
        if parsed_at.tzinfo is None:
            parsed_at = parsed_at.replace(tzinfo=timezone.utc)
        wait_seconds = parsed_at.timestamp() - current_epoch

    if not math.isfinite(wait_seconds) or wait_seconds < 0:
        return None
    if wait_seconds > _xai_rate_limit_max_wait_seconds():
        return None
    return wait_seconds


def _is_xai_rate_limit_candidate(
    exc: Any,
    candidate: Optional[dict[str, Any]],
) -> bool:
    def _normalized_provider(value: Any) -> str:
        return str(getattr(value, "value", value) or "").strip().lower()

    expected_provider = _normalized_provider(_CODEX_AUTO_AGENT_XAI_PROVIDER)
    if isinstance(candidate, Mapping):
        for key in ("provider", "custom_llm_provider", "llm_provider"):
            if _normalized_provider(candidate.get(key)) == expected_provider:
                return True
    for source in (exc, getattr(exc, "response", None)):
        if source is None:
            continue
        for key in ("provider", "custom_llm_provider", "llm_provider"):
            value = source.get(key) if isinstance(source, Mapping) else getattr(source, key, None)
            if _normalized_provider(value) == expected_provider:
                return True
    return False


def _xai_rate_limit_status_code(
    exc: Any,
    candidate: Optional[dict[str, Any]],
) -> Optional[int]:
    for source in (candidate, exc, getattr(exc, "response", None)):
        if source is None:
            continue
        for key in ("status_code", "statusCode", "http_status", "httpStatus"):
            value = source.get(key) if isinstance(source, Mapping) else getattr(source, key, None)
            try:
                if value is not None:
                    return int(value)
            except (TypeError, ValueError):
                continue
    return _extract_adapter_exception_status_code(exc)


def _parse_xai_rate_limit_header_wait_seconds(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
) -> Optional[float]:
    if not _is_xai_rate_limit_candidate(exc, candidate) or _xai_rate_limit_status_code(exc, candidate) != 429:
        return None
    headers = _extract_adapter_upstream_headers(exc)
    now_epoch = time.time()
    retry_after_value = _get_adapter_header_value(headers, "Retry-After")
    if retry_after_value is not None:
        retry_after = _parse_xai_rate_limit_reset_wait_seconds(
            retry_after_value,
            now_epoch=now_epoch,
        )
        if retry_after is not None:
            return max(1.0, retry_after)

    waits_by_scope: dict[str, float] = {}
    for scope, header_names in _XAI_RATE_LIMIT_RESET_HEADERS.items():
        for header_name in header_names:
            reset_value = _get_adapter_header_value(headers, header_name)
            if reset_value is None:
                continue
            wait_seconds = _parse_xai_rate_limit_reset_wait_seconds(
                reset_value,
                now_epoch=now_epoch,
            )
            if wait_seconds is not None:
                waits_by_scope[scope] = wait_seconds
                break
    generic_wait: Optional[float] = None
    for header_name in _XAI_RATE_LIMIT_GENERIC_RESET_HEADERS:
        reset_value = _get_adapter_header_value(headers, header_name)
        if reset_value is None:
            continue
        generic_wait = _parse_xai_rate_limit_reset_wait_seconds(
            reset_value,
            now_epoch=now_epoch,
        )
        if generic_wait is not None:
            break

    error_text = _codex_auto_agent_error_text(exc).lower()
    mentions_tokens = re.search(r"\btoken(?:s)?\b", error_text) is not None
    mentions_requests = re.search(r"\brequest(?:s)?\b", error_text) is not None
    if mentions_tokens and not mentions_requests:
        if "tokens" in waits_by_scope:
            return max(1.0, waits_by_scope["tokens"])
        if generic_wait is not None:
            return max(1.0, generic_wait)
        return None
    if mentions_requests and not mentions_tokens:
        if "requests" in waits_by_scope:
            return max(1.0, waits_by_scope["requests"])
        if generic_wait is not None:
            return max(1.0, generic_wait)
        return None
    # Without an attributable exhausted dimension, wait for both scopes.
    if waits_by_scope:
        return max(1.0, max(waits_by_scope.values()))
    if generic_wait is not None:
        return max(1.0, generic_wait)
    return None


def _extract_embedded_json_payload_candidates(detail: object) -> list[str]:
    """Shared exception-detail JSON/bytes extraction (RR-054 #59)."""
    if isinstance(detail, dict):
        try:
            return [json.dumps(detail)]
        except Exception:
            return [str(detail)]
    if isinstance(detail, bytes):
        detail_text = detail.decode("utf-8", errors="ignore")
    else:
        detail_text = str(detail or "")
    candidates: list[str] = [detail_text]
    brace_start = detail_text.find("{")
    brace_end = detail_text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(detail_text[brace_start : brace_end + 1])
    bracket_start = detail_text.find("[")
    bracket_end = detail_text.rfind("]")
    if bracket_start != -1 and bracket_end > bracket_start:
        candidates.append(detail_text[bracket_start : bracket_end + 1])
    bytes_literal_match = re.search(r'b([\'"]).*', detail_text, re.DOTALL)
    if bytes_literal_match is not None:
        try:
            literal_value = ast.literal_eval(bytes_literal_match.group(0))
            if isinstance(literal_value, bytes):
                candidates.append(literal_value.decode("utf-8", errors="ignore"))
            else:
                candidates.append(str(literal_value))
        except Exception:
            pass
    # openrouter-style ": b'...'" wrappers
    if ": b'" in detail_text or ': b"' in detail_text:
        tail = detail_text.split(": ", 1)[-1].strip()
        if (tail.startswith("b'") and tail.endswith("'")) or (tail.startswith('b"') and tail.endswith('"')):
            try:
                literal_value = ast.literal_eval(tail)
                if isinstance(literal_value, bytes):
                    candidates.append(literal_value.decode("utf-8", errors="ignore"))
                elif isinstance(literal_value, str):
                    candidates.append(literal_value)
            except Exception:
                pass
    return candidates


def _parse_json_payloads_from_text_candidates(
    candidates: list[str],
) -> list[object]:
    parsed_payloads: list[object] = []
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        parsed_payloads.append(parsed)
    return parsed_payloads


def _extract_codex_auto_agent_usage_limit_raw_quota_resets(
    exc: Any,
) -> dict[str, float]:
    """Extract sanitized raw provider reset hints for usage-limit telemetry."""

    def _consume_quota_payload(payload: dict[str, Any], output: dict[str, float]) -> None:
        for source_field, output_field in (
            ("resets_in_seconds", "provider_resets_in_seconds"),
            ("resets_at", "provider_resets_at"),
        ):
            raw_value = payload.get(source_field)
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value) or value <= 0:
                continue
            output[output_field] = value

    reset_hints: dict[str, float] = {}
    for error in _iter_codex_auto_agent_error_blocks(exc):
        if isinstance(error, dict):
            quota_payload = error.get("quota")
            if isinstance(quota_payload, dict):
                _consume_quota_payload(quota_payload, reset_hints)

    detail = _extract_adapter_exception_detail(exc)
    if isinstance(detail, dict):
        quota_payload = detail.get("quota")
        if isinstance(quota_payload, dict):
            _consume_quota_payload(quota_payload, reset_hints)

        nested_error = detail.get("error")
        if isinstance(nested_error, dict):
            nested_quota_payload = nested_error.get("quota")
            if isinstance(nested_quota_payload, dict):
                _consume_quota_payload(nested_quota_payload, reset_hints)

    return reset_hints


# ---------------------------------------------------------------------------
# Provider-neutral exception helpers and retained OpenRouter error shape
# ---------------------------------------------------------------------------


def _extract_adapter_exception_detail(exc: Any) -> Any:
    detail = getattr(exc, "detail", None)
    if detail is not None:
        return detail
    response = getattr(exc, "response", None)
    response_text = getattr(response, "text", None)
    if response_text is not None:
        return response_text
    return getattr(exc, "message", None)


def _extract_adapter_error_payloads(exc: Any) -> list[Any]:
    parsed_payloads: list[Any] = []
    for candidate in (
        getattr(exc, "detail", None),
        getattr(exc, "message", None),
        str(exc),
    ):
        if isinstance(candidate, (dict, list)):
            parsed_payloads.append(candidate)
            continue
        parsed_payloads.extend(
            _parse_json_payloads_from_text_candidates(
                _extract_embedded_json_payload_candidates(candidate)
            )
        )
    return parsed_payloads


def _extract_adapter_exception_status_code(exc: Any) -> Optional[int]:
    from litellm.llms.anthropic.experimental_pass_through.providers.openrouter import (
        error_shape as _openrouter_error_shape,
    )

    for source in (exc, getattr(exc, "response", None)):
        if source is None:
            continue
        for attr in ("status_code", "code"):
            status = _openrouter_error_shape._http_status_code(
                getattr(source, attr, None)
            )
            if status is not None:
                return status
    return _openrouter_error_shape.extract_exception_status_code(
        _OPENROUTER_ERROR_SHAPE_RUNTIME,
        exc,
    )


class _OpenRouterErrorShapeRuntime:
    def extract_embedded_json_payload_candidates(
        self,
        detail: object,
    ) -> list[str]:
        return _extract_embedded_json_payload_candidates(detail)

    def parse_json_payloads_from_text_candidates(
        self,
        candidates: list[str],
    ) -> list[object]:
        return _parse_json_payloads_from_text_candidates(candidates)

    def extract_upstream_headers(self, exc: object) -> dict[str, Any]:
        return _extract_adapter_upstream_headers(exc)

    def parse_retry_after_seconds_from_headers(
        self,
        headers: dict[str, Any],
    ) -> Optional[float]:
        return _parse_retry_after_seconds_from_headers(headers)

    def get_header_value(
        self,
        headers: dict[str, Any],
        header_name: str,
    ) -> Optional[str]:
        return _get_adapter_header_value(headers, header_name)

    def parse_reset_wait_seconds_from_headers(
        self,
        headers: dict[str, Any],
    ) -> Optional[float]:
        return _parse_rate_limit_reset_wait_seconds_from_headers(headers)


_OPENROUTER_ERROR_SHAPE_RUNTIME = _OpenRouterErrorShapeRuntime()
_OPENROUTER_NO_ENDPOINTS_MESSAGE = "no endpoints found for this model"
_OPENROUTER_RETIRED_MODEL_NAMES = frozenset(
    {
        "stealth/ox-alpha",
        "openrouter/stealth/ox-alpha",
    }
)
_OPENROUTER_RETIRED_MODEL_MESSAGE = (
    "thank you for participating in the stealth ox alpha testing period. "
    "this model was zai's glm-5.3 flash."
)


def _extract_openrouter_adapter_raw_message(exc: Any) -> Optional[str]:
    from litellm.llms.anthropic.experimental_pass_through.providers.openrouter import (
        error_shape as _openrouter_error_shape,
    )

    return _openrouter_error_shape.extract_raw_message(
        _OPENROUTER_ERROR_SHAPE_RUNTIME,
        exc,
    )


def _is_openrouter_adapter_provider_raw_error(exc: Any) -> bool:
    from litellm.llms.anthropic.experimental_pass_through.providers.openrouter import (
        error_shape as _openrouter_error_shape,
    )

    return _openrouter_error_shape.is_provider_raw_error(
        _OPENROUTER_ERROR_SHAPE_RUNTIME,
        exc,
    )


def _is_openrouter_adapter_retired_model_error(
    exc: Any,
    *,
    candidate: dict[str, Any],
    status_code: Optional[int],
    raw_message: Optional[str],
) -> bool:
    if (
        status_code != 404
        or candidate.get("model") not in _OPENROUTER_RETIRED_MODEL_NAMES
    ):
        return False
    combined_text = " ".join(
        str(part)
        for part in (
            raw_message,
            getattr(exc, "message", None),
            getattr(exc, "detail", None),
            str(exc),
        )
        if part is not None
    ).casefold()
    return _OPENROUTER_RETIRED_MODEL_MESSAGE in " ".join(combined_text.split())


def _is_openrouter_adapter_model_unavailable_error(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    status_code: Optional[int],
    attempted_provider_call: bool,
) -> bool:
    """Match only captured provider-owned OpenRouter model-unavailable shapes."""
    if (
        not attempted_provider_call
        or not isinstance(candidate, dict)
        or candidate.get("provider") != _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER
        or candidate.get("route_family") != "codex_openrouter_completion_adapter"
    ):
        return False

    if getattr(exc, "_aawm_provider_returned", False) is not True:
        return False
    if _is_openrouter_adapter_provider_raw_error(exc):
        return False

    raw_message = _extract_openrouter_adapter_raw_message(exc)
    exact_messages = (
        raw_message,
        getattr(exc, "message", None),
        str(exc),
    )
    if status_code in {400, 404} and any(
        isinstance(message, str)
        and " ".join(message.split()).casefold() == _OPENROUTER_NO_ENDPOINTS_MESSAGE
        for message in exact_messages
    ):
        return True
    return _is_openrouter_adapter_retired_model_error(
        exc,
        candidate=candidate,
        status_code=status_code,
        raw_message=raw_message,
    )


# ---------------------------------------------------------------------------
# Injected runtime seams (god-module / host dependencies)
# ---------------------------------------------------------------------------
_get_passthrough_handled_http_error_summary: Optional[Callable[..., str]] = None
_is_known_grok_build_usage_balance_exhausted_response: Optional[Callable[..., bool]] = None
_is_known_grok_personal_team_spending_limit_response: Optional[Callable[..., bool]] = None

# Shared constant seams (authoritative in god module)
_CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES: Optional[frozenset[str]] = None
_CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS: Optional[frozenset[str]] = None
_CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS: Optional[frozenset[str]] = None
_CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS: Optional[frozenset[str]] = None
_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_BASE_SECONDS: float = 0.05
_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_MAX_SECONDS: float = 1.0
_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_JITTER_SECONDS: float = 0.05


# Epoch values above this threshold are milliseconds; smaller values are seconds.
_ALIBABA_TOKEN_PLAN_RESET_EPOCH_MILLISECONDS_THRESHOLD = 1_000_000_000_000
# Over-limit and skewed far-future deadlines clamp here. Never unbounded.
ALIBABA_TOKEN_PLAN_EXHAUSTION_MAX_COOLDOWN_SECONDS = 604800.0
_ALIBABA_TOKEN_PLAN_RESET_HEADER_NAMES = (
    "X-RateLimit-Reset",
    "x-ratelimit-reset",
    "x-codex-primary-reset-at",
    "x-codex-secondary-reset-at",
    "x-codex-bengalfox-primary-reset-at",
    "x-codex-bengalfox-secondary-reset-at",
    "x-alibaba-token-plan-reset",
    "x-quota-reset",
)
_ALIBABA_TOKEN_PLAN_OBSERVATION_RESET_ATTRIBUTES = (
    "expected_reset_at",
    "resets_at",
)


def _alibaba_token_plan_epoch_seconds(value: float) -> Optional[float]:
    """Normalize an epoch number. Values above the threshold are milliseconds."""
    if not math.isfinite(value):
        return None
    if value > _ALIBABA_TOKEN_PLAN_RESET_EPOCH_MILLISECONDS_THRESHOLD:
        return value / 1000.0
    return value


def _alibaba_token_plan_positive_wait_seconds(
    wait_seconds: float,
    *,
    max_cooldown_seconds: float,
) -> Optional[float]:
    """Accept a future wait, clamp over-limit, and reject past or zero waits.

    A sub-second positive delta is raised to 1.0 so it does not collapse to
    zero. Exactly zero, negative, and non-finite waits are not a cooldown.
    """
    if not math.isfinite(wait_seconds) or wait_seconds <= 0.0:
        return None
    if wait_seconds < 1.0:
        wait_seconds = 1.0
    if not math.isfinite(max_cooldown_seconds) or max_cooldown_seconds <= 0.0:
        max_cooldown_seconds = ALIBABA_TOKEN_PLAN_EXHAUSTION_MAX_COOLDOWN_SECONDS
    return min(wait_seconds, max_cooldown_seconds)


def _alibaba_token_plan_wait_until_epoch(
    reset_epoch: float,
    *,
    now_epoch: float,
    max_cooldown_seconds: float,
) -> Optional[float]:
    epoch_seconds = _alibaba_token_plan_epoch_seconds(reset_epoch)
    if epoch_seconds is None:
        return None
    return _alibaba_token_plan_positive_wait_seconds(
        epoch_seconds - now_epoch,
        max_cooldown_seconds=max_cooldown_seconds,
    )


def _parse_alibaba_token_plan_retry_after_wait_seconds(
    headers: dict[str, Any],
    *,
    now_epoch: float,
    max_cooldown_seconds: float,
) -> Optional[float]:
    """Parse Retry-After as delta seconds or an RFC 7231 HTTP-date.

    Naive HTTP-dates are treated as UTC. A missing or unparseable value is
    not evidence. Zero and negative deltas fall through to the next source.
    """
    retry_after_value = _get_adapter_header_value(headers, "Retry-After")
    if retry_after_value is None:
        return None
    try:
        delta_seconds = float(retry_after_value)
    except (TypeError, ValueError):
        delta_seconds = None
    if delta_seconds is not None and math.isfinite(delta_seconds):
        return _alibaba_token_plan_positive_wait_seconds(
            delta_seconds,
            max_cooldown_seconds=max_cooldown_seconds,
        )
    try:
        parsed = parsedate_to_datetime(retry_after_value)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return _alibaba_token_plan_positive_wait_seconds(
        parsed.timestamp() - now_epoch,
        max_cooldown_seconds=max_cooldown_seconds,
    )


def _parse_alibaba_token_plan_header_reset_wait_seconds(
    headers: dict[str, Any],
    *,
    now_epoch: float,
    max_cooldown_seconds: float,
) -> Optional[float]:
    """Return the earliest valid future reset among known epoch headers."""
    wait_candidates: list[float] = []
    for header_name in _ALIBABA_TOKEN_PLAN_RESET_HEADER_NAMES:
        reset_value = _get_adapter_header_value(headers, header_name)
        if reset_value is None:
            continue
        try:
            reset_number = float(reset_value)
        except (TypeError, ValueError):
            continue
        wait_seconds = _alibaba_token_plan_wait_until_epoch(
            reset_number,
            now_epoch=now_epoch,
            max_cooldown_seconds=max_cooldown_seconds,
        )
        if wait_seconds is not None:
            wait_candidates.append(wait_seconds)
    if not wait_candidates:
        return None
    return min(wait_candidates)


def _alibaba_token_plan_observation_reset_epoch(exc: Any) -> Optional[float]:
    """Read a normalized window reset carried on the exception, if present."""
    for attribute_name in _ALIBABA_TOKEN_PLAN_OBSERVATION_RESET_ATTRIBUTES:
        raw_value = getattr(exc, attribute_name, None)
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            continue
        epoch_seconds = _alibaba_token_plan_epoch_seconds(float(raw_value))
        if epoch_seconds is not None:
            return epoch_seconds
    return None


def resolve_alibaba_token_plan_exhaustion_cooldown_seconds(
    exc: Any = None,
    *,
    now_epoch: Optional[float] = None,
    observation_reset_epoch: Optional[float] = None,
    max_cooldown_seconds: float = ALIBABA_TOKEN_PLAN_EXHAUSTION_MAX_COOLDOWN_SECONDS,
) -> float:
    """Resolve a deterministic Alibaba exhaustion cooldown from reset evidence.

    Accepted evidence, first valid future deadline wins:

    1. ``Retry-After`` as delta seconds or an RFC 7231 HTTP-date (naive dates
       are UTC).
    2. The earliest valid future epoch reset header (seconds, or milliseconds
       when the value is greater than 1e12).
    3. ``observation_reset_epoch``, or ``expected_reset_at`` / ``resets_at``
       on ``exc`` when that argument is omitted. Same epoch-or-milliseconds
       rule.

    A past, zero, negative, or unparseable candidate falls through to the
    next source. When none remain, the documented fallback is
    ``CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTION_BASE_COOLDOWN_SECONDS``
    (7200). Over-limit evidence and a skewed clock that yields a wait above
    the maximum are clamped to 604800 seconds. The result is never negative
    and never unbounded. The same inputs and ``now_epoch`` always yield the
    same float; this function does not draw jitter.
    """
    resolved_now = time.time() if now_epoch is None else float(now_epoch)
    if not math.isfinite(resolved_now):
        resolved_now = time.time()
    headers = _extract_adapter_upstream_headers(exc)
    retry_after_wait = _parse_alibaba_token_plan_retry_after_wait_seconds(
        headers,
        now_epoch=resolved_now,
        max_cooldown_seconds=max_cooldown_seconds,
    )
    if retry_after_wait is not None:
        return retry_after_wait
    header_reset_wait = _parse_alibaba_token_plan_header_reset_wait_seconds(
        headers,
        now_epoch=resolved_now,
        max_cooldown_seconds=max_cooldown_seconds,
    )
    if header_reset_wait is not None:
        return header_reset_wait
    observed_reset = observation_reset_epoch
    if observed_reset is None and exc is not None:
        observed_reset = _alibaba_token_plan_observation_reset_epoch(exc)
    if isinstance(observed_reset, (int, float)) and not isinstance(observed_reset, bool):
        observation_wait = _alibaba_token_plan_wait_until_epoch(
            float(observed_reset),
            now_epoch=resolved_now,
            max_cooldown_seconds=max_cooldown_seconds,
        )
        if observation_wait is not None:
            return observation_wait
    return _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTION_BASE_COOLDOWN_SECONDS


def _default_resolve_alibaba_token_plan_exhaustion_cooldown_seconds() -> float:
    """No-evidence fallback. Existing no-arg call sites stay deterministic."""
    return resolve_alibaba_token_plan_exhaustion_cooldown_seconds()


_resolve_alibaba_token_plan_exhaustion_cooldown_seconds: Callable[
    [],
    float,
] = _default_resolve_alibaba_token_plan_exhaustion_cooldown_seconds


# Reference to host_globals set by install(); configure updates it too.
_host_globals_ref: dict | None = None


def configure_error_signals_runtime(  # noqa: PLR0915
    *,
    get_passthrough_handled_http_error_summary: Callable[..., str],
    is_known_grok_build_usage_balance_exhausted_response: Callable[..., bool],
    is_known_grok_personal_team_spending_limit_response: Callable[..., bool],
    durable_cooldown_error_classes: frozenset[str],
    capacity_error_tokens: frozenset[str],
    rate_limit_error_tokens: frozenset[str],
    openai_alpha_capacity_error_tokens: frozenset[str] = frozenset(),
    native_grok_backoff_base_seconds: float = 0.05,
    native_grok_backoff_max_seconds: float = 1.0,
    native_grok_backoff_jitter_seconds: float = 0.05,
    resolve_alibaba_token_plan_exhaustion_cooldown_seconds: Optional[
        Callable[[], float]
    ] = None,
) -> None:
    """Bind host dependencies for error-signal extraction and classification."""
    global _get_passthrough_handled_http_error_summary
    global _is_known_grok_build_usage_balance_exhausted_response
    global _is_known_grok_personal_team_spending_limit_response
    global _CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES
    global _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS
    global _CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS
    global _CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS
    global _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_BASE_SECONDS
    global _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_MAX_SECONDS
    global _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_JITTER_SECONDS
    global _resolve_alibaba_token_plan_exhaustion_cooldown_seconds

    _get_passthrough_handled_http_error_summary = get_passthrough_handled_http_error_summary
    _is_known_grok_build_usage_balance_exhausted_response = (
        is_known_grok_build_usage_balance_exhausted_response
    )
    _is_known_grok_personal_team_spending_limit_response = (
        is_known_grok_personal_team_spending_limit_response
    )
    _CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES = durable_cooldown_error_classes
    _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS = capacity_error_tokens
    _CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS = (
        openai_alpha_capacity_error_tokens
    )
    _CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS = rate_limit_error_tokens
    _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_BASE_SECONDS = (
        native_grok_backoff_base_seconds
    )
    _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_MAX_SECONDS = (
        native_grok_backoff_max_seconds
    )
    _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_JITTER_SECONDS = (
        native_grok_backoff_jitter_seconds
    )
    if resolve_alibaba_token_plan_exhaustion_cooldown_seconds is not None:
        _resolve_alibaba_token_plan_exhaustion_cooldown_seconds = (
            resolve_alibaba_token_plan_exhaustion_cooldown_seconds
        )
    # If install() has been called, also update host_globals so rebound
    # functions see the new seam values.
    if _host_globals_ref is not None:
        _mod = globals()
        _host_globals_ref["_get_passthrough_handled_http_error_summary"] = _mod["_get_passthrough_handled_http_error_summary"]
        _host_globals_ref["_is_known_grok_build_usage_balance_exhausted_response"] = _mod["_is_known_grok_build_usage_balance_exhausted_response"]
        _host_globals_ref["_is_known_grok_personal_team_spending_limit_response"] = _mod["_is_known_grok_personal_team_spending_limit_response"]
        _host_globals_ref["_CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES"] = _mod["_CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES"]
        _host_globals_ref["_CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS"] = _mod["_CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS"]
        _host_globals_ref["_CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS"] = _mod["_CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS"]
        _host_globals_ref["_CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS"] = _mod["_CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS"]
        _host_globals_ref["_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_BASE_SECONDS"] = _mod["_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_BASE_SECONDS"]
        _host_globals_ref["_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_MAX_SECONDS"] = _mod["_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_MAX_SECONDS"]
        _host_globals_ref["_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_JITTER_SECONDS"] = _mod["_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_JITTER_SECONDS"]
        _host_globals_ref["_resolve_alibaba_token_plan_exhaustion_cooldown_seconds"] = _mod["_resolve_alibaba_token_plan_exhaustion_cooldown_seconds"]


# ---------------------------------------------------------------------------
# Error text and token extraction
# ---------------------------------------------------------------------------


def _codex_auto_agent_error_text(exc: Any) -> str:
    detail = _extract_adapter_exception_detail(exc)
    if isinstance(detail, bytes):
        detail_text = detail.decode("utf-8", errors="ignore")
    else:
        detail_text = str(detail)
    return " ".join(
        str(part)
        for part in (
            getattr(exc, "message", None),
            getattr(exc, "code", None),
            detail_text,
            str(exc),
        )
        if part is not None
    )


def _add_codex_auto_agent_text_error_tokens(
    tokens: set[str],
    text_lower: str,
) -> None:
    if "grok build usage balance exhausted" in text_lower:
        tokens.add(_CODEX_AUTO_AGENT_GROK_BUILD_USAGE_BALANCE_EXHAUSTED_TOKEN)
    if "personal-team-blocked:spending-limit" in text_lower:
        tokens.add(_CODEX_AUTO_AGENT_GROK_PERSONAL_TEAM_SPENDING_LIMIT_TOKEN)
    if (
        "usage_limit_reached" in text_lower
        or "usage limit" in text_lower
        or "weekly limit" in text_lower
        or "quota exceeded" in text_lower
        or "quota exhausted" in text_lower
        or "quota limit" in text_lower
    ):
        tokens.add("usage_limit_reached")
    if "resource_exhausted" in text_lower or "resource exhausted" in text_lower:
        tokens.add("RESOURCE_EXHAUSTED")
    if "model_capacity_exhausted" in text_lower or "model capacity exhausted" in text_lower:
        tokens.add("MODEL_CAPACITY_EXHAUSTED")
    if "currently experiencing high demand" in text_lower or "experiencing high demand" in text_lower:
        tokens.add("HIGH_DEMAND")
    if "selected model is at capacity" in text_lower or (
        "model is at capacity" in text_lower and "try a different model" in text_lower
    ):
        tokens.add("MODEL_AT_CAPACITY")
    if (
        "server_overloaded" in text_lower
        or "model is overloaded" in text_lower
        or "overloaded_error" in text_lower
    ):
        tokens.add("MODEL_OVERLOADED")
        tokens.add("server_overloaded")
    if "busy upstream" in text_lower or ("upstream" in text_lower and "busy" in text_lower):
        tokens.add("UPSTREAM_BUSY")
    if "rate_limit_exceeded" in text_lower or "rate limit" in text_lower:
        tokens.add("RATE_LIMIT_EXCEEDED")
    if "too many requests" in text_lower:
        tokens.add("429")
        tokens.add("RATE_LIMIT_EXCEEDED")
    if "aawm_codex_auto_agent_candidate_unavailable" in text_lower:
        tokens.add("aawm_codex_auto_agent_candidate_unavailable")
    if "not supported when using codex with a chatgpt account" in text_lower and (
        "model is not supported" in text_lower or " is not supported" in text_lower
    ):
        tokens.add("aawm_codex_auto_agent_candidate_unavailable")
    if "aawm_auto_agent_failed_responses_payload" in text_lower:
        tokens.add("aawm_auto_agent_failed_responses_payload")
    if "aawm_auto_agent_malformed_tool_call_text" in text_lower:
        tokens.add("aawm_auto_agent_malformed_tool_call_text")
    if (
        "permission-denied" in text_lower
        and "content violates usage guidelines" in text_lower
        and "safety_check_type_cyber" in text_lower
    ):
        tokens.add("safety_policy_denied")
    if (
        "error from provider (deepseek)" in text_lower
        and "assistant message with 'tool_calls' must be followed by tool messages" in text_lower
    ) or "insufficient tool messages following tool_calls message" in text_lower:
        tokens.add("DEEPSEEK_TOOL_MESSAGE_MISMATCH")
    if "invalid message provided" in text_lower and "must have non-empty content or tool calls" in text_lower:
        tokens.add("OPENROUTER_INVALID_CHAT_MESSAGE")
    if "invalid tool call provided" in text_lower and "tool arguments must be a stringified json object" in text_lower:
        tokens.add("OPENROUTER_INVALID_TOOL_CALL_ARGUMENTS")


def _extract_codex_auto_agent_error_tokens(exc: Any) -> set[str]:
    tokens: set[str] = set()
    for parsed in _extract_adapter_error_payloads(exc):
        error_blocks: list[dict[str, Any]] = []
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict):
                error_blocks.append(error)
        elif isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and isinstance(item.get("error"), dict):
                    error_blocks.append(item["error"])
        for error in error_blocks:
            for key in ("code", "status", "type"):
                value = error.get(key)
                if isinstance(value, str) and value:
                    tokens.add(value)
                elif isinstance(value, int):
                    tokens.add(str(value))
            details = error.get("details")
            if isinstance(details, list):
                for detail in details:
                    if not isinstance(detail, dict):
                        continue
                    reason = detail.get("reason")
                    if isinstance(reason, str) and reason:
                        tokens.add(reason)
            message = error.get("message")
            if isinstance(message, str) and message:
                lowered = message.lower()
                if "usage_limit_reached" in lowered:
                    tokens.add("usage_limit_reached")
                if "resource_exhausted" in lowered:
                    tokens.add("RESOURCE_EXHAUSTED")
                if "model_capacity_exhausted" in lowered:
                    tokens.add("MODEL_CAPACITY_EXHAUSTED")
    text_lower = _codex_auto_agent_error_text(exc).lower()
    _add_codex_auto_agent_text_error_tokens(tokens, text_lower)
    if _is_openrouter_adapter_provider_raw_error(exc):
        tokens.add("OPENROUTER_PROVIDER_RAW_ERROR")
    return tokens


# ---------------------------------------------------------------------------
# Error class predicates
# ---------------------------------------------------------------------------


def _is_codex_auto_agent_durable_cooldown_error_class(
    error_class: Optional[str],
) -> bool:
    assert _CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES is not None
    return error_class in _CODEX_AUTO_AGENT_DURABLE_COOLDOWN_ERROR_CLASSES


def _is_codex_auto_agent_spark_candidate(candidate: Optional[dict[str, Any]]) -> bool:
    if not isinstance(candidate, dict):
        return False
    return str(candidate.get("model") or "") == _CODEX_AUTO_AGENT_SPARK_MODEL


_CODEX_AUTO_AGENT_NATIVE_GROK_RECOVERY_ROUTE_FAMILIES = frozenset(
    {
        "codex_grok_native_responses_adapter",
        "anthropic_grok_native_responses_adapter",
    }
)


def _is_codex_auto_agent_native_grok_recovery_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    if not isinstance(candidate, dict):
        return False
    if candidate.get("provider") != _CODEX_AUTO_AGENT_XAI_PROVIDER:
        return False
    route_family = str(candidate.get("route_family") or "")
    if route_family not in _CODEX_AUTO_AGENT_NATIVE_GROK_RECOVERY_ROUTE_FAMILIES:
        return False
    return has_grok_native_route_capability(
        candidate.get("model"),
        XAI_NATIVE_GROK_CONTINUATION_RETRY_CAPABILITY,
    )


def _is_codex_auto_agent_grok_4_5_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    """Compatibility facade for the former version-named native predicate."""

    return _is_codex_auto_agent_native_grok_recovery_candidate(candidate)


def _is_codex_auto_agent_native_grok_4_5_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    """Compatibility facade for callers using the former private name."""

    return _is_codex_auto_agent_native_grok_recovery_candidate(candidate)


def _is_codex_auto_agent_xai_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    if not isinstance(candidate, dict):
        return False
    return candidate.get("provider") == _CODEX_AUTO_AGENT_XAI_PROVIDER


def _get_codex_auto_agent_xai_model_unavailable_suffix(
    candidate: Optional[dict[str, Any]],
) -> Optional[str]:
    if not isinstance(candidate, dict):
        return None
    if candidate.get("provider") != _CODEX_AUTO_AGENT_XAI_PROVIDER:
        return None
    route_family = str(candidate.get("route_family") or "")
    if route_family not in _CODEX_AUTO_AGENT_XAI_MODEL_UNAVAILABLE_ROUTE_FAMILIES:
        return None
    model = str(candidate.get("model") or "").strip()
    if route_family == "codex_grok_native_responses_adapter":
        if not model.startswith("xai/"):
            return None
        suffix = model[len("xai/") :].strip()
    else:
        if not model.startswith("oa_xai/"):
            return None
        suffix = model[len("oa_xai/") :].strip()
    return suffix or None


def _is_codex_auto_agent_xai_model_unavailable_response(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool,
) -> bool:
    """Match only the captured provider-returned XAI model-not-found shape."""
    if (
        not attempted_provider_call
        or getattr(exc, "_aawm_provider_returned", False) is not True
        or _extract_adapter_exception_status_code(exc) not in {400, 404}
    ):
        return False
    model_suffix = _get_codex_auto_agent_xai_model_unavailable_suffix(candidate)
    if model_suffix is None:
        return False
    expected_message = f"model not found: {model_suffix}"
    for parsed in _extract_adapter_error_payloads(exc):
        if not isinstance(parsed, dict):
            continue
        error = parsed.get("error")
        if not isinstance(error, dict):
            continue
        if error.get("code") == "not_found" and error.get("message") == expected_message:
            return True
    return False


def _is_codex_auto_agent_cursor_agent_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    return isinstance(candidate, dict) and candidate.get("provider") == "cursor_agent"


_CURSOR_AGENT_CODEX_ROUTE_FAMILY = "codex_cursor_agent_aiserver_adapter"
_CURSOR_AGENT_MODEL_UNAVAILABLE_CODES = frozenset(
    {
        "model_disabled",
        "model_disabled_error",
        "model_absent",
        "model_absent_error",
        "modeldisabled",
        "modeldisablederror",
        "modelabsent",
        "modelabsenterror",
        "model_not_available",
        "model_not_found",
        "model_not_found_error",
        "model_not_published",
        "model_not_supported",
        "model_unavailable",
        "model_unavailable_error",
        "model_unknown",
        "model_unpublished",
        "model_unpublished_error",
        "model_unsupported",
        "model_withdrawn",
        "model_withdrawn_error",
        "modelnotavailable",
        "modelnotfound",
        "modelnotfounderror",
        "modelnotsupported",
        "modelunavailable",
        "modelunavailableerror",
        "modelunknown",
        "modelunpublished",
        "modelunpublishederror",
        "modelunsupported",
        "modelwithdrawn",
        "modelwithdrawnerror",
        "unknown_model",
        "unknown_model_error",
        "unknownmodel",
        "unknownmodelerror",
        "unsupported_model",
        "unsupportedmodel",
    }
)
_CURSOR_AGENT_MODEL_UNAVAILABLE_MESSAGE_PATTERNS = (
    re.compile(
        r"\b(?:unknown|unsupported|unpublished|disabled|unavailable|absent|withdrawn)"
        r"\s+(?:upstream\s+)?model\b"
    ),
    re.compile(
        r"\b(?:upstream\s+)?model\b.{0,96}\b"
        r"(?:unknown|not\s+found|unpublished|disabled|unsupported|"
        r"unavailable|absent|withdrawn|not\s+published|not\s+supported|"
        r"not\s+available|does\s+not\s+exist|has\s+been\s+withdrawn)\b"
    ),
    re.compile(r"\bdoes\s+not\s+exist\b"),
    re.compile(r"\bhas\s+been\s+withdrawn\b"),
)
_CURSOR_AGENT_MODEL_UNAVAILABLE_EXCLUDED_MARKERS = (
    "auth",
    "authentication",
    "authorization",
    "credential",
    "credentials",
    "continuation",
    "endpoint",
    "forbidden",
    "invalid parameter",
    "invalid request",
    "item",
    "malformed",
    "operation",
    "parameter",
    "path",
    "previous_response_id",
    "request",
    "resource",
    "route",
    "session",
    "token",
    "tool",
    "unauthorized",
    "url",
    "wrong endpoint",
)
_CURSOR_AGENT_MODEL_UNAVAILABLE_REJECTED_LABELS = frozenset(
    {
        "api_key_invalid",
        "auth_error",
        "authentication",
        "authentication_error",
        "authorization",
        "authorization_error",
        "continuation",
        "continuation_error",
        "credential_error",
        "endpoint_not_found",
        "forbidden",
        "forbidden_error",
        "invalid_api_key",
        "invalid_credentials",
        "invalid_token",
        "item_not_found",
        "item_not_found_error",
        "malformed_protocol",
        "malformed_route",
        "malformed_response",
        "protocol_error",
        "session_not_found",
        "session_unavailable",
        "unsupported_operation",
        "unsupported_operation_error",
        "unsupported_parameter",
        "unsupported_parameter_error",
        "unauthorized_error",
        "wrong_endpoint",
    }
)
_CURSOR_AGENT_MODEL_ID_FIELDS = frozenset(
    {
        "model",
        "model_id",
        "model_name",
        "requested_model",
        "upstream_model",
    }
)


def _normalize_cursor_agent_error_label(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").casefold()).strip("_")


def _cursor_agent_model_identity_variants(
    candidate: Optional[dict[str, Any]],
) -> frozenset[str]:
    if not isinstance(candidate, dict):
        return frozenset()
    selected_model = candidate.get("model")
    if not isinstance(selected_model, str):
        return frozenset()
    selected_model = selected_model.strip()
    provider_prefix = "cursor_agent/"
    if not selected_model.casefold().startswith(provider_prefix):
        return frozenset()
    model_id = selected_model[len(provider_prefix) :].strip()
    if not model_id:
        return frozenset()
    return frozenset({model_id.casefold(), selected_model.casefold()})


def _cursor_agent_text_mentions_model(
    value: Any,
    *,
    model_variants: frozenset[str],
) -> bool:
    if not isinstance(value, str):
        return False
    normalized_value = " ".join(value.split()).casefold()
    for model_variant in model_variants:
        boundary_chars = (
            r"A-Za-z0-9_.:/-" if "/" in model_variant else r"A-Za-z0-9_.:-"
        )
        if re.search(
            rf"(?<![{boundary_chars}]){re.escape(model_variant)}"
            rf"(?![{boundary_chars}])",
            normalized_value,
        ):
            return True
    return False


def _cursor_agent_error_blocks(error: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    pending: list[Any] = [error]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            blocks.append(value)
            for key in ("context", "data", "details", "metadata"):
                nested = value.get(key)
                if isinstance(nested, (dict, list)):
                    pending.append(nested)
        elif isinstance(value, list):
            pending.extend(value)
    return blocks


def _is_cursor_agent_model_unavailable_error_block(
    error: dict[str, Any],
    *,
    model_variants: frozenset[str],
) -> bool:
    blocks = _cursor_agent_error_blocks(error)
    if not blocks or not model_variants:
        return False

    model_bound = False
    recognized_unavailable_label = False
    message_values: list[str] = []
    for block in blocks:
        for key, value in block.items():
            if key in _CURSOR_AGENT_MODEL_ID_FIELDS and isinstance(value, str):
                if value.strip().casefold() in model_variants:
                    model_bound = True
            if key in {"detail", "message", "reason"} and isinstance(value, str):
                message_values.append(value)
        for key in ("code", "reason", "status", "type"):
            label = _normalize_cursor_agent_error_label(block.get(key))
            if label in _CURSOR_AGENT_MODEL_UNAVAILABLE_CODES:
                recognized_unavailable_label = True
            elif label in _CURSOR_AGENT_MODEL_UNAVAILABLE_REJECTED_LABELS:
                return False

    if not message_values:
        return model_bound and recognized_unavailable_label
    normalized_messages = " ".join(
        " ".join(value.split()).casefold() for value in message_values
    )
    if any(
        re.search(
            rf"(?<![a-z0-9_]){re.escape(marker)}(?![a-z0-9_])",
            normalized_messages,
        )
        for marker in _CURSOR_AGENT_MODEL_UNAVAILABLE_EXCLUDED_MARKERS
    ):
        return False
    for message in message_values:
        if not _cursor_agent_text_mentions_model(
            message,
            model_variants=model_variants,
        ):
            continue
        normalized_message = " ".join(message.split()).casefold()
        if any(
            pattern.search(normalized_message)
            for pattern in _CURSOR_AGENT_MODEL_UNAVAILABLE_MESSAGE_PATTERNS
        ):
            return True
    return model_bound and recognized_unavailable_label


def _is_codex_auto_agent_cursor_agent_model_unavailable_response(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool,
) -> bool:
    """Match only a provider-returned, exact-model Cursor admission failure."""
    if (
        not attempted_provider_call
        or getattr(exc, "_aawm_provider_returned", False) is not True
        or not isinstance(candidate, dict)
        or candidate.get("provider") != "cursor_agent"
        or candidate.get("route_family") != _CURSOR_AGENT_CODEX_ROUTE_FAMILY
        or _extract_adapter_exception_status_code(exc) not in {400, 404}
    ):
        return False
    model_variants = _cursor_agent_model_identity_variants(candidate)
    if not model_variants:
        return False
    return any(
        _is_cursor_agent_model_unavailable_error_block(
            error,
            model_variants=model_variants,
        )
        for error in _iter_codex_auto_agent_error_blocks(exc)
    )


def _is_codex_auto_agent_cursor_agent_provider_terminal_response(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool,
) -> bool:
    status_code = _extract_adapter_exception_status_code(exc)
    return bool(
        attempted_provider_call
        and getattr(exc, "_aawm_provider_returned", False) is True
        and _is_codex_auto_agent_cursor_agent_candidate(candidate)
        and status_code is not None
        and 400 <= status_code < 500
        and status_code not in {408, 429}
    )


# ---------------------------------------------------------------------------
# Kimi code helpers
# ---------------------------------------------------------------------------


def _is_kimi_code_auto_agent_candidate(candidate: Optional[dict[str, Any]]) -> bool:
    return isinstance(candidate, dict) and candidate.get("provider") == _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER


def _get_kimi_code_managed_account_cooldown_key() -> str:
    # Kimi managed-account keys are deliberately UN-tagged (no epoch_tag):
    # they represent account-level quota state that is independent of the
    # routing config generation.  Tagging them would incorrectly reset
    # account-level cooldowns on every config refresh.
    return _codex_auto_agent_candidate_key(
        {
            "provider": _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER,
            "model": _KIMI_CODE_MANAGED_ACCOUNT_COOLDOWN_MODEL,
        },
        _CODEX_AUTO_AGENT_KIMI_CODE_LANE_KEY,
    )


def _get_safe_kimi_code_probe_failure_metadata(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Return only adapter-classifier allowlisted Kimi probe metadata."""

    if not _is_kimi_code_auto_agent_candidate(candidate):
        return None
    raw_metadata = getattr(exc, "kimi_code_probe_failure_metadata", None)
    if not isinstance(raw_metadata, dict):
        return None
    kind = raw_metadata.get("kind")
    scope = raw_metadata.get("scope")
    upstream_id = raw_metadata.get("upstream_id")
    metadata_gate = raw_metadata.get("metadata_gate")
    reset_reason = raw_metadata.get("reset_reason")
    status_code = raw_metadata.get("status_code")
    trace_id = raw_metadata.get("trace_id")
    if (
        kind not in _KIMI_CODE_SAFE_FAILURE_KINDS
        or scope not in _KIMI_CODE_SAFE_FAILURE_SCOPES
        or scope not in _KIMI_CODE_SAFE_FAILURE_SCOPES_BY_KIND.get(kind, ())
        or upstream_id not in _KIMI_CODE_SAFE_UPSTREAM_IDS
        or metadata_gate not in _KIMI_CODE_SAFE_METADATA_GATES
        or reset_reason not in _KIMI_CODE_SAFE_RESET_REASONS
    ):
        return None
    if status_code is not None and (
        not isinstance(status_code, int) or isinstance(status_code, bool) or status_code < 100 or status_code > 599
    ):
        return None
    if trace_id is not None and (
        not isinstance(trace_id, str)
        or len(trace_id) > 256
        or not trace_id
        or any(not (character.isalnum() or character in "._-") for character in trace_id)
    ):
        return None
    return {
        "kind": kind,
        "scope": scope,
        "upstream_id": upstream_id,
        "metadata_gate": metadata_gate,
        "status_code": status_code,
        "trace_id": trace_id,
        "reset_reason": reset_reason,
    }


def _classify_kimi_code_auto_agent_probe_failure(
    metadata: Optional[dict[str, Any]],
) -> Optional[str]:
    if metadata is None:
        return None
    kind = metadata.get("kind")
    scope = metadata.get("scope")
    if scope not in _KIMI_CODE_SAFE_FAILURE_SCOPES_BY_KIND.get(kind, ()):
        return None
    if scope == "managed_account":
        return "kimi_code_managed_account"
    if scope == "candidate":
        return "kimi_code_candidate_failure"
    return "kimi_code_no_cooldown"


def _kimi_code_failure_policy_for_candidate(
    candidate: Optional[dict[str, Any]],
    metadata: Optional[Mapping[str, Any]],
):
    """Return the kind-preserving Kimi policy, or None for any other route.

    The collapsed ``kimi_code_*`` error class is not the policy key. A missing
    or invalid metadata mapping leaves the existing generic cooldown path.
    """

    if not _is_kimi_code_auto_agent_candidate(candidate):
        return None
    if not isinstance(metadata, Mapping):
        return None
    return policy_for_kimi_code_failure(metadata)


def _build_safe_kimi_code_selection_telemetry(
    *,
    alias_model: str,
    candidate: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build an alias-attempt record without copying provider payload details."""

    return {
        "alias": alias_model,
        "candidate": candidate["model"],
        "upstream_id": metadata["upstream_id"],
        "metadata_gate": metadata["metadata_gate"],
        "scope": metadata["scope"],
        "reset_reason": metadata["reset_reason"],
        "kind": metadata["kind"],
        "status_code": metadata["status_code"],
        "trace_id": metadata["trace_id"],
    }


# ---------------------------------------------------------------------------
# Transient internal error classification
# ---------------------------------------------------------------------------


def _is_codex_auto_agent_transient_internal_error_class(
    error_class: Optional[str],
) -> bool:
    # Classifier emits upstream_transient_internal only; do not accept a dead alias.
    return error_class == "upstream_transient_internal"


# ---------------------------------------------------------------------------
# Native Grok continuation transient retry planning
# ---------------------------------------------------------------------------


def _get_codex_auto_agent_native_grok_continuation_transient_max_attempts() -> int:
    """Request-scoped total provider attempts for native Grok continuation retries.

    Independent of alias candidate-pool length and preserved across outer
    candidate-selection re-entry within the same request. Default 8 so bursts
    of 3-6 terminal-event 502s can recover without switching providers.
    """
    raw_value = _clean_codex_auth_value(
        os.getenv(_CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_MAX_ATTEMPTS_ENV)
    )
    if raw_value is None:
        return _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_MAX_ATTEMPTS
    try:
        parsed = int(raw_value)
    except Exception:
        return _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_MAX_ATTEMPTS
    # Conservative clamp: never drop below 6 (live work pool size) and
    # never allow unbounded same-candidate storms.
    return max(6, min(16, parsed))


def _get_codex_auto_agent_native_grok_continuation_transient_backoff_seconds(
    failed_attempt: int,
) -> float:
    """Short exponential backoff with bounded jitter; each delay capped near 1s."""
    attempt_index = max(1, int(failed_attempt))
    base_seconds = min(
        _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_MAX_SECONDS,
        _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_BASE_SECONDS * (2 ** (attempt_index - 1)),
    )
    jitter_cap = min(
        _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_JITTER_SECONDS,
        base_seconds,
    )
    jitter_seconds = random.uniform(0.0, jitter_cap) if jitter_cap > 0 else 0.0
    return min(
        _CODEX_AUTO_AGENT_NATIVE_GROK_CONTINUATION_TRANSIENT_BACKOFF_MAX_SECONDS,
        base_seconds + jitter_seconds,
    )


def _is_codex_auto_agent_native_grok_continuation_transient_retry_eligible(
    *,
    has_continuation_state: bool,
    error_class: Optional[str],
    cooldown_scope: Optional[str],
    is_native_grok_recovery_candidate: Optional[bool] = None,
    is_native_grok_4_5_candidate: Optional[bool] = None,
) -> bool:
    """Whether this failure may consume the native Grok continuation transient budget.

    Deliberately excludes ``candidate_unavailable`` even when a native Grok
    recovery-capable route uses
    cooldown scope ``none`` for that class. Generic probe/credential unavailability
    must not enter the same-candidate 502-style retry budget; only bare transient
    internal failures (``upstream_transient_internal``) are eligible.
    """
    # Keep this allow-list tight: do not treat candidate_unavailable as eligible.
    return bool(
        has_continuation_state
        and cooldown_scope == "none"
        and (
            is_native_grok_recovery_candidate
            if is_native_grok_recovery_candidate is not None
            else is_native_grok_4_5_candidate
        )
        and _is_codex_auto_agent_transient_internal_error_class(error_class)
    )


def _build_codex_auto_agent_native_grok_continuation_retry_metadata(
    *,
    status: str,
    provider_attempt: int,
    max_attempts: int,
    provider: Optional[str],
    model: Optional[str],
    route_family: Optional[str],
    backoff_seconds: Optional[float] = None,
) -> _NativeGrokContinuationRetryMetadata:
    metadata: _NativeGrokContinuationRetryMetadata = {
        "status": status,
        "provider_attempt": int(provider_attempt),
        "max_attempts": int(max_attempts),
        "provider": provider,
        "model": model,
        "route_family": route_family,
    }
    if backoff_seconds is not None:
        metadata["backoff_seconds"] = round(float(backoff_seconds), 3)
    return metadata


def _plan_codex_auto_agent_native_grok_continuation_transient_retry(
    *,
    has_continuation_state: bool,
    error_class: Optional[str],
    cooldown_scope: Optional[str],
    provider_attempt: int,
    provider: Optional[str],
    model: Optional[str],
    route_family: Optional[str],
    max_attempts: Optional[int] = None,
    is_native_grok_recovery_candidate: Optional[bool] = None,
    is_native_grok_4_5_candidate: Optional[bool] = None,
) -> tuple[
    bool,
    Optional[float],
    Optional[_NativeGrokContinuationRetryMetadata],
]:
    """Annotate attempt metadata and decide whether to retry the same candidate.

    ``provider_attempt`` must be the request-scoped total of eligible native Grok
    continuation transient provider attempts so far (not reset on outer
    candidate-selection re-entry). Backoff is only returned when a same-candidate
    retry is scheduled; callers must not sleep after the final failed attempt.
    """
    if not _is_codex_auto_agent_native_grok_continuation_transient_retry_eligible(
        has_continuation_state=has_continuation_state,
        error_class=error_class,
        cooldown_scope=cooldown_scope,
        is_native_grok_recovery_candidate=is_native_grok_recovery_candidate,
        is_native_grok_4_5_candidate=is_native_grok_4_5_candidate,
    ):
        return False, None, None

    resolved_max_attempts = (
        int(max_attempts)
        if max_attempts is not None
        else _get_codex_auto_agent_native_grok_continuation_transient_max_attempts()
    )
    if provider_attempt < resolved_max_attempts:
        backoff_seconds = _get_codex_auto_agent_native_grok_continuation_transient_backoff_seconds(provider_attempt)
        metadata = _build_codex_auto_agent_native_grok_continuation_retry_metadata(
            status="scheduled_same_candidate_retry",
            provider_attempt=provider_attempt,
            max_attempts=resolved_max_attempts,
            provider=provider,
            model=model,
            route_family=route_family,
            backoff_seconds=backoff_seconds,
        )
        return True, backoff_seconds, metadata

    metadata = _build_codex_auto_agent_native_grok_continuation_retry_metadata(
        status="same_candidate_retry_exhausted",
        provider_attempt=provider_attempt,
        max_attempts=resolved_max_attempts,
        provider=provider,
        model=model,
        route_family=route_family,
    )
    return False, None, metadata


# ---------------------------------------------------------------------------
# Cooldown scope derivation
# ---------------------------------------------------------------------------


def _get_codex_auto_agent_cooldown_scope(error_class: Optional[str]) -> str:
    if error_class == _CODEX_AUTO_AGENT_CONTINUATION_STATE_UNAVAILABLE_ERROR_CLASS:
        return "none"
    if error_class == _CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_ERROR_CLASS:
        return "none"
    if _is_codex_auto_agent_durable_cooldown_error_class(error_class):
        return "candidate"
    return "request_local"


def _get_codex_auto_agent_candidate_cooldown_scope(
    error_class: Optional[str],
    *,
    candidate: Optional[dict[str, Any]] = None,
    kimi_failure_metadata: Optional[dict[str, Any]] = None,
) -> str:
    if error_class == _CODEX_AUTO_AGENT_CONTINUATION_STATE_UNAVAILABLE_ERROR_CLASS:
        return "none"
    if error_class == _CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_ERROR_CLASS:
        return "none"
    if error_class == OPENROUTER_CREDIT_EXHAUSTED:
        return "account"
    if (
        error_class == "auth"
        and isinstance(candidate, dict)
        and candidate.get("provider") == _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER
    ):
        return "account"
    if error_class in _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTED_ERROR_CLASSES:
        return "candidate"
    if error_class == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS:
        return "account"
    if _is_opencode_zen_candidate(candidate):
        if error_class in {"upstream_timeout", "upstream_transient_internal", "provider_format_rejected"}:
            return "request_local"
        return "candidate" if error_class in {"candidate_unavailable", "usage_limit_reached", "rate_limited", "capacity_exhausted"} else "none"
    if _is_kimi_code_auto_agent_candidate(candidate):
        kimi_policy = _kimi_code_failure_policy_for_candidate(
            candidate,
            kimi_failure_metadata,
        )
        if kimi_policy is not None:
            return kimi_policy.cooldown_scope
        if (
            error_class == "kimi_code_managed_account"
            and kimi_failure_metadata is not None
            and kimi_failure_metadata.get("scope") == "managed_account"
            and _classify_kimi_code_auto_agent_probe_failure(kimi_failure_metadata)
            == "kimi_code_managed_account"
        ):
            return "managed_account"
        if (
            error_class == "kimi_code_candidate_failure"
            and kimi_failure_metadata is not None
            and kimi_failure_metadata.get("scope") == "candidate"
            and _classify_kimi_code_auto_agent_probe_failure(kimi_failure_metadata)
            == "kimi_code_candidate_failure"
        ):
            return "candidate"
        if error_class == "kimi_code_no_cooldown":
            return "none"
    if (
        error_class == _CODEX_AUTO_AGENT_XAI_MODEL_UNAVAILABLE_ERROR_CLASS
        and _get_codex_auto_agent_xai_model_unavailable_suffix(candidate) is not None
    ):
        return "candidate"
    if error_class == "provider_forbidden":
        return "request_local"
    if error_class == "safety_policy_denied":
        return "request_local"
    if (
        _is_codex_auto_agent_cursor_agent_candidate(candidate)
        and error_class == "provider_terminal_error"
    ):
        return "request_local"
    if _is_codex_auto_agent_cursor_agent_candidate(candidate) and error_class in {
        "upstream_timeout",
        "upstream_transient_internal",
    }:
        return "request_local"
    # Recovery-capable native Grok routes are live. Broad candidate-unavailable probes can still
    # happen on transient/request-shape blips, so do not evict the native
    # candidate from routing. Other xAI alias candidates (Composer, Grok Build,
    # managed OAuth Grok 4.5, etc.) stay request-local so missing/refreshing
    # credentials cannot leave multi-hour Redis candidate cooldowns.
    # Explicit rate-limit / capacity / quota classes still use candidate scope.
    if error_class == "candidate_unavailable" and _is_codex_auto_agent_native_grok_recovery_candidate(candidate):
        return "none"
    if error_class == "candidate_unavailable" and _is_codex_auto_agent_xai_candidate(candidate):
        return "request_local"
    # Recovery-capable native Grok malformed tool-call text remains rejected and can still
    # redispatch in-flight, but must not write a durable candidate cooldown.
    # Composer / Grok Build / non-native candidates keep durable candidate
    # cooldowns for this class.
    if error_class == "malformed_tool_call_text" and _is_codex_auto_agent_native_grok_recovery_candidate(candidate):
        return "request_local"
    if _is_codex_auto_agent_native_grok_recovery_candidate(
        candidate
    ) and _is_codex_auto_agent_transient_internal_error_class(error_class):
        return "none"
    if _is_codex_auto_agent_spark_candidate(candidate) and _is_codex_auto_agent_transient_internal_error_class(
        error_class
    ):
        return "candidate"
    return _get_codex_auto_agent_cooldown_scope(error_class)


# ---------------------------------------------------------------------------
# Grok account quota exhaustion
# ---------------------------------------------------------------------------


def _is_codex_auto_agent_grok_build_usage_balance_exhausted(exc: Any) -> bool:
    assert _is_known_grok_build_usage_balance_exhausted_response is not None
    status_code = _extract_adapter_exception_status_code(exc)
    return _is_known_grok_build_usage_balance_exhausted_response(
        url=httpx.URL(_CODEX_AUTO_AGENT_GROK_BUILD_USAGE_BALANCE_EXHAUSTED_UPSTREAM_URL),
        custom_llm_provider=litellm.LlmProviders.XAI.value,
        status_code=status_code,
        exc=exc,
    )


def _is_codex_auto_agent_grok_personal_team_spending_limit(exc: Any) -> bool:
    assert _is_known_grok_personal_team_spending_limit_response is not None
    status_code = _extract_adapter_exception_status_code(exc)
    return _is_known_grok_personal_team_spending_limit_response(
        url=httpx.URL(_CODEX_AUTO_AGENT_GROK_BUILD_USAGE_BALANCE_EXHAUSTED_UPSTREAM_URL),
        custom_llm_provider=litellm.LlmProviders.XAI.value,
        status_code=status_code,
        exc=exc,
    )


def _is_codex_auto_agent_grok_account_quota_candidate(
    candidate: Optional[dict[str, Any]],
) -> bool:
    if not isinstance(candidate, dict):
        return False
    if candidate.get("provider") != _CODEX_AUTO_AGENT_XAI_PROVIDER:
        return False
    route_family = str(candidate.get("route_family") or "")
    return route_family in {
        "codex_grok_native_responses_adapter",
        "codex_xai_oauth_responses_adapter",
        "anthropic_grok_native_responses_adapter",
        "anthropic_xai_oauth_responses_adapter",
    }


def _get_codex_auto_agent_grok_account_quota_lane_cooldown_key(
    candidate: Payload,
    lane_key: Optional[str],
) -> Optional[str]:
    if not lane_key or not _is_codex_auto_agent_grok_account_quota_candidate(candidate):
        return None
    return f"{candidate.get('provider')}:__account_quota__:{lane_key}"


def _is_codex_auto_agent_grok_account_quota_exhaustion(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
) -> bool:
    if not (
        _is_codex_auto_agent_grok_build_usage_balance_exhausted(exc)
        or _is_codex_auto_agent_grok_personal_team_spending_limit(exc)
    ):
        return False
    if candidate is None:
        return True
    return _is_codex_auto_agent_grok_account_quota_candidate(candidate)


# ---------------------------------------------------------------------------
# Retryable exhaustion classification
# ---------------------------------------------------------------------------


_CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_ERROR_CLASS = (
    "candidate_deterministically_ineligible"
)
_CURSOR_SESSION_CONTINUATION_FAILURE_MARKER = (
    "_cursor_session_continuation_failure"
)
_CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_ERROR_CODE = (
    "aawm_codex_auto_agent_candidate_ineligible"
)
_CURSOR_REPLAY_STATE_BOUND_EXCEEDED_ERROR_CODE = (
    "cursor_replay_state_bound_exceeded"
)
_CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_REASONS = frozenset(
    {
        "retired",
        "disabled",
        "unsupported",
        "contract_incompatible",
        "preflight_skipped",
    }
)


def _is_codex_auto_agent_candidate_deterministically_ineligible(exc: Any) -> bool:
    detail = getattr(exc, "detail", None)
    detail_error = detail.get("error") if isinstance(detail, dict) else None
    detail_code = (
        detail_error.get("code")
        if isinstance(detail_error, dict)
        else None
    )
    return bool(
        getattr(exc, "candidate_status", None) == "ineligible"
        and getattr(exc, "ineligibility_reason", None)
        in _CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_REASONS
        and (
            getattr(exc, "code", None)
            == _CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_ERROR_CODE
            or (
                detail_code
                in (
                    _CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_ERROR_CODE,
                    _CURSOR_REPLAY_STATE_BOUND_EXCEEDED_ERROR_CODE,
                )
            )
        )
    )


def _is_codex_auto_agent_continuation_state_unavailable(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
) -> bool:
    """Recognize the explicit Cursor-owned retained-session failure signal."""
    return bool(
        _is_codex_auto_agent_cursor_agent_candidate(candidate)
        and getattr(exc, _CURSOR_SESSION_CONTINUATION_FAILURE_MARKER, False)
    )


_ALIBABA_TOKEN_PLAN_UNSUPPORTED_MODEL_ERROR_CODES = frozenset(
    {
        "ModelNotFound",
        "ModelNotSupported",
        "UnsupportedModel",
        "model_not_found",
        "model_not_supported",
        "InvalidParameter.Model",
    }
)

_ALIBABA_TOKEN_PLAN_UNSUPPORTED_MODEL_MESSAGE_MARKERS = (
    "model not exist",
    "model does not exist",
    "model is not supported",
    "model not supported",
    "unsupported model",
    "has been withdrawn",
)


def _is_alibaba_token_plan_unsupported_model_response(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
) -> bool:
    """Detect a structured Alibaba Token Plan unsupported/withdrawn-model rejection.

    Both conditions are mandatory:

    1. Trusted Alibaba provider attribution: the failed *candidate* must be
       the Alibaba Token Plan provider, the provider call must have been
       attempted, and the exception must carry the provider-return marker. A
       local exception or another provider's ``ModelNotFound``-style error
       never matches.
    2. A structured error payload: a structured error block carrying a known
       Alibaba model-admission error code, or a structured error message
       that names the model as unsupported/unknown/withdrawn. Free-form
       local exception text (e.g. a local ``ValueError``) never matches.

    The provider status must be 400 or 404. Generic capacity, auth, or
    request-shape errors never match here, so programming and configuration
    errors are not hidden behind candidate classification.
    """
    if not isinstance(candidate, dict):
        return False
    if (
        not attempted_provider_call
        or getattr(exc, "_aawm_provider_returned", False) is not True
        or candidate.get("provider")
        != _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER
        or _extract_adapter_exception_status_code(exc) not in {400, 404}
    ):
        return False
    selected_model = str(candidate.get("model") or "").strip()
    if not selected_model:
        return False
    selected_model_id = selected_model
    provider_prefix = f"{_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER}/"
    if selected_model_id.casefold().startswith(provider_prefix.casefold()):
        selected_model_id = selected_model_id[len(provider_prefix) :]
    if not selected_model_id or "/" in selected_model_id:
        return False
    selected_model_variants = (
        selected_model.casefold(),
        selected_model_id.casefold(),
    )

    error_blocks = _iter_codex_auto_agent_error_blocks(exc)
    if not error_blocks:
        return False

    for error in error_blocks:
        error_code = error.get("code") or error.get("status")
        if (
            isinstance(error_code, str)
            and error_code in _ALIBABA_TOKEN_PLAN_UNSUPPORTED_MODEL_ERROR_CODES
        ):
            return True
        message = error.get("message")
        if not isinstance(message, str):
            continue
        message_lower = message.lower()
        if "model" not in message_lower:
            continue
        if not any(
            marker in message_lower
            for marker in _ALIBABA_TOKEN_PLAN_UNSUPPORTED_MODEL_MESSAGE_MARKERS
        ):
            continue
        if any(
            re.search(
                r"(?<![A-Za-z0-9_.-])"
                + re.escape(model_variant)
                + r"(?![A-Za-z0-9_.-])",
                message_lower,
            )
            for model_variant in selected_model_variants
        ):
            return True
    return False


_NVIDIA_COMPLETION_ADAPTER_ROUTE_FAMILY = "codex_nvidia_completion_adapter"
_NVIDIA_MODEL_DOES_NOT_EXIST_RE = re.compile(
    r"\AThe model '([^']+)' does not exist\Z"
)
_NVIDIA_MODEL_RETIRED_RE = re.compile(
    r"\AThe model '([^']+)' has reached its end of life on\s*"
    r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))?"
    r"(?:\b.*)?\Z",
    re.IGNORECASE,
)


def _is_nvidia_completion_adapter_model_unavailable_response(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
) -> bool:
    """Detect an exact, provider-returned NVIDIA model-admission rejection."""
    provider_returned = getattr(exc, "_aawm_provider_returned", False) is True
    provider_body = getattr(exc, "body", None)
    response = getattr(exc, "response", None)
    try:
        response_text = getattr(response, "text", None)
    except Exception:
        response_text = None
    provider_payload_available = provider_body is not None or bool(
        isinstance(response_text, str) and response_text.strip()
    )
    if (
        not attempted_provider_call
        or (
            not provider_returned
            and not (
                str(getattr(exc, "llm_provider", "") or "").casefold()
                == "nvidia_nim"
                and provider_payload_available
            )
        )
        or not isinstance(candidate, dict)
        or candidate.get("provider") != _CODEX_AUTO_AGENT_NVIDIA_PROVIDER
        or candidate.get("route_family") != _NVIDIA_COMPLETION_ADAPTER_ROUTE_FAMILY
        or _extract_adapter_exception_status_code(exc) not in {400, 404, 410}
    ):
        return False
    status_code = _extract_adapter_exception_status_code(exc)

    selected_model = candidate.get("model")
    if not isinstance(selected_model, str):
        return False
    selected_model = selected_model.strip()
    provider_prefix = f"{_CODEX_AUTO_AGENT_NVIDIA_PROVIDER}/"
    if not selected_model.casefold().startswith(provider_prefix.casefold()):
        return False
    selected_model_id = selected_model[len(provider_prefix) :].strip()
    if not selected_model_id:
        return False

    selected_model_variants = {
        selected_model,
        selected_model_id,
    }
    normalized_upstream_model = _nvidia_completion_adapter_upstream_model(
        selected_model
    )
    if normalized_upstream_model:
        selected_model_variants.add(normalized_upstream_model)
        selected_model_variants.add(
            f"{_CODEX_AUTO_AGENT_NVIDIA_PROVIDER}/{normalized_upstream_model}"
        )

    messages: list[str] = []

    def _collect_messages(payload: Any) -> None:
        if isinstance(payload, bytes):
            _collect_messages(payload.decode("utf-8", errors="ignore"))
            return
        if isinstance(payload, str):
            stripped = payload.strip()
            if stripped:
                messages.append(stripped)
                for parsed in _parse_json_payloads_from_text_candidates([payload]):
                    _collect_messages(parsed)
            return
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                _collect_messages(error.get("message"))
            elif isinstance(error, (str, bytes)):
                _collect_messages(error)
            _collect_messages(
                [
                    payload.get("message"),
                    payload.get("detail")
                    if status_code == 410 and payload.get("status") == status_code
                    else None,
                ]
            )
            return
        if isinstance(payload, list):
            for item in payload:
                _collect_messages(item)

    for error in _iter_codex_auto_agent_error_blocks(exc):
        _collect_messages(error.get("message"))
    if provider_returned:
        _collect_messages(getattr(exc, "detail", None))
        _collect_messages(getattr(exc, "message", None))
    _collect_messages(provider_body)
    _collect_messages(response_text)

    for message in messages:
        matcher = (
            _NVIDIA_MODEL_RETIRED_RE
            if status_code == 410
            else _NVIDIA_MODEL_DOES_NOT_EXIST_RE
        )
        match = matcher.fullmatch(message)
        if match is not None and match.group(1) in selected_model_variants:
            return True
    return False


_OPENCODE_ZEN_CODEX_ROUTE_FAMILY = "codex_opencode_zen_adapter"

_OPENCODE_ZEN_ROUTE_FAMILIES = frozenset({
    _OPENCODE_ZEN_CODEX_ROUTE_FAMILY,
    "anthropic_opencode_zen_responses_adapter",
    "anthropic_opencode_zen_completion_adapter",
})


def _is_opencode_zen_candidate(candidate: Any) -> bool:
    return isinstance(candidate, dict) and candidate.get("provider") == _CODEX_AUTO_AGENT_OPENCODE_PROVIDER and candidate.get("route_family") in _OPENCODE_ZEN_ROUTE_FAMILIES


def _opencode_zen_exception_is_provider_attributed(exc: Any) -> bool:
    """Require stamps set at the Zen provider boundary.

    Existence or class of ``exc.response`` is not provenance: SDK constructors
    such as ``litellm.RateLimitError(..., response=None)`` still attach a
    synthetic ``httpx.Response``. Numeric/string status is also not provenance.
    """
    return (
        getattr(exc, "_aawm_provider_returned", False) is True
        or getattr(exc, "provider_returned", False) is True
    )


def _opencode_zen_classification_source(exc: Any) -> Any:
    """Prefer the original exception when a translation wrapper has no cached result."""
    current = exc
    seen: set[int] = set()
    while True:
        if _opencode_zen_exception_is_provider_attributed(current):
            return current
        cause = getattr(current, "__cause__", None)
        if not isinstance(cause, BaseException) or id(cause) in seen:
            return current
        seen.add(id(current))
        current = cause


def _opencode_zen_error_blocks(exc: Any) -> list[dict[str, Any]]:
    """Read SDK bodies and HTTP error responses in addition to proxy detail."""
    blocks = _iter_codex_auto_agent_error_blocks(exc)
    payloads = [getattr(exc, "body", None)]
    response = getattr(exc, "response", None)
    if isinstance(response, httpx.Response):
        try:
            payloads.append(response.json())
        except (ValueError, httpx.ResponseNotRead):
            pass
    for payload in payloads:
        if isinstance(payload, dict):
            error = payload.get("error", payload)
            if isinstance(error, dict):
                blocks.append(error)
    return blocks


def classify_opencode_zen_failure(
    exc: Any, *, candidate: Optional[dict[str, Any]] = None,
    route: Literal["direct", "alias"] = "direct",
    attempted_provider_call: bool = True,
) -> ZenFailure:
    """Extract only error fields; never infer HTTP status from exception prose.

    Called by the Zen runtime (which establishes provider identity) or after the
    alias candidate guard. Cached results retain original status and provenance
    through sanitized exception translation.
    """
    cached = getattr(exc, "_aawm_zen_failure", None)
    if isinstance(cached, ZenFailure) and cached.route == route and attempted_provider_call:
        return cached
    source = _opencode_zen_classification_source(exc)
    cached_source = getattr(source, "_aawm_zen_failure", None)
    if (
        source is not exc
        and isinstance(cached_source, ZenFailure)
        and cached_source.route == route
        and attempted_provider_call
    ):
        return cached_source
    status_code = None
    for status_source in (source, getattr(source, "response", None)):
        for name in ("status_code", "code"):
            value = getattr(status_source, name, None)
            if isinstance(value, str) and value.isascii() and value.isdigit():
                value = int(value)
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and 400 <= value <= 599
            ):
                status_code = value
                break
        if status_code is not None:
            break
    upstream = attempted_provider_call and getattr(source, "attempted_provider_call", True) is not False and (
        _opencode_zen_exception_is_provider_attributed(source)
    )
    origin = "upstream" if upstream else "client" if not attempted_provider_call or getattr(source, "attempted_provider_call", None) is False else "unknown"
    parts = []
    for block in _opencode_zen_error_blocks(source):
        for key in ("message", "code", "type", "reason", "name"):
            value = block.get(key)
            if isinstance(value, str):
                parts.append(value)
    for key in ("message", "code", "type"):
        value = getattr(source, key, None)
        if isinstance(value, str):
            parts.append(value)
    detail = getattr(source, "detail", None)
    if isinstance(detail, str):
        parts.append(detail)
    elif isinstance(detail, dict) and isinstance(detail.get("error"), str):
        parts.append(detail["error"])
    model_unavailable = _is_opencode_zen_unavailable_model_response(
        source, candidate=candidate, attempted_provider_call=attempted_provider_call,
    )
    headers = _extract_adapter_upstream_headers(source) if upstream else {}
    # Parse only bounded numeric Retry-After, matching the direct Zen contract.
    raw_retry = _get_adapter_header_value(headers, "Retry-After")
    try:
        retry_after = float(raw_retry) if raw_retry is not None else None
    except (TypeError, ValueError, OverflowError):
        retry_after = None
    raw_reset = _get_adapter_header_value(headers, "X-RateLimit-Reset")
    try:
        reset_number = float(raw_reset) if raw_reset is not None else None
    except (TypeError, ValueError, OverflowError):
        reset_number = None
    reset_after = (
        _parse_rate_limit_reset_wait_seconds_from_headers(headers)
        if reset_number is not None and math.isfinite(reset_number) and reset_number >= 0
        else None
    )
    return _classification.classify_zen_failure(
        status_code=status_code, message=" ".join(parts), origin=origin, route=route,
        model_unavailable=model_unavailable, retry_after_seconds=retry_after,
        reset_after_seconds=reset_after,
    )


def _opencode_zen_alias_failure(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
) -> Optional[ZenFailure]:
    """Return provider-attributed Zen policy. Skip origin=unknown wrappers."""
    # The provider runtime attaches a typed, provider-attributed failure when
    # it translates a Zen response for an alias candidate.  Later retry and
    # terminalization paths can receive that translated exception without the
    # candidate object (for example, after a streaming wrapper has yielded the
    # exception).  Preserve the trusted classification in that case; do not
    # infer Zen provenance from an untyped 429 or from exception text.
    cached = getattr(exc, "_aawm_zen_failure", None)
    if (
        isinstance(cached, ZenFailure)
        and cached.route == "alias"
        and cached.origin == "upstream"
        and attempted_provider_call
    ):
        return cached
    if not _is_opencode_zen_candidate(candidate):
        return None
    failure = classify_opencode_zen_failure(
        exc,
        candidate=candidate,
        route="alias",
        attempted_provider_call=attempted_provider_call,
    )
    if failure.origin != "upstream":
        return None
    try:
        setattr(exc, "_aawm_zen_failure", failure)
    except (AttributeError, TypeError):
        pass
    if failure.scope == "account":
        from .lane_keys import (
            selected_zen_account_sentinel,
            stamp_zen_account_sentinel,
        )

        stamp_zen_account_sentinel(exc, selected_zen_account_sentinel())
    return failure


_OPENCODE_ZEN_MODEL_UNAVAILABLE_MESSAGE_MARKERS = (
    "model is disabled",
    "model disabled",
    "model is unavailable",
    "model unavailable",
    "model is not available",
    "model not available",
    "model isn't available",
    "model is not enabled",
    "model not enabled",
    "model is unpublished",
    "model unpublished",
    "model is not published",
    "model not published",
    "model isn't published",
    "model is not yet published",
    "model not yet published",
    "model has not been published",
    "model has been unpublished",
    "model was unpublished",
)
_OPENCODE_ZEN_MODEL_UNAVAILABLE_EXCLUDED_MARKERS = (
    "billing",
    "payment",
    "credit",
    "balance",
    "quota",
    "spending",
    "subscription",
    "funds",
    "token",
    "authentication",
    "authorization",
    "unauthorized",
    "forbidden",
    "invalid api key",
    "api key",
    "credential",
    "endpoint",
    "unsupported",
    "not found",
    "does not exist",
    "invalid request",
    "payload",
    "tool call",
    "wire format",
    "content type",
    "malformed",
)
_OPENCODE_ZEN_REJECTED_ERROR_LABELS = frozenset(
    {
        "autherror",
        "authenticationerror",
        "authorizationerror",
        "billingerror",
        "credentialerror",
        "endpointnotfound",
        "forbidden",
        "invalidapikey",
        "invalidpayload",
        "modelnotfound",
        "modelnotfounderror",
        "paymenterror",
        "paymentrequired",
        "providermodelnotfounderror",
        "unauthorized",
        "unsupportedmodel",
        "unsupportedwireformat",
        "wrongendpoint",
    }
)
_OPENCODE_ZEN_MODEL_ID_FIELDS = frozenset(
    {
        "model",
        "model_id",
        "model_name",
        "model_name_or_id",
        "requested_model",
        "upstream_model",
    }
)


def _opencode_zen_model_identity_variants(model: Any) -> frozenset[str]:
    normalized_model = str(model or "").strip().casefold()
    if not normalized_model:
        return frozenset()
    variants = {normalized_model}
    for prefix in (
        f"{_CODEX_AUTO_AGENT_OPENCODE_PROVIDER}/",
        "opencode/",
        "opencode-zen/",
        "zen/",
    ):
        if normalized_model.startswith(prefix):
            model_id = normalized_model[len(prefix) :]
            if model_id:
                variants.add(model_id)
            break
    return frozenset(variants)


def _opencode_zen_error_block_mentions_model(
    error: dict[str, Any],
    *,
    model_variants: frozenset[str],
) -> bool:
    if not model_variants:
        return False
    pending: list[Any] = [error]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            for key, nested_value in value.items():
                if key in _OPENCODE_ZEN_MODEL_ID_FIELDS and isinstance(
                    nested_value, str
                ):
                    if (
                        _opencode_zen_model_identity_variants(nested_value)
                        & model_variants
                    ):
                        return True
                elif key in {"details", "metadata", "data", "context"}:
                    pending.append(nested_value)
            continue
        if isinstance(value, list):
            pending.extend(value)
    return False


def _opencode_zen_message_mentions_model(
    message: str,
    *,
    model_variants: frozenset[str],
) -> bool:
    message_lower = message.casefold()
    return any(
        re.search(
            r"(?<![A-Za-z0-9_.-])"
            + re.escape(model_variant)
            + r"(?![A-Za-z0-9_.-])",
            message_lower,
        )
        for model_variant in model_variants
    )


def _opencode_zen_error_has_rejected_label(
    exc: Any,
    error: dict[str, Any],
) -> bool:
    for value in (
        error.get("code"),
        error.get("type"),
        error.get("reason"),
        getattr(exc, "code", None),
        getattr(exc, "type", None),
    ):
        if value is None:
            continue
        value_lower = str(value).casefold()
        compact_value = re.sub(r"[^a-z0-9]", "", value_lower)
        if compact_value in _OPENCODE_ZEN_REJECTED_ERROR_LABELS or any(
            marker in value_lower
            for marker in _OPENCODE_ZEN_MODEL_UNAVAILABLE_EXCLUDED_MARKERS
        ):
            return True
    return False


def _is_opencode_zen_unavailable_model_response(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
) -> bool:
    """Detect provider-returned OpenCode Zen model-admission failures.

    OpenCode Zen is eligible for candidate cooldown only when a Codex
    ``codex_opencode_zen_adapter`` attempt returned HTTP 400/404 and the
    structured provider error both describes an unpublished/disabled model and
    binds that error to the configured model. Local validation and generic
    model-not-found, billing, auth, payload, and endpoint errors remain
    terminal.
    """
    if (
        not attempted_provider_call
        or not _opencode_zen_exception_is_provider_attributed(exc)
        or not isinstance(candidate, dict)
        or candidate.get("provider") != _CODEX_AUTO_AGENT_OPENCODE_PROVIDER
        or candidate.get("route_family") not in _OPENCODE_ZEN_ROUTE_FAMILIES
        or _extract_adapter_exception_status_code(exc) not in {400, 404}
    ):
        return False
    model_variants = _opencode_zen_model_identity_variants(candidate.get("model"))
    if not model_variants:
        return False
    for error in _opencode_zen_error_blocks(exc):
        message = error.get("message")
        if not isinstance(message, str):
            continue
        message_lower = message.casefold()
        if _opencode_zen_error_has_rejected_label(exc, error) or any(
            marker in message_lower
            for marker in _OPENCODE_ZEN_MODEL_UNAVAILABLE_EXCLUDED_MARKERS
        ):
            continue
        if not any(
            marker in message_lower
            for marker in _OPENCODE_ZEN_MODEL_UNAVAILABLE_MESSAGE_MARKERS
        ):
            continue
        if _opencode_zen_error_block_mentions_model(
            error,
            model_variants=model_variants,
        ) or _opencode_zen_message_mentions_model(
            message,
            model_variants=model_variants,
        ):
            return True
    return False


def _match_codex_auto_agent_provider_attributed_model_unavailable(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
) -> Optional[ProviderAttributedModelUnavailableMatch]:
    """Match the shared provider-attributed model-unavailable contract."""
    if not isinstance(candidate, dict):
        return None
    provider = candidate.get("provider")
    if (
        not isinstance(provider, str)
        or not provider.strip()
        or not attempted_provider_call
    ):
        return None
    status_code = _extract_adapter_exception_status_code(exc)
    if status_code == 410:
        if not _is_nvidia_completion_adapter_model_unavailable_response(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        ):
            return None
        return ProviderAttributedModelUnavailableMatch(
            provider=provider,
            status_code=status_code,
        )
    if getattr(exc, "_aawm_provider_returned", False) is not True:
        return None
    if status_code not in {400, 404}:
        return None

    if _is_codex_auto_agent_cursor_agent_model_unavailable_response(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return ProviderAttributedModelUnavailableMatch(
            provider=provider,
            status_code=int(status_code),
        )
    if _is_alibaba_token_plan_unsupported_model_response(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return ProviderAttributedModelUnavailableMatch(
            provider=provider,
            status_code=int(status_code),
        )
    if _is_codex_auto_agent_xai_model_unavailable_response(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return ProviderAttributedModelUnavailableMatch(
            provider=provider,
            status_code=int(status_code),
            error_class=_CODEX_AUTO_AGENT_XAI_MODEL_UNAVAILABLE_ERROR_CLASS,
        )
    if _is_nvidia_completion_adapter_model_unavailable_response(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return ProviderAttributedModelUnavailableMatch(
            provider=provider,
            status_code=int(status_code),
        )
    if _is_opencode_zen_unavailable_model_response(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return ProviderAttributedModelUnavailableMatch(
            provider=provider,
            status_code=int(status_code),
        )
    return None


_ALIBABA_TOKEN_PLAN_FIVE_HOUR_EXHAUSTION_MESSAGE_MARKERS = (
    "token-plan 5-hour quota has been exhausted",
    "token-plan five-hour quota has been exhausted",
    "five-hour token quota is exhausted",
    "five hour token quota is exhausted",
    "5-hour token quota is exhausted",
    "5h token quota is exhausted",
    "five-hour quota is exhausted",
    "five hour quota is exhausted",
    "5-hour quota is exhausted",
    "5h quota is exhausted",
)
_ALIBABA_TOKEN_PLAN_WEEKLY_EXHAUSTION_MESSAGE_MARKERS = (
    "token-plan 1-week quota has been exhausted",
    "token-plan one-week quota has been exhausted",
    "weekly token quota is exhausted",
    "1-week token quota is exhausted",
    "one-week token quota is exhausted",
    "7-day token quota is exhausted",
    "weekly quota is exhausted",
    "1-week quota is exhausted",
    "one-week quota is exhausted",
    "7-day quota is exhausted",
)


def _classify_alibaba_token_plan_quota_exhaustion_response(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
) -> Optional[str]:
    """Classify confirmed provider-attributed Token Plan quota exhaustion.

    Matching requires Alibaba attribution, explicit provider-attempt evidence,
    and a structured upstream error message. Ambiguous Alibaba 429 text
    deliberately falls through to generic rate-limit handling.
    """
    provider_returned = bool(getattr(exc, "_aawm_provider_returned", False))
    if (
        not attempted_provider_call
        or not provider_returned
        or not isinstance(candidate, dict)
    ):
        return None
    if candidate.get("provider") != _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER:
        return None
    error_blocks = _iter_codex_auto_agent_error_blocks(exc)
    if not error_blocks:
        return None
    for error in error_blocks:
        message = error.get("message")
        if not isinstance(message, str):
            continue
        message_lower = message.lower()
        if any(
            marker in message_lower
            for marker in _ALIBABA_TOKEN_PLAN_FIVE_HOUR_EXHAUSTION_MESSAGE_MARKERS
        ):
            return _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_FIVE_HOUR_EXHAUSTED_ERROR_CLASS
        if any(
            marker in message_lower
            for marker in _ALIBABA_TOKEN_PLAN_WEEKLY_EXHAUSTION_MESSAGE_MARKERS
        ):
            return _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_WEEKLY_EXHAUSTED_ERROR_CLASS
    return None


# Exact OpenAI Responses provider text for missing reasoning items when
# store=false. Match only after upstream returns this shape; never validate
# proactively. Item ids are the Responses reasoning/item form ``rs_...``.
_OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_PREFIX_RE = (
    r"Item with id '(rs_[A-Za-z0-9_-]+)' not found\. "
)
_OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_400_SUFFIX_RE = (
    r"(?:"
    r"Items are not persisted when store is set to false\."
    r"|Items are not persisted when store is set to false\. "
    r"Try again with store set to true\."
    r")"
)
_OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_404_SUFFIX_RE = (
    r"Items are not persisted when `store` is set to false\. "
    r"Try again with `store` set to true, or remove this item from your input\."
)
_OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_RE_BY_STATUS = {
    400: re.compile(
        _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_PREFIX_RE
        + _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_400_SUFFIX_RE
    ),
    404: re.compile(
        _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_PREFIX_RE
        + _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_404_SUFFIX_RE
    ),
}
_OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_RE = re.compile(
    _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_PREFIX_RE
    + "(?:"
    + _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_400_SUFFIX_RE
    + "|"
    + _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_404_SUFFIX_RE
    + ")"
)
_OPENAI_RESPONSES_ENDPOINT_PATHS = frozenset(
    {
        "/responses",
        "/v1/responses",
        "/openai/responses",
        "/openai/v1/responses",
        "/openai_passthrough/responses",
        "/openai_passthrough/v1/responses",
    }
)


def _is_openai_responses_endpoint(endpoint: Any) -> bool:
    if not isinstance(endpoint, str) or not endpoint.strip():
        return False
    try:
        normalized_path = httpx.URL(endpoint).path.rstrip("/")
    except Exception:
        return False
    if not normalized_path.startswith("/"):
        normalized_path = "/" + normalized_path
    return normalized_path in _OPENAI_RESPONSES_ENDPOINT_PATHS


def _openai_responses_unpersisted_item_not_found_message(exc: Any) -> Optional[str]:
    """Return the exact structured provider message text, else None."""
    message_re = _OPENAI_RESPONSES_UNPERSISTED_ITEM_NOT_FOUND_RE_BY_STATUS.get(
        _extract_adapter_exception_status_code(exc)
    )
    if message_re is None:
        return None
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        payloads: list[object] = [detail]
    elif isinstance(detail, (str, bytes)):
        detail_text = (
            detail.decode("utf-8", errors="ignore")
            if isinstance(detail, bytes)
            else detail
        )
        stripped_detail = detail_text.strip()
        if stripped_detail.startswith(("b'", 'b"')):
            try:
                literal_detail = ast.literal_eval(stripped_detail)
            except Exception:
                literal_detail = None
            if isinstance(literal_detail, bytes):
                detail_text = literal_detail.decode("utf-8", errors="ignore")
        payloads = _parse_json_payloads_from_text_candidates([detail_text])
    else:
        return None
    if len(payloads) != 1 or not isinstance(payloads[0], dict):
        return None
    error = payloads[0].get("error")
    if not isinstance(error, dict) or error.get("type") != "invalid_request_error":
        return None
    message = error.get("message")
    if not isinstance(message, str):
        return None
    if message_re.fullmatch(message) is None:
        return None
    return message


def is_openai_responses_unpersisted_item_not_found_error(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    endpoint: Optional[str] = None,
    provider_returned: bool = False,
) -> bool:
    """True only for the exact OpenAI Responses provider error shape."""
    if not provider_returned or not isinstance(candidate, dict):
        return False
    if (
        candidate.get("provider") != _CODEX_AUTO_AGENT_NATIVE_PROVIDER
        or candidate.get("route_family") != "codex_responses"
        or not _is_openai_responses_endpoint(endpoint)
    ):
        return False
    return _openai_responses_unpersisted_item_not_found_message(exc) is not None


_OPENAI_ALPHA_CAPACITY_QUOTA_ERROR_TOKENS = frozenset(
    {
        "insufficient_quota",
        "quota_exceeded",
        "quota_exhausted",
        "usage_limit_reached",
    }
)
_OPENAI_ALPHA_CAPACITY_AUTH_ERROR_TOKENS = frozenset(
    {
        "api_key_invalid",
        "auth_error",
        "authentication_error",
        "authorization_error",
        "credential_error",
        "forbidden",
        "forbidden_error",
        "invalid_api_key",
        "invalid_credentials",
        "invalid_token",
        "unauthorized",
        "unauthorized_error",
    }
)
_OPENAI_ALPHA_CAPACITY_QUOTA_TEXT_MARKERS = (
    "quota exceeded",
    "quota exhausted",
    "quota limit",
    "usage limit",
    "weekly limit",
)
_OPENAI_ALPHA_CAPACITY_AUTH_TEXT_MARKERS = (
    "authentication",
    "authorization",
    "credential",
    "forbidden",
    "invalid api key",
    "invalid token",
    "unauthorized",
)


def _classify_openai_alpha_capacity_error_code(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    tokens: set[str],
    attempted_provider_call: bool,
    openai_alpha_capacity_retry_enabled: bool,
) -> Optional[str]:
    """Classify exact OpenAI alpha capacity codes without widening shared policy."""
    assert _CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS is not None
    assert _CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS is not None
    if (
        not attempted_provider_call
        or getattr(exc, "_aawm_provider_returned", False) is not True
        or not isinstance(candidate, dict)
        or candidate.get("provider") != _CODEX_AUTO_AGENT_NATIVE_PROVIDER
    ):
        return None

    normalized_tokens = {
        str(token).strip().lower() for token in tokens if str(token).strip()
    }
    normalized_capacity_codes = {
        str(token).strip().lower()
        for token in _CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS
    }
    text_lower = _codex_auto_agent_error_text(exc).lower()
    exact_codes = normalized_tokens & normalized_capacity_codes
    if not exact_codes:
        exact_codes = {
            code for code in normalized_capacity_codes if code in text_lower
        }
    if (
        normalized_tokens & _OPENAI_ALPHA_CAPACITY_QUOTA_ERROR_TOKENS
        or any(marker in text_lower for marker in _OPENAI_ALPHA_CAPACITY_QUOTA_TEXT_MARKERS)
    ):
        return "usage_limit_reached"
    if (
        _extract_adapter_exception_status_code(exc) in {401, 403}
        or normalized_tokens & _OPENAI_ALPHA_CAPACITY_AUTH_ERROR_TOKENS
        or any(marker in text_lower for marker in _OPENAI_ALPHA_CAPACITY_AUTH_TEXT_MARKERS)
    ):
        return "provider_terminal_error"
    if not exact_codes:
        if "model_at_capacity" in normalized_tokens or (
            "selected model is at capacity" in text_lower
            or (
                "model is at capacity" in text_lower
                and "try a different model" in text_lower
            )
        ):
            return "capacity_exhausted"
        return None
    if "server_is_overloaded" in exact_codes:
        return "server_overloaded"
    return "capacity_exhausted"


def _openrouter_credit_exhaustion_event(
    exc: Any, *, candidate: Optional[dict[str, Any]], attempted_provider_call: bool = True,
) -> Any:
    if not attempted_provider_call or not isinstance(candidate, dict) or candidate.get("provider") != "openrouter":
        return None
    from ..providers.openrouter.runtime import extract_credit_exhaustion_event
    return extract_credit_exhaustion_event(exc, error_shape_runtime=_OPENROUTER_ERROR_SHAPE_RUNTIME)


_ZAI_CODING_PLAN_ROUTE_FAMILY = "codex_zai_coding_plan_chat_completions_adapter"
_ZAI_CODING_PLAN_PLAIN_AUTH_STATUS_CODES = frozenset({401, 403})


def _exception_provider_returned(exc: Any) -> bool:
    return (
        getattr(exc, "_aawm_provider_returned", False) is True
        or getattr(exc, "provider_returned", False) is True
    )


def _zai_coding_plan_plain_auth_failure(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
):
    """Return the bounded forbidden classification for a codeless 401/403.

    Recognized business codes stay on their own kinds. ``None`` means this is
    not a plain Coding Plan 401/403. Callers must still require an attempted,
    provider-returned call before treating the result as provider-attributed.
    """

    if not isinstance(candidate, dict):
        return None
    if candidate.get("provider") != _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER:
        return None
    if candidate.get("route_family") not in (None, _ZAI_CODING_PLAN_ROUTE_FAMILY):
        return None
    status_code = _extract_adapter_exception_status_code(exc)
    if status_code not in _ZAI_CODING_PLAN_PLAIN_AUTH_STATUS_CODES:
        return None
    _error_type, error_code = _extract_codex_auto_agent_error_type_and_code(exc)
    failure = classify_zai_coding_plan_failure(
        status_code=status_code,
        error_code=error_code,
        upstream_id=candidate.get("model"),
    )
    if failure.kind != ZAICodingPlanFailureKind.FORBIDDEN:
        return None
    return failure


def _zai_coding_plan_plain_auth_is_provider_attributed(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool,
) -> bool:
    return (
        _zai_coding_plan_plain_auth_failure(
            exc,
            candidate=candidate,
        )
        is not None
        and attempted_provider_call
        and _exception_provider_returned(exc)
    )


def _safe_zai_coding_plan_business_code(error_code: object) -> Optional[int]:
    """Normalize a Coding Plan business code without accepting bools."""
    if isinstance(error_code, bool):
        return None
    if isinstance(error_code, int):
        return error_code
    if isinstance(error_code, str) and error_code.strip().isdigit():
        return int(error_code.strip())
    return None


def resolve_zai_coding_plan_quota_publication(
    error_code: object,
    *,
    candidate_cooldown_key: str,
) -> CooldownPublicationPlan:
    """Pure publication plan for one Coding Plan business code.

    Duration for account-wide quota uses the provider-neutral usage-limit
    constant ``CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS``.
    No jitter is applied. Codes 1308, 1309, 1310, 1313, 1316, and 1317
    publish only the shared Z.AI account key. Code 1302, 1311, ``None``,
    and any unrecognized code stay on ``candidate_cooldown_key``. The
    Alibaba account key is never written.
    """

    normalized_code = _safe_zai_coding_plan_business_code(error_code)
    failure = classify_zai_coding_plan_failure(
        status_code=429,
        error_code=normalized_code,
    )
    account_quota = (
        failure.kind == ZAICodingPlanFailureKind.QUOTA
        and normalized_code in _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CODES
    )
    if account_quota:
        account_key = _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        return CooldownPublicationPlan(
            memory_keys=(account_key,),
            durable_keys=(account_key,),
            duration_seconds=_CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS,
            applied_scope="account",
        )
    return CooldownPublicationPlan(
        memory_keys=(candidate_cooldown_key,),
        durable_keys=(candidate_cooldown_key,),
        duration_seconds=_CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS,
        applied_scope="candidate",
    )


def _zai_coding_plan_account_quota_failure(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
) -> Optional[int]:
    """Return the account-wide business code, or None.

    Follows the plain-auth provider gate: Z.AI candidate, coding route
    family, and a recognized quota code. Callers still require an
    attempted, provider-returned call before treating this as attributed.
    """

    if not isinstance(candidate, dict):
        return None
    if candidate.get("provider") != _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER:
        return None
    if candidate.get("route_family") not in (None, _ZAI_CODING_PLAN_ROUTE_FAMILY):
        return None
    _error_type, error_code = _extract_codex_auto_agent_error_type_and_code(exc)
    normalized_code = _safe_zai_coding_plan_business_code(error_code)
    if normalized_code not in _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CODES:
        return None
    status_code = _extract_adapter_exception_status_code(exc)
    failure = classify_zai_coding_plan_failure(
        status_code=status_code if status_code is not None else 429,
        error_code=normalized_code,
        upstream_id=candidate.get("model"),
    )
    if failure.kind != ZAICodingPlanFailureKind.QUOTA:
        return None
    return normalized_code


def _zai_coding_plan_account_quota_is_provider_attributed(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool,
) -> bool:
    return (
        _zai_coding_plan_account_quota_failure(exc, candidate=candidate) is not None
        and attempted_provider_call
        and _exception_provider_returned(exc)
    )


def _is_openrouter_account_auth_failure(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]],
    attempted_provider_call: bool = True,
) -> bool:
    """Exact attributed OpenRouter 401/403. Never infer from message text."""
    if not attempted_provider_call or not isinstance(candidate, dict):
        return False
    if candidate.get("provider") != _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER:
        return False
    if (
        getattr(exc, "_aawm_provider_returned", False) is not True
        and getattr(exc, "provider_returned", False) is not True
    ):
        return False
    return _extract_adapter_exception_status_code(exc) in {401, 403}


def _is_codex_responses_capacity_returned(
    candidate: Optional[dict[str, Any]],
    status_code: Optional[int],
    tokens: set[str],
    attempted_provider_call: bool,
    provider_returned: bool,
) -> bool:
    has_capacity_tokens = bool(
        tokens
        and (
            "server_overloaded" in tokens
            or tokens & _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS
            or tokens & _CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS
        )
    )
    has_exact_status_evidence = status_code in {
        500,
        502,
        503,
        529,
    } and has_capacity_tokens
    has_rate_limit_capacity_evidence = (
        status_code == 429
        and (
            "server_overloaded" in tokens
            or tokens & _CODEX_AUTO_AGENT_OPENAI_ALPHA_CAPACITY_ERROR_TOKENS
        )
    )
    return bool(
        isinstance(candidate, dict)
        and candidate.get("route_family")
        in {
            "codex_responses",
            "anthropic_openai_responses_adapter",
        }
        and candidate.get("codex_oauth_account_hash")
        and attempted_provider_call
        and provider_returned
        and (has_exact_status_evidence or has_rate_limit_capacity_evidence)
    )


def _is_codex_responses_token_invalidated(
    exc: Any,
    candidate: Optional[dict[str, Any]],
) -> bool:
    if not (
        isinstance(candidate, dict)
        and candidate.get("route_family") == "codex_responses"
        and candidate.get("codex_oauth_account_hash")
    ):
        return False

    from . import codex_oauth

    return codex_oauth.is_direct_codex_token_invalidated_error(exc)


def _classify_codex_auto_agent_retryable_exhaustion(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
    openai_alpha_capacity_retry_enabled: bool = False,
) -> Optional[str]:
    # A normalized protection failure no longer carries the provider payload
    # verbatim. The narrowed marker is set only for that ordinary class, so
    # other typed failures can still receive provider/auth/continuation
    # classifications from their preserved payloads.
    typed_precommit_error_class = getattr(
        exc,
        "_aawm_typed_precommit_error_class",
        None,
    )
    if (
        typed_precommit_error_class
        == "openai_response_protection_unavailable"
    ):
        return str(typed_precommit_error_class)
    if _is_codex_auto_agent_continuation_state_unavailable(
        exc,
        candidate=candidate,
    ):
        return _CODEX_AUTO_AGENT_CONTINUATION_STATE_UNAVAILABLE_ERROR_CLASS
    if _is_codex_auto_agent_candidate_deterministically_ineligible(exc):
        return _CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_ERROR_CLASS
    zen_failure = _opencode_zen_alias_failure(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    )
    if zen_failure is not None:
        return zen_failure.error_class if zen_failure.fallback else None
    assert _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS is not None
    assert _CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS is not None
    status_code = _extract_adapter_exception_status_code(exc)
    if status_code == 402 and _openrouter_credit_exhaustion_event(
        exc, candidate=candidate, attempted_provider_call=attempted_provider_call,
    ) is not None:
        return OPENROUTER_CREDIT_EXHAUSTED
    if _is_openrouter_account_auth_failure(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return "auth"
    tokens = _extract_codex_auto_agent_error_tokens(exc)
    if _is_codex_auto_agent_grok_account_quota_exhaustion(
        exc,
        candidate=candidate,
    ):
        return "usage_limit_reached"
    alibaba_exhaustion_class = _classify_alibaba_token_plan_quota_exhaustion_response(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    )
    if alibaba_exhaustion_class is not None:
        return alibaba_exhaustion_class
    if _zai_coding_plan_account_quota_is_provider_attributed(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS
    # Unconfirmed Alibaba quota text and local 429s stay generic rate limits.
    # Confirmed five-hour and weekly classes require the provider-returned
    # marker above; matching text without that marker must not become None.
    if (
        isinstance(candidate, dict)
        and candidate.get("provider") == _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER
        and _extract_adapter_exception_status_code(exc) == 429
        and not (
            attempted_provider_call
            and bool(getattr(exc, "_aawm_provider_returned", False))
        )
    ):
        return "rate_limited"
    provider_attributed_model_unavailable = (
        _match_codex_auto_agent_provider_attributed_model_unavailable(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )
    )
    if provider_attributed_model_unavailable is not None:
        return provider_attributed_model_unavailable.error_class
    if _is_codex_auto_agent_cursor_agent_provider_terminal_response(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        return "provider_terminal_error"
    if _is_codex_responses_token_invalidated(exc, candidate):
        return "token_invalidated"
    if (
        "free-models-per-day-high-balance" in tokens
        and isinstance(candidate, dict)
        and candidate.get("provider") == _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER
    ):
        return "usage_limit_reached"
    plain_auth_failure = _zai_coding_plan_plain_auth_failure(
        exc,
        candidate=candidate,
    )
    if plain_auth_failure is not None:
        if _zai_coding_plan_plain_auth_is_provider_attributed(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        ):
            setattr(exc, "_aawm_zai_coding_plan_safe_failure", "provider_forbidden")
            return "provider_forbidden"
        return None
    if "usage_limit_reached" in tokens:
        return "usage_limit_reached"
    provider_returned = _exception_provider_returned(exc)
    if _is_codex_responses_capacity_returned(
        candidate=candidate,
        status_code=status_code,
        tokens=tokens,
        attempted_provider_call=attempted_provider_call,
        provider_returned=provider_returned,
    ):
        return "capacity_exhausted"
    openai_alpha_capacity_error_class = _classify_openai_alpha_capacity_error_code(
        exc,
        candidate=candidate,
        tokens=tokens,
        attempted_provider_call=attempted_provider_call,
        openai_alpha_capacity_retry_enabled=openai_alpha_capacity_retry_enabled,
    )
    if openai_alpha_capacity_error_class is not None:
        return openai_alpha_capacity_error_class
    if (
        attempted_provider_call
        and provider_returned
        and (
            "server_overloaded" in tokens
            or tokens & _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS
        )
    ):
        if "server_overloaded" in tokens:
            return "server_overloaded"
        return "capacity_exhausted"
    if (
        attempted_provider_call
        and provider_returned
        and tokens & _CODEX_AUTO_AGENT_RATE_LIMIT_ERROR_TOKENS
    ):
        return "rate_limited"
    if "aawm_codex_auto_agent_candidate_unavailable" in tokens:
        return "candidate_unavailable"
    if (
        "aawm_codex_auto_agent_empty_success" in tokens
        or "EMPTY_SUCCESS_RESPONSE" in tokens
    ):
        return "candidate_unavailable"
    if "DEEPSEEK_TOOL_MESSAGE_MISMATCH" in tokens:
        return "provider_format_rejected"
    if "OPENROUTER_INVALID_CHAT_MESSAGE" in tokens:
        return "provider_format_rejected"
    if "OPENROUTER_INVALID_TOOL_CALL_ARGUMENTS" in tokens:
        return "provider_format_rejected"
    if "OPENROUTER_PROVIDER_RAW_ERROR" in tokens:
        return "provider_terminal_error"
    if "aawm_auto_agent_failed_responses_payload" in tokens:
        return "provider_terminal_error"
    if "aawm_auto_agent_malformed_tool_call_text" in tokens:
        return "malformed_tool_call_text"
    if "safety_policy_denied" in tokens:
        return "safety_policy_denied"
    if _is_openrouter_adapter_model_unavailable_error(
        exc,
        candidate=candidate,
        status_code=status_code,
        attempted_provider_call=attempted_provider_call,
    ):
        return "candidate_unavailable"
    if status_code == 429 and attempted_provider_call and provider_returned:
        return "rate_limited"
    route_family = (
        str(candidate.get("route_family") or "").strip().lower()
        if isinstance(candidate, dict)
        else ""
    )
    provider_attributed_status = (
        attempted_provider_call
        and isinstance(candidate, dict)
        and bool(str(candidate.get("provider") or "").strip())
        and bool(route_family)
        and not route_family.startswith("anthropic_")
        and (
            bool(getattr(exc, "_aawm_provider_returned", False))
            or bool(getattr(exc, "provider_returned", False))
            or _is_codex_auto_agent_cursor_agent_candidate(candidate)
        )
    )
    if provider_attributed_status:
        if (
            status_code == 524
            and isinstance(candidate, dict)
            and candidate.get("provider") == _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER
        ):
            return "upstream_timeout"
        if status_code in _CODEX_AUTO_AGENT_TRANSIENT_UPSTREAM_STATUS_CODES:
            return "upstream_transient_internal"
        if status_code in {408, 504}:
            return "upstream_timeout"
    return None


def _is_codex_auto_agent_retryable_exhaustion(exc: Any) -> bool:
    return _classify_codex_auto_agent_retryable_exhaustion(exc) is not None


_RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES = frozenset(
    {
        "server_overloaded",
        "upstream_overloaded",
        "capacity_exhausted",
        "upstream_transient_internal",
        # Provider HTTP 429s that are not account-usage exhaustion are
        # recoverable rate limits. Keep them in the pre-commit retry policy so
        # the alias loop can retry or advance to another candidate instead of
        # surfacing a terminal 429 to the client.
        "rate_limited",
    }
)
_RESPONSES_PRE_COMMIT_ORDINARY_RETRY_CLASSES = frozenset(
    {
        "openai_response_protection_unavailable",
    }
)
_RESPONSES_PRE_COMMIT_ACCOUNT_EXHAUSTION_CLASSES = frozenset(
    {
        OPENROUTER_CREDIT_EXHAUSTED,
        "usage_limit_reached",
    }
)
# Legacy policy constants remain authoritative unless the caller explicitly
# enables the alpha OpenAI capacity extension.
RESPONSES_PRE_COMMIT_TRANSIENT_RETRY_WAIT_SECONDS = 10.0
RESPONSES_PRE_COMMIT_TRANSIENT_MAX_ATTEMPTS = 2


def _is_openai_alpha_capacity_retry_enabled(
    *,
    request: Any,
    candidate: Any,
    is_codex_alias: bool,
) -> bool:
    """Return whether this candidate is an OpenAI Responses capacity target."""
    policy_value = os.getenv("AAWM_OPENAI_CAPACITY_RETRY_ENABLED")
    if policy_value is not None and policy_value.strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False
    # Capacity coordination follows the OpenAI Responses route, not the
    # inbound alias family. Requiring codex_responses here leaves native
    # OpenAI auto-agent candidates as terminal instead of retriable.
    if not isinstance(candidate, Mapping):
        return False
    if candidate.get("provider") != "openai":
        return False
    incoming_path = str(getattr(getattr(request, "url", None), "path", "") or "")
    return incoming_path.rstrip("/") in {
        "/openai_passthrough/responses",
        "/openai_passthrough/v1/responses",
    }


def plan_responses_pre_commit_retry(
    *,
    error_class: Optional[str],
    same_account_transient_attempts: int,
    elapsed_seconds: float = 0.0,
    budget: Optional[OpenAIAlphaCapacityRetryBudget] = None,
    openai_alpha_capacity_retry_enabled: bool = False,
) -> dict[str, Any]:
    """Decide same-account retry vs account rotation before SSE commit.

    The legacy policy remains the default: one 10-second same-account retry,
    followed by ``pre_stream_unavailable``.  Alpha OpenAI capacity errors may
    explicitly opt into the progressive schedule ``15, 30, 60, 120, 240,
    240, ...`` and its two-hour request-wide deadline.  Non-capacity errors
    (usage exhaustion, terminal, etc.) are excluded immediately.
    """
    normalized = str(error_class or "")
    if normalized in _RESPONSES_PRE_COMMIT_ORDINARY_RETRY_CLASSES:
        if (
            same_account_transient_attempts
            < RESPONSES_PRE_COMMIT_TRANSIENT_MAX_ATTEMPTS
        ):
            return {
                "action": "retry_same_account",
                "retry_same_account": True,
                "apply_account_exhaustion_cooldown": False,
                "wait_seconds": RESPONSES_PRE_COMMIT_TRANSIENT_RETRY_WAIT_SECONDS,
                "http_status": 503,
                "retryable": True,
                "error_class": normalized,
            }
        return {
            "action": "pre_stream_unavailable",
            "retry_same_account": False,
            "apply_account_exhaustion_cooldown": False,
            "wait_seconds": RESPONSES_PRE_COMMIT_TRANSIENT_RETRY_WAIT_SECONDS,
            "http_status": 503,
            "retryable": True,
            "error_class": normalized,
        }
    if normalized in _RESPONSES_PRE_COMMIT_ACCOUNT_EXHAUSTION_CLASSES:
        return {
            "action": "rotate_account",
            "retry_same_account": False,
            "apply_account_exhaustion_cooldown": True,
            "wait_seconds": 0.0,
            "http_status": 429,
            "retryable": False,
            "error_class": normalized,
        }
    if normalized in _RESPONSES_PRE_COMMIT_TRANSIENT_CLASSES:
        if not openai_alpha_capacity_retry_enabled:
            if (
                same_account_transient_attempts
                < RESPONSES_PRE_COMMIT_TRANSIENT_MAX_ATTEMPTS
            ):
                return {
                    "action": "retry_same_account",
                    "retry_same_account": True,
                    "apply_account_exhaustion_cooldown": False,
                    "wait_seconds": RESPONSES_PRE_COMMIT_TRANSIENT_RETRY_WAIT_SECONDS,
                    "http_status": 503,
                    "retryable": True,
                    "error_class": normalized,
                }
            return {
                "action": "pre_stream_unavailable",
                "retry_same_account": False,
                "apply_account_exhaustion_cooldown": False,
                "wait_seconds": RESPONSES_PRE_COMMIT_TRANSIENT_RETRY_WAIT_SECONDS,
                "http_status": 503,
                "retryable": True,
                "error_class": normalized,
            }
        next_wait = openai_alpha_capacity_retry_wait_seconds(
            same_account_transient_attempts
        )
        deadline = (
            budget.deadline_seconds
            if budget is not None
            else 7200.0
        )
        remaining = max(0.0, deadline - max(0.0, elapsed_seconds))
        if remaining <= 0.0:
            return {
                "action": "deadline_exhausted",
                "retry_same_account": False,
                "apply_account_exhaustion_cooldown": False,
                "wait_seconds": 0.0,
                "http_status": 503,
                "retryable": True,
                "error_class": normalized,
            }
        return {
            "action": "retry_same_account",
            "retry_same_account": True,
            "apply_account_exhaustion_cooldown": False,
            "wait_seconds": min(next_wait, remaining),
            "http_status": 503,
            "retryable": True,
            "error_class": normalized,
        }
    return {
        "action": "terminal",
        "retry_same_account": False,
        "apply_account_exhaustion_cooldown": False,
        "wait_seconds": 0.0,
        "http_status": 502,
        "retryable": False,
        "error_class": normalized or "provider_terminal_error",
    }

# ---------------------------------------------------------------------------


def _parse_codex_auto_agent_header_wait_seconds(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
) -> Optional[float]:
    headers = _extract_adapter_upstream_headers(exc)
    is_xai_candidate = _is_xai_rate_limit_candidate(exc, candidate)
    is_xai_429 = is_xai_candidate and _xai_rate_limit_status_code(exc, candidate) == 429
    xai_wait = _parse_xai_rate_limit_header_wait_seconds(
        exc,
        candidate=candidate,
    )
    if xai_wait is not None:
        return xai_wait
    if is_xai_429 and (
        _get_adapter_header_value(headers, "Retry-After") is not None
        or any(
            _get_adapter_header_value(headers, header_name) is not None
            for header_names in _XAI_RATE_LIMIT_RESET_HEADERS.values()
            for header_name in header_names
        )
        or any(
            _get_adapter_header_value(headers, header_name) is not None
            for header_name in _XAI_RATE_LIMIT_GENERIC_RESET_HEADERS
        )
    ):
        return None
    retry_after = _parse_retry_after_seconds_from_headers(headers)
    if retry_after is not None:
        return max(1.0, retry_after)

    wait_candidates: list[float] = []
    for header_name in (
        "X-RateLimit-Reset",
        "x-ratelimit-reset",
        "x-codex-primary-reset-at",
        "x-codex-secondary-reset-at",
        "x-codex-bengalfox-primary-reset-at",
        "x-codex-bengalfox-secondary-reset-at",
    ):
        reset_value = _get_adapter_header_value(headers, header_name)
        if reset_value is None:
            continue
        try:
            reset_number = float(reset_value)
        except Exception:
            continue
        if reset_number > 1_000_000_000_000:
            reset_epoch_seconds = reset_number / 1000.0
        else:
            reset_epoch_seconds = reset_number
        wait_candidates.append(max(1.0, reset_epoch_seconds - time.time()))
    if not wait_candidates:
        return None
    return min(wait_candidates)


def _resolve_codex_auto_agent_usage_limit_cooldown_max_seconds() -> float:
    raw_max_cooldown = os.getenv(
        "LITELLM_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS",
        "10800",
    )
    try:
        max_cooldown = float(raw_max_cooldown)
    except (TypeError, ValueError):
        max_cooldown = 10800.0
    if max_cooldown <= 0 or not math.isfinite(max_cooldown):
        return 10800.0
    return max_cooldown


def _get_codex_auto_agent_cooldown_seconds(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    attempted_provider_call: bool = True,
) -> float:
    if _is_kimi_code_auto_agent_candidate(candidate):
        kimi_policy = _kimi_code_failure_policy_for_candidate(
            candidate,
            _get_safe_kimi_code_probe_failure_metadata(exc, candidate=candidate),
        )
        if kimi_policy is not None:
            return kimi_policy.cooldown_seconds
    zen_failure = _opencode_zen_alias_failure(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    )
    if zen_failure is not None:
        return zen_failure.cooldown_seconds
    if _zai_coding_plan_plain_auth_is_provider_attributed(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    ):
        setattr(exc, "_aawm_zai_coding_plan_safe_failure", "provider_forbidden")
        return 0.0
    assert _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS is not None
    xai_header_wait = _parse_xai_rate_limit_header_wait_seconds(
        exc,
        candidate=candidate,
    )
    header_wait = (
        xai_header_wait
        if xai_header_wait is not None
        else _parse_codex_auto_agent_header_wait_seconds(
            exc,
            candidate=candidate,
        )
    )
    is_xai_header_wait = xai_header_wait is not None
    usage_limit_max_seconds = _resolve_codex_auto_agent_usage_limit_cooldown_max_seconds()
    error_class = _classify_codex_auto_agent_retryable_exhaustion(
        exc,
        candidate=candidate,
        attempted_provider_call=attempted_provider_call,
    )
    if error_class == "provider_forbidden":
        return 0.0
    if error_class == _CODEX_AUTO_AGENT_CONTINUATION_STATE_UNAVAILABLE_ERROR_CLASS:
        return 0.0
    if error_class in _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_EXHAUSTED_ERROR_CLASSES:
        # Hosts may still replace the no-arg seam. The shipped default uses
        # validated reset evidence; a replaced callable keeps its contract.
        if (
            _resolve_alibaba_token_plan_exhaustion_cooldown_seconds
            is _default_resolve_alibaba_token_plan_exhaustion_cooldown_seconds
        ):
            return resolve_alibaba_token_plan_exhaustion_cooldown_seconds(
                exc,
                now_epoch=time.time(),
            )
        return _resolve_alibaba_token_plan_exhaustion_cooldown_seconds()
    tokens = _extract_codex_auto_agent_error_tokens(exc)
    if error_class == _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_ACCOUNT_QUOTA_ERROR_CLASS:
        # Same provider-neutral usage-limit duration as resolve_zai_coding_plan_quota_publication.
        return _CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS
    if error_class in {"usage_limit_reached", OPENROUTER_CREDIT_EXHAUSTED, "auth"}:
        resolved = _CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS
        if header_wait is not None:
            resolved = (
                header_wait
                if is_xai_header_wait
                else min(
                    max(_CODEX_AUTO_AGENT_DEFAULT_USAGE_LIMIT_COOLDOWN_SECONDS, header_wait),
                    usage_limit_max_seconds,
                )
            )
        else:
            resolved = min(resolved, usage_limit_max_seconds)
        return resolved
    is_openrouter_http_524 = (
        _extract_adapter_exception_status_code(exc) == 524
        and isinstance(candidate, dict)
        and candidate.get("provider") == _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER
    )
    if header_wait is not None and is_openrouter_http_524:
        resolved = max(_CODEX_AUTO_AGENT_DEFAULT_TRANSIENT_COOLDOWN_SECONDS, header_wait)
    elif header_wait is not None:
        resolved = header_wait if is_xai_header_wait else max(_CODEX_AUTO_AGENT_DEFAULT_COOLDOWN_SECONDS, header_wait)
    elif (
        error_class in {"capacity_exhausted", "upstream_overloaded", "server_overloaded"}
        or tokens & _CODEX_AUTO_AGENT_CAPACITY_ERROR_TOKENS
    ):
        resolved = _CODEX_AUTO_AGENT_DEFAULT_CAPACITY_COOLDOWN_SECONDS
    elif _is_codex_auto_agent_transient_internal_error_class(error_class):
        resolved = _CODEX_AUTO_AGENT_DEFAULT_TRANSIENT_COOLDOWN_SECONDS
    elif error_class == "malformed_tool_call_text":
        resolved = _CODEX_AUTO_AGENT_MALFORMED_TOOL_CALL_COOLDOWN_SECONDS
    elif "RESOURCE_EXHAUSTED" in tokens or "RATE_LIMIT_EXCEEDED" in tokens:
        resolved = _CODEX_AUTO_AGENT_DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS
    elif _extract_adapter_exception_status_code(exc) in {429, 503, 529}:
        resolved = _CODEX_AUTO_AGENT_DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS
    elif is_openrouter_http_524:
        resolved = _CODEX_AUTO_AGENT_DEFAULT_TRANSIENT_COOLDOWN_SECONDS
    else:
        resolved = _CODEX_AUTO_AGENT_DEFAULT_CAPACITY_COOLDOWN_SECONDS

    if _is_codex_auto_agent_spark_candidate(candidate) and _is_codex_auto_agent_durable_cooldown_error_class(
        error_class
    ):
        return _CODEX_AUTO_AGENT_SPARK_DURABLE_COOLDOWN_SECONDS
    if _is_codex_auto_agent_grok_account_quota_exhaustion(
        exc,
        candidate=candidate,
    ) and _is_codex_auto_agent_durable_cooldown_error_class(error_class):
        return _CODEX_AUTO_AGENT_GROK_ACCOUNT_QUOTA_DURABLE_COOLDOWN_SECONDS
    return resolved


# ---------------------------------------------------------------------------
# Error block iteration and type/code extraction
# ---------------------------------------------------------------------------


def _iter_codex_auto_agent_error_blocks(exc: Any) -> list[dict[str, Any]]:
    payloads: list[Any] = []
    detail = getattr(exc, "detail", None)
    if detail is not None:
        payloads.append(detail)
    payloads.extend(
        payload
        for payload in _extract_adapter_error_payloads(exc)
        if payload is not detail
    )

    error_blocks: list[dict[str, Any]] = []
    for parsed in payloads:
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict):
                error_blocks.append(error)
        elif isinstance(parsed, list):
            error_blocks.extend(
                item["error"] for item in parsed if isinstance(item, dict) and isinstance(item.get("error"), dict)
            )
    return error_blocks


def _extract_codex_auto_agent_error_type_and_code(
    exc: Any,
) -> tuple[Optional[str], Optional[Any]]:
    fallback_error_type = _clean_codex_auth_value(getattr(exc, "type", None))
    fallback_error_code: Optional[Any] = getattr(exc, "code", None)
    error_type: Optional[str] = None
    error_code: Optional[Any] = None
    for error in _iter_codex_auto_agent_error_blocks(exc):
        if error_type is None:
            error_type = _clean_codex_auth_value(error.get("type") or error.get("status"))
        if error_code is None:
            error_code = error.get("code") or error.get("status")
        if error_type is not None and error_code is not None:
            return error_type, error_code
    return error_type or fallback_error_type, error_code or fallback_error_code


# ---------------------------------------------------------------------------
# Source error summary
# ---------------------------------------------------------------------------


def _get_codex_auto_agent_source_error_summary(
    exc: Any,
    *,
    status_code: Optional[int],
) -> str:
    failure = getattr(exc, "_aawm_zen_failure", None)
    if isinstance(failure, ZenFailure):
        return failure.public_detail
    if getattr(exc, "_aawm_zai_coding_plan_safe_failure", None) == "provider_forbidden":
        return "provider_forbidden"
    assert _get_passthrough_handled_http_error_summary is not None
    from fastapi import HTTPException
    from starlette import status as http_status

    raw_message = _extract_openrouter_adapter_raw_message(exc)
    if isinstance(raw_message, str) and raw_message:
        for parsed in _parse_json_payloads_from_text_candidates([raw_message]):
            if not isinstance(parsed, dict):
                continue
            message = parsed.get("message")
            if not isinstance(message, str):
                error = parsed.get("error")
                if isinstance(error, dict):
                    message = error.get("message")
            if isinstance(message, str) and message:
                return _get_passthrough_handled_http_error_summary(
                    HTTPException(
                        status_code=status_code or http_status.HTTP_502_BAD_GATEWAY,
                        detail=message,
                    ),
                    status_code=status_code,
                )
    return _get_passthrough_handled_http_error_summary(
        exc,
        status_code=status_code,
    )


# ---------------------------------------------------------------------------
# D1-586 shadow failure-action decisions (observational only)
# ---------------------------------------------------------------------------


def build_shadow_failure_action_decision(
    *,
    status_code: Optional[int] = None,
    message: str = "",
    retry_after_seconds: Optional[float] = None,
    provider: Optional[str] = None,
    current_error_class: Optional[str] = None,
    current_cooldown_scope: Optional[str] = None,
    current_status: Optional[str] = None,
    policy: Optional[_failure_actions.FailureActionPolicy] = None,
) -> _failure_actions.ShadowFailureActionDecision:
    """Classify then map to a shadow action without enforcing policy.

    Classification remains in :mod:`classification`; this helper only attaches
    the configurable action vocabulary decision for observability. Enforcement
    stays disabled (:data:`FAILURE_ACTION_ENFORCEMENT_ENABLED` is False).
    """
    event = _classification.classify_failure(
        status_code=status_code,
        provider=provider,
        message=message or "",
        retry_after_seconds=retry_after_seconds,
    )
    return _failure_actions.decide_shadow_failure_action(
        event,
        policy=policy,
        current_error_class=current_error_class,
        current_cooldown_scope=current_cooldown_scope,
        current_status=current_status,
    )


def build_shadow_failure_action_decision_from_exc(
    exc: Any,
    *,
    candidate: Optional[dict[str, Any]] = None,
    current_error_class: Optional[str] = None,
    current_cooldown_scope: Optional[str] = None,
    current_status: Optional[str] = None,
    policy: Optional[_failure_actions.FailureActionPolicy] = None,
) -> _failure_actions.ShadowFailureActionDecision:
    """Shadow decision for a raised exception using existing signal extractors.

    Uses status/summary/retry-after extractors already owned by this module so
    the candidate loop can stamp the same sanitized comparison fields without
    re-implementing classification inputs.
    """
    zen_failure = _opencode_zen_alias_failure(exc, candidate=candidate)
    if zen_failure is not None:
        return _failure_actions.decide_shadow_failure_action(
            _classification.zen_failure_event(zen_failure), policy=policy,
            current_error_class=current_error_class,
            current_cooldown_scope=current_cooldown_scope,
            current_status=current_status,
        )
    credit_event = _openrouter_credit_exhaustion_event(exc, candidate=candidate)
    if credit_event is not None:
        return _failure_actions.decide_shadow_failure_action(
            credit_event, policy=policy, current_error_class=current_error_class,
            current_cooldown_scope=current_cooldown_scope, current_status=current_status,
        )
    status_code = _extract_adapter_exception_status_code(exc)
    source_error = _get_codex_auto_agent_source_error_summary(
        exc,
        status_code=status_code,
    )
    retry_after_seconds = _parse_codex_auto_agent_header_wait_seconds(
        exc,
        candidate=candidate,
    )
    return build_shadow_failure_action_decision(
        status_code=status_code,
        message=str(source_error or ""),
        retry_after_seconds=retry_after_seconds,
        provider=None,
        current_error_class=current_error_class,
        current_cooldown_scope=current_cooldown_scope,
        current_status=current_status,
        policy=policy,
    )

# ---------------------------------------------------------------------------
# God-module facade installation (Wave 5C)
# ---------------------------------------------------------------------------

_HOST_FUNCTION_NAMES = (
    "_codex_auto_agent_error_text",
    "_add_codex_auto_agent_text_error_tokens",
    "_extract_codex_auto_agent_error_tokens",
    "_is_codex_auto_agent_durable_cooldown_error_class",
    "_is_codex_auto_agent_spark_candidate",
    "_is_codex_auto_agent_native_grok_recovery_candidate",
    "_is_codex_auto_agent_grok_4_5_candidate",
    "_is_codex_auto_agent_native_grok_4_5_candidate",
    "_is_codex_auto_agent_xai_candidate",
    "_is_kimi_code_auto_agent_candidate",
    "_get_kimi_code_managed_account_cooldown_key",
    "_get_safe_kimi_code_probe_failure_metadata",
    "_classify_kimi_code_auto_agent_probe_failure",
    "_build_safe_kimi_code_selection_telemetry",
    "_is_codex_auto_agent_transient_internal_error_class",
    "_get_codex_auto_agent_native_grok_continuation_transient_max_attempts",
    "_get_codex_auto_agent_native_grok_continuation_transient_backoff_seconds",
    "_is_codex_auto_agent_native_grok_continuation_transient_retry_eligible",
    "_build_codex_auto_agent_native_grok_continuation_retry_metadata",
    "_plan_codex_auto_agent_native_grok_continuation_transient_retry",
    "_get_codex_auto_agent_cooldown_scope",
    "_get_codex_auto_agent_candidate_cooldown_scope",
    "_is_codex_auto_agent_grok_build_usage_balance_exhausted",
    "_is_codex_auto_agent_grok_personal_team_spending_limit",
    "_is_codex_auto_agent_grok_account_quota_candidate",
    "_get_codex_auto_agent_grok_account_quota_lane_cooldown_key",
    "_is_codex_auto_agent_grok_account_quota_exhaustion",
    "is_openai_responses_unpersisted_item_not_found_error",
    "_openai_responses_unpersisted_item_not_found_message",
    "_classify_alibaba_token_plan_quota_exhaustion_response",
    "_is_nvidia_completion_adapter_model_unavailable_response",
    "resolve_zai_coding_plan_quota_publication",
    "_zai_coding_plan_account_quota_failure",
    "_zai_coding_plan_account_quota_is_provider_attributed",
    "_classify_codex_auto_agent_retryable_exhaustion",
    "_is_codex_auto_agent_retryable_exhaustion",
    "plan_responses_pre_commit_retry",
    "_parse_xai_rate_limit_reset_wait_seconds",
    "_xai_rate_limit_status_code",
    "_parse_xai_rate_limit_header_wait_seconds",
    "_parse_codex_auto_agent_header_wait_seconds",
    "_get_codex_auto_agent_cooldown_seconds",
    "_iter_codex_auto_agent_error_blocks",
    "_extract_codex_auto_agent_error_type_and_code",
    "_get_codex_auto_agent_source_error_summary",
    "build_shadow_failure_action_decision",
    "build_shadow_failure_action_decision_from_exc",
    "_extract_adapter_exception_detail",
    "_extract_adapter_error_payloads",
    "_extract_adapter_exception_status_code",
    "_extract_openrouter_adapter_raw_message",
    "_is_openrouter_adapter_provider_raw_error",
    "_extract_adapter_upstream_headers",
    "_get_adapter_header_value",
    "_parse_retry_after_seconds_from_headers",
    "_parse_rate_limit_reset_wait_seconds_from_headers",
    "_extract_embedded_json_payload_candidates",
    "_parse_json_payloads_from_text_candidates",
)


def install(host_globals: dict) -> None:
    """Publish same-object god-module facades for the moved functions.

    Functions retain this module's globals. Provider-neutral exception helpers,
    OpenRouter error-shape helpers, and header/JSON helpers stay owner-local and
    are published directly; host-owned dependencies remain late-bound through
    the callbacks configured by
    :func:`configure_error_signals_runtime`.
    """
    global _host_globals_ref
    _host_globals_ref = host_globals
    _mod = globals()
    for _name in _HOST_FUNCTION_NAMES:
        host_globals[_name] = _mod[_name]
