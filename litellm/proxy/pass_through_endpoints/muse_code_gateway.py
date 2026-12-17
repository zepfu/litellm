"""Alpha-gated Muse Code Meta pass-through.

When ``AAWM_MUSE_CODE_FACADE_ENABLED`` is truthy (``1`` / ``true`` /
``yes`` / ``on``):

- ``GET /muse-code/models`` forwards to ``https://api.meta.ai/muse-code/models``
- Muse-shaped ``POST /responses`` forwards to ``https://api.meta.ai/v1/responses``
- Codex ``POST /openai_passthrough/v1/responses`` with those same catalog ids
  uses the same Meta contract (no LiteLLM aliases)
- Managed ``muse_code`` alias candidates use the same native gateway with their
  resolved catalog model id and the existing alias retry/session lifecycle.
  The gateway restores native encrypted reasoning before egress and validates
  a bounded native epilogue before releasing unchanged completion payloads.
  Subscription snapshots are retained separately from unchanged terminal usage.
  The candidate adapter stamps route and reasoning provenance after response
  validation, before stream binding.

Muse TUI/exec traffic forwards the client's Meta ``Authorization: Bearer``.
Codex traffic that only names a Muse catalog id uses the host Muse auth file
when the inbound Bearer is a LiteLLM key. Catalog and call bodies are not
rewritten onto LiteLLM aliases. Observability is a side channel
(``route_family=muse_code``) and never persists credentials. A successful
native Muse CLI SSE response also sends only terminal usage and request,
session, and model identity through AawmAgentIdentity session history.

When the facade is disabled, ``GET /muse-code/models`` is unregistered and
``POST /responses`` stays on the stock LiteLLM handler.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Optional

import fastapi
import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from litellm._logging import _redact_string, verbose_proxy_logger
from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    note_pc16_provider_send,
    place_pc16_reduced_server_context,
    stamp_pc16_server_validation_marker,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import unpack_defs
from litellm.secret_managers.credential_error_sanitizer import (
    sanitize_credential_error_message,
)
from litellm.proxy.aawm_route_logging import (
    emit_aawm_route_access_log,
    record_aawm_route_rollup_failure,
    record_aawm_route_rollup_turn,
    register_aawm_route_rollup_access_log_replacement,
)
from litellm.proxy.auth.user_api_key_auth import (
    UserAPIKeyAuth,
    anthropic_api_key_header as _anthropic_api_key_header,
    api_key_header as _api_key_header,
    azure_api_key_header as _azure_api_key_header,
    azure_apim_header as _azure_apim_header,
    custom_litellm_key_header as _custom_litellm_key_header,
    google_ai_studio_api_key_header as _google_ai_studio_api_key_header,
    user_api_key_auth,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
    _parse_sse_block,
    _split_sse_blocks,
)

AAWM_MUSE_CODE_FACADE_ENABLED_ENV = "AAWM_MUSE_CODE_FACADE_ENABLED"
AAWM_MUSE_CODE_MODEL_IDS_ENV = "AAWM_MUSE_CODE_MODEL_IDS"
AAWM_MUSE_CODE_AUTH_FILE_ENV = "AAWM_MUSE_CODE_AUTH_FILE"
DEFAULT_MUSE_CODE_AUTH_FILE = "/home/zepfu/.config/muse/auth.json"
MUSE_CODE_GATEWAY_PREFIX = "/muse-code"
MUSE_CODE_ROUTE_FAMILY = "muse_code"
MUSE_CODE_CLIENT_ID_PREFIX = "tbh:"
MUSE_CODE_USER_AGENT_PREFIX = "muse-build"
# Captured from Muse Code 1.4.25 ``exec --base-url`` against a local witness.
# Authorization is supplied by the existing auth path and is not part of this
# identity contract. ``x-api-version`` is absent on ``POST /v1/responses``.
MUSE_CODE_OUTBOUND_CLIENT_ID = "tbh:exec"
MUSE_CODE_OUTBOUND_USER_AGENT = (
    "muse-build/1.4.25 (non-interactive; linux-x86_64; "
    "build 277a7fe7b7a0138f86e86ee242b96cdde25dfe2b)"
)
_MUSE_CODE_OUTBOUND_API_VERSION_HEADER = "x-api-version"
_MUSE_CODE_ADAPTED_CLIENT_ATTRIBUTION_STATE = "aawm_muse_adapted_client"
MUSE_CODE_MODEL_ID_PREFIX = "muse-"
MUSE_CODE_CATALOG_UPSTREAM_URL = "https://api.meta.ai/muse-code/models"
MUSE_CODE_RESPONSES_UPSTREAM_URL = "https://api.meta.ai/v1/responses"
MUSE_CODE_GATEWAY_TIMEOUT_SECONDS = 120.0
_MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES = 8 * 1024 * 1024
_MUSE_CODE_ALIAS_EPILOGUE_MAX_BYTES = 64 * 1024
_MUSE_CODE_ALIAS_EPILOGUE_MAX_EVENTS = 16
_MUSE_CODE_ALIAS_EPILOGUE_TIMEOUT_SECONDS = 5.0
AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS_ENV = (
    "AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS"
)
MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS_DEFAULT = 12.0
_MUSE_CODE_TRANSIENT_UPSTREAM_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_MUSE_CODE_GATEWAY_ERROR_SUMMARY_MAX_CHARS = 500
_MUSE_CODE_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_MUSE_CODE_SESSION_HEADER_NAMES: tuple[str, ...] = (
    "x-meta-ai-gateway-session-id",
    "x-tbh-session-id",
)
# Stock Codex sends its session on ``session_id``. Adapted requests copy that
# value onto the native Muse session headers. It is not a native header.
_MUSE_CODE_INBOUND_CODEX_SESSION_HEADER_NAMES: tuple[str, ...] = (
    "session_id",
    "x-codex-session-id",
)
# Muse Code 1.4.25 ``POST /v1/responses`` also sends these. They are not
# identity headers, but the successful native request includes them.
MUSE_CODE_OUTBOUND_AGENT_ROLE = "main"
MUSE_CODE_OUTBOUND_CONTRIBUTOR_MODE = "1"
_MUSE_CODE_OUTBOUND_THREAD_HEADER = "x-tbh-thread-id"
_MUSE_CODE_OUTBOUND_AGENT_ROLE_HEADER = "x-tbh-agent-role"
_MUSE_CODE_OUTBOUND_CONTRIBUTOR_HEADER = "x-tbh-contributor-mode"
_MUSE_CODE_FORWARDED_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "content-type",
        "accept",
        "user-agent",
        "x-client-id",
        "x-tbh-session-id",
        "x-meta-ai-gateway-session-id",
        "traceparent",
        "x-request-id",
        "x-api-version",
    }
)
_MUSE_CODE_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "content-type",
        "retry-after",
        "x-request-id",
        "x-trace-id",
        "x-fb-request-id",
        "x-fb-trace-id",
        "x-route",
    }
)
DEFAULT_MUSE_CODE_MODEL_IDS: tuple[str, ...] = (
    "muse-spark-1.3-contributor",
    "muse-spark-1.3",
    "muse-spark-1.2-contributor",
    "muse-spark-1.2",
)

router = APIRouter(prefix=MUSE_CODE_GATEWAY_PREFIX, tags=["muse code gateway"])


class _GatewayRequestPayload(dict[str, object]):
    pass


class _GatewayRouteKwargs(dict[str, object]):
    pass


class _NativeMuseUsage(dict):
    """Terminal usage. Native cached-token presence is an instance attribute."""


class _MuseProviderSendLogging:
    """Container ``note_pc16_provider_send`` already writes. Not the client envelope."""

    __slots__ = ("model_call_details",)

    def __init__(self) -> None:
        self.model_call_details: dict[str, Any] = {"additional_args": {}}


class _NativeMuseUsageObserver:
    """Retain only a bounded terminal usage event from an unchanged SSE body."""

    def __init__(self) -> None:
        self._buffer = b""
        self._done_seen = False
        self._invalid = False
        self._terminal: dict[str, Any] | None = None

    def _invalidate(self) -> None:
        self._invalid = True
        self._buffer = b""
        self._terminal = None

    def _observe_block(self, block: bytes) -> None:
        event_type, payload, saw_done, malformed = _parse_sse_block(block)
        if malformed:
            self._invalidate()
            return
        if saw_done:
            if self._terminal is None or self._done_seen:
                self._invalidate()
            else:
                self._done_seen = True
            return
        if self._done_seen and (event_type is not None or payload is not None):
            self._invalidate()
            return
        if event_type in {"response.failed", "response.incomplete"}:
            self._invalidate()
            return
        if self._terminal is not None:
            if (
                event_type == "response.subscription_usage"
                and isinstance(payload, dict)
                and payload.get("type") == "response.subscription_usage"
                and isinstance(payload.get("subscription"), dict)
                and payload.keys() <= {"type", "subscription"}
            ):
                return
            if event_type is not None or payload is not None:
                self._invalidate()
            return
        if event_type != "response.completed":
            return
        response = payload.get("response") if isinstance(payload, dict) else None
        terminal = (
            _terminal_from_completed_response(response)
            if isinstance(response, dict)
            else None
        )
        if terminal is None:
            self._invalidate()
            return
        self._terminal = terminal

    def feed(self, chunk: bytes) -> None:
        if self._invalid:
            return
        if (
            not isinstance(chunk, bytes)
            or len(chunk) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES
        ):
            self._invalidate()
            return
        blocks, remainder = _split_sse_blocks(self._buffer + chunk)
        self._buffer = remainder
        for block in blocks:
            if len(block) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES:
                self._invalidate()
                return
            self._observe_block(block)
            if self._invalid:
                return
        if len(self._buffer) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES:
            self._invalidate()

    def finish(self) -> dict[str, Any] | None:
        if self._invalid:
            return None
        if self._buffer:
            if len(self._buffer) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES:
                self._invalidate()
            else:
                self._observe_block(self._buffer)
        if self._invalid:
            return None
        return self._terminal


def _terminal_from_completed_response(response: dict[str, Any]) -> dict[str, Any] | None:
    """A completed Responses object. Absent usage stays absent."""

    if response.get("status") != "completed":
        return None
    terminal: dict[str, Any] = {
        "response_id": response.get("id"),
        "response_model": response.get("model"),
    }
    if "usage" not in response or response.get("usage") is None:
        return terminal
    usage = response["usage"]
    if not isinstance(usage, dict) or not usage:
        return terminal
    if any(
        isinstance(usage.get(key), bool)
        or not isinstance(usage.get(key), int)
        or usage[key] < 0
        for key in ("input_tokens", "output_tokens")
    ):
        # Keep the provider object so a negative counter stays invalid.
        # Do not zero it, and do not stamp a cached read from it.
        terminal["usage"] = usage
        return terminal
    normalized_usage: Any = dict(usage)
    input_details = usage.get("input_tokens_details")
    if isinstance(input_details, dict):
        cached_tokens = input_details.get("cached_tokens")
        if (
            isinstance(cached_tokens, int)
            and not isinstance(cached_tokens, bool)
            and cached_tokens >= 0
        ):
            prompt_details = usage.get("prompt_tokens_details")
            normalized_prompt_details = (
                dict(prompt_details) if isinstance(prompt_details, dict) else {}
            )
            normalized_prompt_details["cached_tokens"] = cached_tokens
            normalized_usage["prompt_tokens_details"] = normalized_prompt_details
            normalized_usage = _NativeMuseUsage(normalized_usage)
            normalized_usage._aawm_cached_tokens_field_present = True
    terminal["usage"] = normalized_usage
    return terminal


def _muse_completed_result(terminal: dict[str, Any], model: str) -> dict[str, Any]:
    """Completed callback body. Omit usage when the provider omitted it."""

    result: dict[str, Any] = {
        "object": "response",
        "status": "completed",
        "model": model,
    }
    if "usage" in terminal:
        result["usage"] = terminal["usage"]
    return result


def _completed_muse_terminal(raw: bytes) -> dict[str, Any] | None:
    """A JSON completed response. SSE bodies stay on the stream observer."""

    if not raw or len(raw) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    response = parsed.get("response") if parsed.get("type") == "response.completed" else parsed
    if not isinstance(response, dict):
        return None
    return _terminal_from_completed_response(response)


def _remember_muse_validation(request: Request) -> None:
    """Keep a server validation header on this request. Do not store the header."""

    stamp_pc16_server_validation_marker({}, dict(request.headers), request=request)


def _bounded_native_identity(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 256:
        return None
    return cleaned


def _build_native_muse_session_history_kwargs(
    *,
    request: Request,
    request_payload: _GatewayRequestPayload,
    terminal: dict[str, Any],
    upstream_request_id: str | None,
    provider_bound_body: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    _remember_muse_validation(request)
    session_id = _bounded_native_identity(
        _muse_code_session_id(request, provider_bound_body=provider_bound_body)
    )
    model = _bounded_native_identity(request_payload.get("model"))
    if not session_id or not model or model == "muse_code/unknown":
        return None

    response_id = _bounded_native_identity(terminal.get("response_id"))
    upstream_request_id = _bounded_native_identity(upstream_request_id)
    if response_id is not None:
        call_id = f"muse_code:response:{response_id}"
    elif upstream_request_id is not None:
        call_id = f"muse_code:request:{upstream_request_id}"
    else:
        return None
    tags = ["route:muse_code", "muse-code", "muse-native-cli"]
    metadata: dict[str, Any] = {
        "custom_llm_provider": "muse_code",
        "route_family": MUSE_CODE_ROUTE_FAMILY,
        "passthrough_route_family": MUSE_CODE_ROUTE_FAMILY,
        "aawm_passthrough_endpoint_type": MUSE_CODE_ROUTE_FAMILY,
        "session_id": session_id,
        "muse_code_session_id": session_id,
        "muse_code_client_request_id": _bounded_native_identity(
            _header_value(request, "x-request-id")
        ),
        "muse_code_client_litellm_call_id": _bounded_native_identity(
            _header_value(request, "x-litellm-call-id")
        ),
        "muse_code_upstream_request_id": upstream_request_id,
        "muse_code_response_id": response_id,
        "muse_code_response_model": _bounded_native_identity(
            terminal.get("response_model")
        ),
        "tags": tags,
    }
    built = {
        "model": model,
        "custom_llm_provider": "muse_code",
        "call_type": "pass_through_endpoint",
        "litellm_call_id": call_id,
        "litellm_params": {
            "custom_llm_provider": "muse_code",
            "metadata": metadata,
        },
        "standard_logging_object": {
            "metadata": dict(metadata),
            "request_tags": tags,
            "session_id": session_id,
            "custom_llm_provider": "muse_code",
        },
    }
    # History reads these kwargs and does not receive the request.
    place_pc16_reduced_server_context(built["litellm_params"], request)
    _bind_native_muse_retry_success(request, built)
    return built


def _coerce_sse_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode()
    if isinstance(value, list):
        return b"".join(_coerce_sse_bytes(item) for item in value)
    return b""


def _response_output_items_from_sse(chunks: bytes) -> list[dict[str, Any]]:
    """Collect completed Responses output items from an SSE body.

    Uses the OpenAI passthrough stream reconstructor so function-call argument
    events become the same output items session history already stores.
    """

    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.openai_passthrough_logging_handler import (
        OpenAIPassthroughLoggingHandler,
    )

    text = chunks.decode("utf-8", errors="replace")
    try:
        parsed_body = json.loads(text)
    except (TypeError, ValueError):
        parsed_body = None
    if isinstance(parsed_body, dict) and isinstance(parsed_body.get("output"), list):
        return [item for item in parsed_body["output"] if isinstance(item, dict)]
    lines = [line for line in text.splitlines() if line.startswith("data:")]
    reconstructed = (
        OpenAIPassthroughLoggingHandler._reconstruct_responses_output_items_from_stream(
            lines
        )
    )
    items = [item for item in reconstructed if isinstance(item, dict)]
    if items:
        return items
    blocks, remainder = _split_sse_blocks(chunks)
    if remainder:
        blocks = [*blocks, remainder]
    for block in blocks:
        event_type, payload, _saw_done, malformed = _parse_sse_block(block)
        if malformed or event_type != "response.completed" or not isinstance(payload, dict):
            continue
        response = payload.get("response")
        output = response.get("output") if isinstance(response, dict) else None
        if isinstance(output, list):
            return [item for item in output if isinstance(item, dict)]
    return []


# Process object for one verified projection. A copied hash is not this.
_MUSE_CARRIED_PROJECTION = "_muse_carried_projection"
_MUSE_PROJECTION_SENTINEL = object()


def _muse_callback_principal(
    user_api_key_dict: Any,
    request: Any,
) -> dict[str, str] | None:
    """Reuse the pass-through projection. Do not wrap ``UserAPIKeyAuth``.

    ``HttpPassThroughEndpointHelpers._verified_passthrough_principal`` reads
    the process-local rewrite registry and the unverified request flag. A
    hash-shaped string is not enough, and the callback carries ``token`` only.
    """

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )

    if not isinstance(user_api_key_dict, UserAPIKeyAuth):
        return None
    principal = HttpPassThroughEndpointHelpers._verified_passthrough_principal(
        request,
        user_api_key_dict,
    )
    if not isinstance(principal, dict):
        return None
    token = principal.get("token")
    if not isinstance(token, str) or set(principal) != {"token"}:
        return None
    return {"token": token}


def _direct_muse_responses_principal(
    user_api_key_dict: Any,
    request: Any,
) -> dict[str, Any] | None:
    """Carry the verified token projection. A Muse bearer never reaches this."""

    projected = _muse_callback_principal(user_api_key_dict, request)
    if not isinstance(projected, dict) or set(projected) != {"token"}:
        return None
    token = projected.get("token")
    if not isinstance(token, str) or not token:
        return None
    return {"token": token, _MUSE_CARRIED_PROJECTION: _MUSE_PROJECTION_SENTINEL}


def _accept_carried_muse_projection(
    principal: Any,
    request: Any,
) -> dict[str, str] | None:
    """Unwrap one projection from ``_direct_muse_responses_principal``.

    Unverified requests and a dict without this process's sentinel stay
    untrusted. The callback receives ``token`` only.
    """

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )

    if HttpPassThroughEndpointHelpers._prompt_cache_auth_unverified(request):
        return None
    if not isinstance(principal, dict):
        return None
    if principal.get(_MUSE_CARRIED_PROJECTION) is not _MUSE_PROJECTION_SENTINEL:
        return None
    token = principal.get("token")
    if (
        not isinstance(token, str)
        or not token
        or set(principal) != {"token", _MUSE_CARRIED_PROJECTION}
        or token.startswith("sk-")
        or token.lower().startswith("bearer ")
    ):
        return None
    return {"token": token}


def _stamp_muse_responses_validation(request: Request) -> None:
    """Native auth returns before ``responses_api`` can stamp this header.

    The marker stays on the request. The client body is not rewritten, and
    the Muse bearer is not a principal.
    """

    stamp_pc16_server_validation_marker({}, request.headers, request=request)


def _attach_muse_callback_context(
    kwargs: dict[str, Any],
    *,
    logging_obj: Any | None,
    user_api_key_dict: Any | None,
) -> None:
    """Attach the send receipt and the one rewritten token. Do not copy the auth object."""

    if logging_obj is not None:
        kwargs["litellm_logging_obj"] = logging_obj
    if not isinstance(user_api_key_dict, dict) or set(user_api_key_dict) != {"token"}:
        return
    token = user_api_key_dict.get("token")
    if (
        isinstance(token, str)
        and token
        and not token.startswith("sk-")
        and not token.lower().startswith("bearer ")
    ):
        kwargs["user_api_key_dict"] = {"token": token}


def _codex_body_session_id(provider_bound_body: dict[str, Any] | None) -> str:
    """Session id Codex puts in the body when it does not send ``session_id``."""

    if not isinstance(provider_bound_body, dict):
        return ""
    for key in ("prompt_cache_key", "session_id"):
        value = provider_bound_body.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:256]
    metadata = provider_bound_body.get("metadata")
    if isinstance(metadata, dict):
        for key in ("session_id", "thread_id"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:256]
    return ""


async def _record_adapted_muse_tool_activity(
    *,
    request_payload: _GatewayRequestPayload,
    session_id: str,
    chunks: bytes,
    start_time: datetime,
    end_time: datetime,
    provider_bound_body: dict[str, Any] | None = None,
    logging_obj: Any | None = None,
    user_api_key_dict: Any | None = None,
) -> None:
    """Store Codex function calls that the Muse stream actually carried."""

    if not session_id:
        session_id = _codex_body_session_id(provider_bound_body)
    if not session_id:
        return
    output_items = _response_output_items_from_sse(chunks)
    if not any(
        isinstance(item.get("type"), str)
        and item["type"] in {"function_call", "custom_tool_call", "apply_patch_call"}
        for item in output_items
    ):
        return
    model = request_payload.get("model")
    # Session selects the call. The stored id must not carry that text.
    call_id = "muse_code:tool:" + uuid.uuid4().hex
    kwargs = {
        "model": model if isinstance(model, str) else "muse_code/unknown",
        "custom_llm_provider": "muse_code",
        "call_type": "pass_through_endpoint",
        "litellm_call_id": call_id,
        "litellm_params": {
            "custom_llm_provider": "muse_code",
            "metadata": {
                "session_id": session_id,
                "custom_llm_provider": "muse_code",
                "route_family": MUSE_CODE_ROUTE_FAMILY,
            },
        },
        "standard_logging_object": {
            "metadata": {"session_id": session_id},
            "session_id": session_id,
            "custom_llm_provider": "muse_code",
        },
    }
    _attach_muse_callback_context(
        kwargs,
        logging_obj=logging_obj,
        user_api_key_dict=user_api_key_dict,
    )
    result = type(
        "_AdaptedMuseToolResult",
        (),
        {
            "object": "response",
            "status": "completed",
            "model": kwargs["model"],
            "_hidden_params": {"responses_output": output_items},
        },
    )()
    try:
        from litellm.integrations.aawm_agent_identity import (
            aawm_agent_identity_instance,
        )

        await aawm_agent_identity_instance.async_log_success_event(
            kwargs,
            result,
            start_time,
            end_time,
        )
    except Exception as exc:  # noqa: BLE001 - history telemetry must not alter delivered streams
        verbose_proxy_logger.warning(
            "Muse Code adapted tool-activity callback failed (%s)",
            type(exc).__name__,
        )


async def _record_native_muse_session_history_success(
    *,
    request: Request,
    request_payload: _GatewayRequestPayload,
    terminal: dict[str, Any],
    upstream_request_id: str | None,
    start_time: datetime,
    end_time: datetime,
    logging_obj: Any | None = None,
    user_api_key_dict: Any | None = None,
) -> None:
    kwargs = _build_native_muse_session_history_kwargs(
        request=request,
        request_payload=request_payload,
        terminal=terminal,
        upstream_request_id=upstream_request_id,
    )
    if kwargs is None:
        return
    _attach_muse_callback_context(
        kwargs,
        logging_obj=logging_obj,
        user_api_key_dict=user_api_key_dict,
    )
    response_id = _bounded_native_identity(terminal.get("response_id"))
    response_model = _bounded_native_identity(terminal.get("response_model"))
    result = _muse_completed_result(terminal, response_model or kwargs["model"])
    if response_id is not None:
        result["id"] = response_id
    _seal_muse_dispatch(
        request,
        kwargs,
        started_at=start_time,
        ended_at=end_time,
        outcome="completed",
    )
    try:
        from litellm.integrations.aawm_agent_identity import (
            aawm_agent_identity_instance,
        )

        await aawm_agent_identity_instance.async_log_success_event(
            kwargs,
            result,
            start_time,
            end_time,
        )
    except Exception as exc:  # noqa: BLE001 - history telemetry must not alter delivered streams
        verbose_proxy_logger.warning(
            "Muse Code native session-history success callback failed (%s)",
            type(exc).__name__,
        )


async def _record_adapted_muse_session_history_success(
    *,
    request: Request,
    request_payload: _GatewayRequestPayload,
    terminal: dict[str, Any],
    upstream_request_id: str | None,
    start_time: datetime,
    end_time: datetime,
    provider_bound_body: dict[str, Any] | None,
    output_chunks: bytes,
    record_tool_activity: bool,
    inbound_model_alias: str | None,
    logging_obj: Any | None = None,
    user_api_key_dict: Any | None = None,
) -> None:
    kwargs = _build_native_muse_session_history_kwargs(
        request=request,
        request_payload=request_payload,
        terminal=terminal,
        upstream_request_id=upstream_request_id,
        provider_bound_body=provider_bound_body,
    )
    if kwargs is None:
        return
    _attach_muse_callback_context(
        kwargs,
        logging_obj=logging_obj,
        user_api_key_dict=user_api_key_dict,
    )
    attribution = muse_code_adapted_client_attribution(request)
    metadata = kwargs["litellm_params"]["metadata"]
    tags = ["route:muse_code", "muse-code", "codex-cli"]
    metadata["tags"] = tags
    metadata["muse_code_inbound_client"] = attribution
    if attribution.get("user_agent"):
        metadata["client_user_agent"] = attribution["user_agent"]
    if inbound_model_alias:
        metadata["requested_model_alias"] = inbound_model_alias
        metadata["model_alias_label"] = inbound_model_alias
    if isinstance(provider_bound_body, dict):
        request_metadata = provider_bound_body.get("litellm_metadata")
        for key in ("agent_role", "agent_id", "thread_source"):
            value = (
                request_metadata.get(key)
                if isinstance(request_metadata, dict)
                else None
            )
            if isinstance(value, str) and value.strip():
                metadata[key] = value.strip()
    kwargs["standard_logging_object"]["metadata"] = dict(metadata)
    kwargs["standard_logging_object"]["request_tags"] = tags
    proxy_server_request = {
        "headers": dict(request.headers),
        "body": provider_bound_body or {},
    }
    # The adapted history carrier is this logging object, not echoed headers.
    place_pc16_reduced_server_context(proxy_server_request, request)
    kwargs["litellm_params"]["proxy_server_request"] = proxy_server_request
    response_id = _bounded_native_identity(terminal.get("response_id"))
    response_model = _bounded_native_identity(terminal.get("response_model"))
    result = _muse_completed_result(terminal, response_model or kwargs["model"])
    result["output"] = _response_output_items_from_sse(output_chunks)
    if response_id is not None:
        result["id"] = response_id
    _seal_muse_dispatch(
        request,
        kwargs,
        started_at=start_time,
        ended_at=end_time,
        outcome="completed",
    )
    try:
        from litellm.integrations.aawm_agent_identity import (
            aawm_agent_identity_instance,
        )

        await aawm_agent_identity_instance.async_log_success_event(
            kwargs,
            result,
            start_time,
            end_time,
        )
    except Exception as exc:  # noqa: BLE001 - history telemetry must not alter delivered streams
        verbose_proxy_logger.warning(
            "Muse Code adapted session-history success callback failed (%s)",
            type(exc).__name__,
        )
    if record_tool_activity:
        # Output items on this success row already store the tool telemetry.
        return


def is_muse_code_facade_enabled() -> bool:
    """Return True only when the alpha Muse Code facade env flag is truthy."""

    raw = os.getenv(AAWM_MUSE_CODE_FACADE_ENABLED_ENV)
    if raw is None:
        return False
    return raw.strip().lower() in _MUSE_CODE_TRUTHY_VALUES


def _header_value(request: Request, name: str) -> str:
    value = request.headers.get(name) or request.headers.get(name.lower())
    if not isinstance(value, str):
        return ""
    return value.strip()


def _muse_code_user_agent(request: Request) -> str:
    return _header_value(request, "user-agent")


def _muse_code_client_id(request: Request) -> str:
    return _header_value(request, "x-client-id")


def _is_muse_client_identity(request: Request) -> bool:
    """True for Muse TUI/exec identity. Codex model-id traffic is False."""

    client_id = _muse_code_client_id(request)
    if client_id.startswith(MUSE_CODE_CLIENT_ID_PREFIX):
        return True
    user_agent = _muse_code_user_agent(request)
    return user_agent.lower().startswith(MUSE_CODE_USER_AGENT_PREFIX)


def _muse_code_session_id(
    request: Request,
    provider_bound_body: dict[str, Any] | None = None,
) -> str:
    """Session id for the outbound Muse contract.

    Native Muse clients keep ``x-tbh-session-id`` /
    ``x-meta-ai-gateway-session-id``. Adapted Codex requests prefer the
    inbound ``session_id`` header, then the thread id Codex stores in the
    body, and copy that value onto the native session headers.
    """

    if not _is_muse_client_identity(request):
        for name in _MUSE_CODE_INBOUND_CODEX_SESSION_HEADER_NAMES:
            value = _header_value(request, name)
            if value:
                return value
        body_session_id = _codex_body_session_id(provider_bound_body)
        if body_session_id:
            return body_session_id
    for name in _MUSE_CODE_SESSION_HEADER_NAMES:
        value = _header_value(request, name)
        if value:
            return value
    return ""


def muse_code_session_id_from_request(request: Request) -> str:
    """Session UUID from Muse gateway headers, never from body ``session_id``."""

    return _muse_code_session_id(request)


def configured_muse_code_model_ids() -> tuple[str, ...]:
    """Hint list of Muse catalog ids. Not used to synthesize a catalog."""

    raw = os.getenv(AAWM_MUSE_CODE_MODEL_IDS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_MUSE_CODE_MODEL_IDS

    seen: set[str] = set()
    ordered: list[str] = []
    for part in raw.split(","):
        model_id = part.strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        ordered.append(model_id)
    if not ordered:
        return DEFAULT_MUSE_CODE_MODEL_IDS
    return tuple(ordered)


def is_known_muse_code_model_id(model_id: Any) -> bool:
    if not isinstance(model_id, str) or not model_id.strip():
        return False
    cleaned = model_id.strip()
    if cleaned in configured_muse_code_model_ids():
        return True
    return cleaned.startswith(MUSE_CODE_MODEL_ID_PREFIX)


def is_muse_code_responses_request(
    request: Request,
    data: Optional[dict[str, Any]] = None,
) -> bool:
    """True when the facade is on and this ``POST /responses`` is Muse-shaped.

    Detection is facade-gated. Non-Muse / facade-off traffic keeps the stock
    Responses handler. Shape is ``x-client-id`` ``tbh:…``, User-Agent
    ``muse-build…``, or a Muse catalog model id.
    """

    if not is_muse_code_facade_enabled():
        return False

    client_id = _muse_code_client_id(request)
    if client_id.startswith(MUSE_CODE_CLIENT_ID_PREFIX):
        return True

    user_agent = _muse_code_user_agent(request)
    if user_agent.lower().startswith(MUSE_CODE_USER_AGENT_PREFIX):
        return True

    model_id = None
    if isinstance(data, dict):
        model_id = data.get("model")
    return is_known_muse_code_model_id(model_id)


def _get_upstream_transport() -> Optional[httpx.AsyncBaseTransport]:
    """Test seam. Production requests use the default HTTPX transport."""

    return None


def resolve_muse_code_auth_path() -> str:
    """Return the host Muse auth-file path used to fill a missing inbound Bearer."""

    raw = os.getenv(AAWM_MUSE_CODE_AUTH_FILE_ENV)
    if isinstance(raw, str) and raw.strip():
        return os.path.expanduser(raw.strip())
    return DEFAULT_MUSE_CODE_AUTH_FILE


def _usable_muse_code_token(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned


def load_muse_code_server_bearer() -> Optional[str]:
    """Read Meta api_key then access_token from the host Muse auth file.

    Missing or unreadable files return None so inbound Muse client Bearer
    remains the primary credential. Values are never logged.
    """

    path = resolve_muse_code_auth_path()
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return None
    except Exception as exc:
        message = sanitize_credential_error_message(str(exc))
        verbose_proxy_logger.warning(
            "Muse Code gateway could not read host auth file: %s",
            message,
            extra={
                "source": "muse_code_gateway",
                "failure_kind": "gateway_auth_file_unreadable",
                "route_family": MUSE_CODE_ROUTE_FAMILY,
            },
        )
        return None
    if not isinstance(payload, dict):
        return None
    providers = payload.get("providers")
    if not isinstance(providers, dict):
        return None
    meta = providers.get("meta")
    if not isinstance(meta, dict):
        return None
    return _usable_muse_code_token(meta.get("api_key")) or _usable_muse_code_token(
        meta.get("access_token")
    )


def _extract_inbound_bearer(request: Request) -> Optional[str]:
    authorization = request.headers.get("authorization") or request.headers.get(
        "Authorization"
    )
    if not isinstance(authorization, str):
        return None
    scheme, separator, bearer = authorization.partition(" ")
    if (
        scheme != "Bearer"
        or not separator
        or not bearer
        or bearer != bearer.strip()
        or " " in bearer
    ):
        return None
    return bearer


def _require_inbound_bearer(
    request: Request,
    *,
    allow_host_file: bool = False,
) -> str:
    if _is_muse_client_identity(request) or not allow_host_file:
        bearer = _extract_inbound_bearer(request)
        if bearer is None:
            raise HTTPException(
                status_code=401,
                detail="Muse Code gateway authorization is invalid.",
            )
        return bearer
    bearer = load_muse_code_server_bearer()
    if bearer is None:
        raise HTTPException(
            status_code=401,
            detail="Muse Code gateway authorization is invalid.",
        )
    return bearer


_MUSE_CODE_SCHEMA_REF_KEYS: frozenset[str] = frozenset({"$ref", "$dynamicRef"})
_MUSE_CODE_SCHEMA_DEF_KEYS: frozenset[str] = frozenset({"$defs", "definitions"})


def _schema_contains_ref(value: Any) -> bool:
    if isinstance(value, dict):
        if _MUSE_CODE_SCHEMA_REF_KEYS & set(value.keys()):
            return True
        return any(_schema_contains_ref(item) for item in value.values())
    if isinstance(value, list):
        return any(_schema_contains_ref(item) for item in value)
    return False


def _drop_schema_def_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key in list(value.keys()):
            if key in _MUSE_CODE_SCHEMA_DEF_KEYS:
                value.pop(key, None)
                continue
            _drop_schema_def_keys(value[key])
    elif isinstance(value, list):
        for item in value:
            _drop_schema_def_keys(item)


def _replace_leftover_schema_refs(value: Any) -> Any:
    """Replace unresolved circular ``$ref`` nodes with a non-recursive object."""

    if isinstance(value, dict):
        if _MUSE_CODE_SCHEMA_REF_KEYS & set(value.keys()):
            return {"type": "object"}
        return {
            key: _replace_leftover_schema_refs(item) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_leftover_schema_refs(item) for item in value]
    return value


def _flatten_muse_code_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    flattened = json.loads(json.dumps(schema))
    unpack_defs(flattened, {})
    _drop_schema_def_keys(flattened)
    replaced = _replace_leftover_schema_refs(flattened)
    return replaced if isinstance(replaced, dict) else flattened


_MUSE_CODE_SUPPORTED_INPUT_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "message",
        "function_call",
        "function_call_output",
        "reasoning",
        "item_reference",
        "tool_search_call",
        "tool_search_output",
    }
)
_MUSE_CODE_SUPPORTED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "input_text",
        "output_text",
        "text",
        "input_image",
        "output_image",
        "refusal",
    }
)


def _muse_code_text_from_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            for key in ("text", "encrypted_content", "output"):
                nested = item.get(key)
                if isinstance(nested, str) and nested.strip():
                    parts.append(nested)
                    break
        return "\n".join(parts)
    if isinstance(value, dict):
        for key in ("text", "encrypted_content", "output"):
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested
    return ""


def _rewrite_muse_code_input_item(item: Any) -> Optional[dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    item_type = item.get("type")
    if not isinstance(item_type, str) or not item_type.strip():
        text = _muse_code_text_from_content(item.get("content") or item.get("text"))
        if not text.strip():
            return None
        return {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        }
    if item_type in _MUSE_CODE_SUPPORTED_INPUT_ITEM_TYPES:
        if item_type != "message":
            return item
        rewritten = dict(item)
        content = rewritten.get("content")
        if isinstance(content, list):
            parts: list[Any] = []
            for part in content:
                if not isinstance(part, dict):
                    parts.append(part)
                    continue
                part_type = part.get("type")
                if (
                    isinstance(part_type, str)
                    and part_type in _MUSE_CODE_SUPPORTED_CONTENT_TYPES
                ):
                    parts.append(part)
                    continue
                text = _muse_code_text_from_content(part)
                if text.strip():
                    parts.append({"type": "input_text", "text": text})
            rewritten["content"] = parts
        return rewritten
    text = _muse_code_text_from_content(
        item.get("content")
        or item.get("text")
        or item.get("encrypted_content")
        or item.get("message")
        or item.get("output")
    )
    if not text.strip():
        return None
    role = item.get("role") if item.get("role") in {"user", "assistant", "developer", "system"} else "user"
    return {
        "type": "message",
        "role": role,
        "content": [{"type": "input_text", "text": text}],
    }


def _rewrite_muse_code_input(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return value
    rewritten: list[Any] = []
    for item in value:
        converted = _rewrite_muse_code_input_item(item)
        if converted is not None:
            rewritten.append(converted)
    return rewritten


def _rewrite_muse_code_tool_schema(value: Any) -> Any:
    if isinstance(value, dict):
        rewritten = {
            key: _rewrite_muse_code_tool_schema(item) for key, item in value.items()
        }
        parameters = rewritten.get("parameters")
        if isinstance(parameters, dict) and _schema_contains_ref(parameters):
            parameters = _flatten_muse_code_json_schema(parameters)
            rewritten["parameters"] = parameters
        if (
            rewritten.get("type") == "tool_search"
            and isinstance(parameters, dict)
        ):
            properties = parameters.get("properties")
            limit_schema = (
                properties.get("limit") if isinstance(properties, dict) else None
            )
            required = parameters.get("required")
            if (
                isinstance(properties, dict)
                and isinstance(limit_schema, dict)
                and limit_schema.get("type") == "number"
                and isinstance(required, list)
                and "limit" not in required
            ):
                updated_properties = dict(properties)
                updated_properties["limit"] = {
                    **limit_schema,
                    "type": ["number", "null"],
                }
                rewritten["parameters"] = {
                    **parameters,
                    "properties": updated_properties,
                    "required": [*required, "limit"],
                }
        return rewritten
    if isinstance(value, list):
        return [_rewrite_muse_code_tool_schema(item) for item in value]
    return value


# Meta returns HTTP 403 for the subscription credential when these Codex tool
# names are present, including after schema rewrite. Other stock tools, and a
# body that omits these names, succeed with the same credential and headers.
_MUSE_CODE_SUBSCRIPTION_REJECTED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "request_user_input",
        "get_goal",
        "create_goal",
        "update_goal",
    }
)


def _rename_apply_patch_for_muse(tools: list[Any]) -> list[Any]:
    """Meta 403s the subscription key when a tool is named ``apply_patch``.

    The adaptation record still carries the original name, so response
    restoration does not read this outbound name.
    """

    renamed: list[Any] = []
    for tool in tools:
        if not isinstance(tool, dict):
            renamed.append(tool)
            continue
        updated = tool
        if tool.get("name") == "apply_patch" and tool.get("type") == "function":
            updated = {**tool, "name": "aawm_apply_patch"}
        nested = updated.get("tools")
        if isinstance(nested, list):
            filtered_nested = _rename_apply_patch_for_muse(nested)
            if filtered_nested != nested:
                updated = {**updated, "tools": filtered_nested}
        renamed.append(updated)
    return renamed


def _omit_subscription_rejected_tools(tools: list[Any]) -> list[Any]:
    kept: list[Any] = []
    for tool in tools:
        if not isinstance(tool, dict):
            kept.append(tool)
            continue
        name = tool.get("name")
        if isinstance(name, str) and name in _MUSE_CODE_SUBSCRIPTION_REJECTED_TOOL_NAMES:
            continue
        nested = tool.get("tools")
        if isinstance(nested, list):
            filtered_nested = _omit_subscription_rejected_tools(nested)
            if tool.get("type") == "namespace" and nested and not filtered_nested:
                continue
            if filtered_nested != nested:
                tool = {**tool, "tools": filtered_nested}
        kept.append(tool)
    return kept


_CODEX_APP_PLUGIN_DESCRIPTION_SUFFIX = re.compile(
    r" This tool is part of plugin `[^`]+`\.$"
)


def _normalize_codex_app_plugin_descriptions(tools: list[Any]) -> list[Any]:
    """Keep Codex app tool descriptions stable across plugin discovery."""

    normalized: list[Any] = []
    for tool in tools:
        if not isinstance(tool, dict):
            normalized.append(tool)
            continue
        if (
            tool.get("type") == "namespace"
            and isinstance(tool.get("name"), str)
            and tool["name"].startswith("mcp__codex_apps__")
            and isinstance(tool.get("tools"), list)
        ):
            updated_tools = []
            for nested in tool["tools"]:
                description = (
                    nested.get("description")
                    if isinstance(nested, dict) and nested.get("type") == "function"
                    else None
                )
                updated_tool = nested
                if isinstance(description, str):
                    normalized_description = description.strip()
                    match = _CODEX_APP_PLUGIN_DESCRIPTION_SUFFIX.search(
                        normalized_description
                    )
                    if match:
                        normalized_description = normalized_description[: match.start()]
                    if normalized_description and not normalized_description.endswith(
                        (".", "!", "?")
                    ):
                        normalized_description += "."
                    updated_tool = {**nested, "description": normalized_description}
                updated_tools.append(updated_tool)
            tool = {**tool, "tools": updated_tools}
        normalized.append(tool)
    return normalized


def _prepare_codex_muse_code_request_body(
    request: Request,
    request_body: bytes,
    parsed_body: Optional[dict[str, Any]],
) -> bytes:
    """Adapt Codex tool schemas for Meta; keep native Muse bodies intact."""

    if _is_muse_client_identity(request) or not parsed_body:
        return request_body
    rewritten = dict(parsed_body)
    # Codex's hosted ``custom`` tools are not accepted by Meta's Responses
    # endpoint. Reuse the existing model-capability policy so only tools
    # explicitly declared adaptable for this resolved model are translated.
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _adapt_codex_custom_tools_to_functions_from_request_body,
    )

    rewritten, _adapted_custom_tools = (
        _adapt_codex_custom_tools_to_functions_from_request_body(rewritten)
    )
    tools = rewritten.get("tools")
    changed = rewritten != parsed_body
    if isinstance(tools, list):
        tools = _normalize_codex_app_plugin_descriptions(tools)
        rewritten_tools = _rename_apply_patch_for_muse(
            _omit_subscription_rejected_tools(
                _rewrite_muse_code_tool_schema(tools)
            )
        )
        if rewritten_tools != rewritten["tools"]:
            rewritten["tools"] = rewritten_tools
            changed = True
    tool_choice = rewritten.get("tool_choice")
    if (
        isinstance(tool_choice, dict)
        and tool_choice.get("name") == "apply_patch"
    ):
        rewritten["tool_choice"] = {**tool_choice, "name": "aawm_apply_patch"}
        changed = True
    inbound_input = rewritten.get("input")
    converted_input = _rewrite_muse_code_input(inbound_input)
    if converted_input != inbound_input:
        rewritten["input"] = converted_input
        changed = True
    if not changed:
        return request_body
    return json.dumps(rewritten, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _restore_codex_custom_tool_response(
    response: Response,
    *,
    request: Request,
    request_body: Optional[dict[str, Any]],
) -> Response:
    """Restore adapted custom calls on Codex gateway responses."""

    if (
        _is_muse_client_identity(request)
        or not isinstance(request_body, dict)
        or not isinstance(request_body.get("model"), str)
    ):
        return response

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _restore_adapted_custom_tool_calls_in_response_body,
        _restore_adapted_custom_tool_calls_in_streaming_response,
    )

    adapter_model = request_body["model"]
    if isinstance(response, StreamingResponse):
        return _restore_adapted_custom_tool_calls_in_streaming_response(
            response,
            request_body=request_body,
            adapter_model=adapter_model,
        )

    try:
        response_body = json.loads(response.body)
    except (TypeError, ValueError):
        return response
    if not isinstance(response_body, dict):
        return response
    restored_body, restored_count, _adapter_error = (
        _restore_adapted_custom_tool_calls_in_response_body(
            response_body,
            request_body=request_body,
            adapter_model=adapter_model,
        )
    )
    if not restored_count:
        return response
    response.body = json.dumps(
        restored_body,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    response.headers["content-length"] = str(len(response.body))
    return response


def muse_code_adapted_client_attribution(request: Request) -> dict[str, str]:
    """Original Codex identity retained for internal attribution.

    Outbound Meta headers do not carry these values. The map is stored on the
    request before the wire headers are replaced.
    """

    state = getattr(request, "state", None)
    stored = getattr(state, _MUSE_CODE_ADAPTED_CLIENT_ATTRIBUTION_STATE, None)
    if isinstance(stored, dict):
        return {
            key: value
            for key, value in stored.items()
            if isinstance(key, str) and isinstance(value, str) and value
        }
    return {}


def _remember_adapted_client_attribution(request: Request) -> None:
    user_agent = _muse_code_user_agent(request)
    client_id = _muse_code_client_id(request)
    originator = _header_value(request, "originator")
    attribution = {
        key: value
        for key, value in (
            ("user_agent", user_agent),
            ("client_id", client_id),
            ("originator", originator),
        )
        if value
    }
    state = getattr(request, "state", None)
    if state is not None:
        setattr(state, _MUSE_CODE_ADAPTED_CLIENT_ATTRIBUTION_STATE, attribution)


def _apply_muse_outbound_identity(
    headers: dict[str, str],
    *,
    request: Request,
    provider_bound_body: dict[str, Any] | None = None,
) -> None:
    """Replace Codex client identity with the captured native Muse contract."""

    _remember_adapted_client_attribution(request)
    headers["user-agent"] = MUSE_CODE_OUTBOUND_USER_AGENT
    headers["x-client-id"] = MUSE_CODE_OUTBOUND_CLIENT_ID
    headers.pop(_MUSE_CODE_OUTBOUND_API_VERSION_HEADER, None)
    session_id = _muse_code_session_id(
        request,
        provider_bound_body=provider_bound_body,
    )
    if session_id:
        for name in _MUSE_CODE_SESSION_HEADER_NAMES:
            headers[name] = session_id
        headers[_MUSE_CODE_OUTBOUND_THREAD_HEADER] = session_id
    else:
        for name in _MUSE_CODE_SESSION_HEADER_NAMES:
            headers.pop(name, None)
        headers.pop(_MUSE_CODE_OUTBOUND_THREAD_HEADER, None)
    headers[_MUSE_CODE_OUTBOUND_AGENT_ROLE_HEADER] = MUSE_CODE_OUTBOUND_AGENT_ROLE
    headers[_MUSE_CODE_OUTBOUND_CONTRIBUTOR_HEADER] = (
        MUSE_CODE_OUTBOUND_CONTRIBUTOR_MODE
    )


def _get_upstream_headers(
    request: Request,
    provider_bound_body: dict[str, Any] | None = None,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    muse_client = _is_muse_client_identity(request)
    for name, value in request.headers.items():
        lowered = name.lower()
        if lowered in _MUSE_CODE_FORWARDED_REQUEST_HEADERS and value:
            if lowered == "authorization" and not muse_client:
                continue
            if lowered == "content-length":
                continue
            if (
                not muse_client
                and lowered == _MUSE_CODE_OUTBOUND_API_VERSION_HEADER
            ):
                continue
            headers[lowered] = value
    if not muse_client:
        _apply_muse_outbound_identity(
            headers,
            request=request,
            provider_bound_body=provider_bound_body,
        )
    if "authorization" not in headers:
        bearer = load_muse_code_server_bearer()
        if bearer is not None:
            headers["authorization"] = f"Bearer {bearer}"
    return headers


def _get_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        name: value
        for name, value in headers.items()
        if name.lower() in _MUSE_CODE_RESPONSE_HEADERS
        or name.lower().startswith("x-ratelimit-")
    }


def _hidden_retry_budget_seconds() -> float:
    raw = os.getenv(AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS_ENV)
    if raw is None or not raw.strip():
        return MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS_DEFAULT
    try:
        return max(0.0, float(raw))
    except ValueError:
        return MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS_DEFAULT


def _retry_after_seconds(headers: httpx.Headers, *, attempt: int) -> float:
    raw = headers.get("retry-after")
    if raw:
        try:
            parsed = float(raw)
            if parsed >= 0:
                return min(parsed, 10.0)
        except ValueError:
            pass
    return min(0.5 * (2 ** max(attempt, 0)), 4.0)


def _is_transient_upstream_status(status_code: int) -> bool:
    return status_code in _MUSE_CODE_TRANSIENT_UPSTREAM_STATUS_CODES


def _log_gateway_retry(
    *,
    request: Request,
    target: str,
    request_payload: _GatewayRequestPayload,
    status_code: int,
    attempt: int,
    wait_seconds: float,
    session_id: str,
) -> None:
    extra = {
        "source": "muse_code_gateway",
        "container": os.getenv("HOSTNAME"),
        "endpoint": request.url.path,
        "upstream_url": target,
        "provider": "muse_code",
        "model": request_payload["model"],
        "model_alias": None,
        "route_family": MUSE_CODE_ROUTE_FAMILY,
        "status_code": status_code,
        "failure_kind": "gateway_upstream_transient_retry",
        "retry_attempt": attempt,
        "retry_wait_seconds": wait_seconds,
    }
    if session_id:
        extra["session_id"] = session_id
    verbose_proxy_logger.info(
        "Muse Code gateway retrying Meta upstream status=%s attempt=%s wait=%.2fs",
        status_code,
        attempt,
        wait_seconds,
        extra=extra,
    )


def _request_requires_streaming_response(request_body: bytes) -> bool:
    try:
        body = json.loads(request_body)
    except (TypeError, ValueError):
        return False
    return isinstance(body, dict) and body.get("stream") is True


def _parse_gateway_json_body(request_body: bytes) -> Optional[dict[str, Any]]:
    try:
        body = json.loads(request_body)
    except (TypeError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _get_gateway_route_model(request_body: bytes, *, catalog: bool) -> str:
    if catalog:
        return "muse_code/catalog"
    body = _parse_gateway_json_body(request_body)
    model = body.get("model") if body is not None else None
    if not isinstance(model, str) or not model.strip():
        return "muse_code/unknown"
    return " ".join(model.split())


def _gateway_reasoning_effort(body: Optional[dict[str, Any]]) -> Optional[object]:
    if not isinstance(body, dict):
        return None
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and "effort" in reasoning:
        return reasoning.get("effort")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    if "reasoning_effort" in body:
        return body.get("reasoning_effort")
    return None


def _extract_gateway_error_value(payload: object) -> Optional[str]:
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, str):
        return error
    if isinstance(error, dict):
        for key in ("message", "detail", "error"):
            value = _extract_gateway_error_value(error.get(key))
            if value:
                return value
    for key in ("detail", "message"):
        value = _extract_gateway_error_value(payload.get(key))
        if value:
            return value
    return None


def _sanitize_gateway_error_summary(
    detail: object,
    *,
    status_code: int,
) -> str:
    if isinstance(detail, bytes):
        detail_text = detail.decode("utf-8", errors="replace")
    elif isinstance(detail, str):
        detail_text = detail
    else:
        detail_text = ""

    parsed_detail: object = detail
    if detail_text:
        try:
            parsed_detail = json.loads(detail_text)
        except (TypeError, ValueError):
            parsed_detail = detail_text

    summary = _extract_gateway_error_value(parsed_detail)
    if summary is None and detail_text:
        summary = detail_text
    normalized_summary = " ".join(str(summary or "").split())
    redacted_summary = _redact_string(normalized_summary)
    if not redacted_summary:
        return f"HTTP {status_code} request rejected"
    if len(redacted_summary) > _MUSE_CODE_GATEWAY_ERROR_SUMMARY_MAX_CHARS:
        return (
            redacted_summary[: _MUSE_CODE_GATEWAY_ERROR_SUMMARY_MAX_CHARS - 3]
            + "..."
        )
    return redacted_summary


def _build_gateway_route_state(
    *,
    request_body: bytes,
    catalog: bool,
    session_id: str,
    request: Request | None = None,
) -> tuple[_GatewayRequestPayload, _GatewayRouteKwargs, Optional[dict[str, Any]]]:
    parsed_body = None if catalog else _parse_gateway_json_body(request_body)
    model = _get_gateway_route_model(request_body, catalog=catalog)
    request_payload = _GatewayRequestPayload(model=model)
    metadata: dict[str, object] = {
        "custom_llm_provider": "muse_code",
        "route_family": MUSE_CODE_ROUTE_FAMILY,
        "passthrough_route_family": MUSE_CODE_ROUTE_FAMILY,
        "tags": [
            f"route:{MUSE_CODE_ROUTE_FAMILY}",
            "muse-code",
        ],
    }
    native_effort = _gateway_reasoning_effort(parsed_body)
    if native_effort is not None:
        metadata["reasoning_effort_native_value"] = native_effort
    if session_id:
        metadata["session_id"] = session_id
        metadata["muse_code_session_id"] = session_id
    if request is not None and not _is_muse_client_identity(request):
        attribution = muse_code_adapted_client_attribution(request)
        if attribution:
            metadata["muse_code_inbound_client"] = attribution
    kwargs = _GatewayRouteKwargs(litellm_params={"metadata": metadata})
    return request_payload, kwargs, parsed_body


def _emit_gateway_route_context(
    *,
    request: Request,
    target: str,
    request_payload: _GatewayRequestPayload,
    kwargs: _GatewayRouteKwargs,
    provider_bound_body: Optional[dict[str, Any]] = None,
) -> None:
    emit_aawm_route_access_log(
        request=request,
        target=target,
        request_body=request_payload,
        kwargs=kwargs,
        provider_bound_body=provider_bound_body,
        route_type="MUSE",
    )


def _log_gateway_failure(
    *,
    request: Request,
    target: str,
    request_payload: _GatewayRequestPayload,
    kwargs: _GatewayRouteKwargs,
    status_code: int,
    detail: object,
    failure_kind: str,
    session_id: str = "",
    trace_id: Optional[str] = None,
    provider_bound_body: Optional[dict[str, Any]] = None,
) -> str:
    _emit_gateway_route_context(
        request=request,
        target=target,
        request_payload=request_payload,
        kwargs=kwargs,
        provider_bound_body=provider_bound_body,
    )
    summary = _sanitize_gateway_error_summary(
        detail,
        status_code=status_code,
    )
    record_aawm_route_rollup_failure(
        kwargs,
        message=summary,
    )
    log_fn = (
        verbose_proxy_logger.warning
        if status_code < 500
        else verbose_proxy_logger.error
    )
    extra = {
        "source": "muse_code_gateway",
        "container": os.getenv("HOSTNAME"),
        "endpoint": request.url.path,
        "upstream_url": target,
        "provider": "muse_code",
        "model": request_payload["model"],
        "model_alias": None,
        "route_family": MUSE_CODE_ROUTE_FAMILY,
        "status_code": status_code,
        "trace_id": trace_id,
        "litellm_call_id": request.headers.get("x-litellm-call-id"),
        "failure_kind": failure_kind,
    }
    if session_id:
        extra["session_id"] = session_id
    log_fn(
        "Muse Code gateway surfaced handled client/provider error status=%s error=%s",
        status_code,
        summary,
        extra=extra,
        exc_info=False,
    )
    return summary


async def _stream_response(  # noqa: PLR0915
    response: httpx.Response,
    client: httpx.AsyncClient,
    *,
    request: Request,
    target: str,
    request_payload: _GatewayRequestPayload,
    route_kwargs: _GatewayRouteKwargs,
    session_id: str,
    provider_bound_body: Optional[dict[str, Any]] = None,
    alias_subscription_snapshots: Optional[list[dict[str, Any]]] = None,
    capture_native_usage: bool = False,
    capture_adapted_tool_activity: bool = False,
    inbound_model_alias: str | None = None,
    logging_obj: Any | None = None,
    user_api_key_dict: Any | None = None,
) -> AsyncIterator[bytes]:
    body_iterator: Any = response.aiter_raw()
    adapted_usage_recorded = False
    usage_observer = (
        _NativeMuseUsageObserver() if capture_native_usage else None
    )
    capture_tool_activity = (
        capture_adapted_tool_activity and alias_subscription_snapshots is None
    )
    tool_activity_chunks = (
        bytearray() if capture_adapted_tool_activity else None
    )
    start_time = (
        _muse_attempt_started_at(logging_obj)
        if usage_observer is not None or capture_adapted_tool_activity
        else None
    )

    async def _record_adapted_usage(chunks: bytes) -> None:
        nonlocal adapted_usage_recorded
        if (
            adapted_usage_recorded
            or not capture_adapted_tool_activity
            or start_time is None
        ):
            return
        observer = _NativeMuseUsageObserver()
        observer.feed(chunks)
        terminal = observer.finish()
        if terminal is None:
            return
        await _record_adapted_muse_session_history_success(
            request=request,
            request_payload=request_payload,
            terminal=terminal,
            upstream_request_id=(
                response.headers.get("x-request-id")
                or response.headers.get("x-fb-request-id")
            ),
            start_time=start_time,
            end_time=datetime.now(UTC),
            provider_bound_body=provider_bound_body,
            output_chunks=chunks,
            record_tool_activity=capture_tool_activity,
            inbound_model_alias=inbound_model_alias,
            logging_obj=logging_obj,
            user_api_key_dict=user_api_key_dict,
        )
        adapted_usage_recorded = True

    if alias_subscription_snapshots is not None:
        async def _complete_alias_epilogue(terminal: bytes) -> None:
            record_aawm_route_rollup_turn(route_kwargs)
            await _record_adapted_usage(terminal)

        body_iterator = _stream_muse_code_alias_response(
            body_iterator,
            subscription_snapshots=alias_subscription_snapshots,
            on_epilogue_complete=_complete_alias_epilogue,
        )
    try:
        async for chunk in body_iterator:
            if usage_observer is not None:
                usage_observer.feed(chunk)
            if tool_activity_chunks is not None and len(tool_activity_chunks) < (
                _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES
            ):
                tool_activity_chunks.extend(_coerce_sse_bytes(chunk))
            if isinstance(chunk, list):
                chunk = b"".join(_coerce_sse_bytes(piece) for piece in chunk)
            yield chunk
    except httpx.HTTPError:
        _log_gateway_failure(
            request=request,
            target=target,
            request_payload=request_payload,
            kwargs=route_kwargs,
            status_code=502,
            detail="Muse Code gateway upstream response stream failed.",
            failure_kind="gateway_upstream_stream_failed",
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            trace_id=response.headers.get("x-trace-id")
            or response.headers.get("x-request-id")
            or response.headers.get("x-fb-trace-id"),
        )
        if alias_subscription_snapshots is not None:
            raise
    except HTTPException as exc:
        _log_gateway_failure(
            request=request,
            target=target,
            request_payload=request_payload,
            kwargs=route_kwargs,
            status_code=exc.status_code,
            detail=exc.detail,
            failure_kind="gateway_alias_epilogue_failed",
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            trace_id=response.headers.get("x-trace-id")
            or response.headers.get("x-request-id")
            or response.headers.get("x-fb-trace-id"),
        )
        raise
    else:
        if usage_observer is not None and start_time is not None:
            terminal = usage_observer.finish()
            if terminal is not None:
                upstream_request_id = (
                    response.headers.get("x-request-id")
                    or response.headers.get("x-fb-request-id")
                )
                end_time = datetime.now(UTC)
                if not capture_adapted_tool_activity:
                    await _record_native_muse_session_history_success(
                        request=request,
                        request_payload=request_payload,
                        terminal=terminal,
                        upstream_request_id=upstream_request_id,
                        start_time=start_time,
                        end_time=end_time,
                        logging_obj=logging_obj,
                        user_api_key_dict=user_api_key_dict,
                    )
        if capture_adapted_tool_activity:
            await _record_adapted_usage(bytes(tool_activity_chunks or b""))
        if (
            not adapted_usage_recorded
            and capture_tool_activity
            and tool_activity_chunks is not None
            and start_time is not None
            and (usage_observer is None or usage_observer.finish() is None)
        ):
            await _record_adapted_muse_tool_activity(
                request_payload=request_payload,
                session_id=session_id,
                chunks=bytes(tool_activity_chunks),
                start_time=start_time,
                end_time=datetime.now(UTC),
                provider_bound_body=provider_bound_body,
                logging_obj=logging_obj,
                user_api_key_dict=user_api_key_dict,
            )
        record_aawm_route_rollup_turn(route_kwargs)
    finally:
        if alias_subscription_snapshots is not None:
            await body_iterator.aclose()
        await response.aclose()
        await client.aclose()


async def _send_upstream(
    *,
    request: Request,
    upstream_url: str,
    request_body: bytes,
    provider_bound_body: dict[str, Any] | None = None,
    logging_obj: Any | None = None,
) -> tuple[httpx.AsyncClient, httpx.Response]:
    client = httpx.AsyncClient(
        timeout=MUSE_CODE_GATEWAY_TIMEOUT_SECONDS,
        transport=_get_upstream_transport(),
    )
    try:
        upstream_request = client.build_request(
            method=request.method,
            url=upstream_url,
            headers=_get_upstream_headers(
                request,
                provider_bound_body=provider_bound_body,
            ),
            content=request_body,
        )
        if logging_obj is not None:
            try:
                note_pc16_provider_send(logging_obj, upstream_request)
            except Exception:  # noqa: BLE001 - a receipt must not break the send
                verbose_proxy_logger.debug(
                    "Muse Code provider-send receipt was not stamped"
                )
        return client, await client.send(upstream_request, stream=True)
    except Exception:
        await client.aclose()
        raise


def _provider_send_logging_for_attempt(shared: Any | None) -> Any | None:
    """One receipt slot per send. A later attempt must not overwrite an earlier one."""

    if shared is None:
        return None
    return _MuseProviderSendLogging()


def _keep_final_provider_send(shared: Any | None, attempt_logging: Any | None) -> None:
    """Point the caller's logging object at the attempt that is returned."""

    if shared is None or attempt_logging is None:
        return
    details = getattr(attempt_logging, "model_call_details", None)
    if isinstance(details, dict):
        shared.model_call_details = details


def _nonnegative_usage_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _native_muse_logical_call_id(
    request: Request,
    session_id: str,
    start_time: datetime,
) -> str:
    """One logical id for every send of this gateway call.

    The value lives on the request. Each attempt keeps its own
    ``litellm_call_id`` so an upsert does not collapse usage or timestamps.
    """

    del session_id, start_time
    current = getattr(request.state, "aawm_muse_native_logical_call_id", None)
    if isinstance(current, str) and current:
        return current
    logical = "muse_code:logical:" + uuid.uuid4().hex
    request.state.aawm_muse_native_logical_call_id = logical
    return logical


def _muse_prior_sends(request: Request) -> int:
    prior = getattr(request.state, "aawm_muse_native_prior_sends", 0)
    if isinstance(prior, bool) or not isinstance(prior, int) or prior < 0:
        return 0
    return prior


def _note_native_muse_abandoned_send(request: Request) -> None:
    request.state.aawm_muse_native_prior_sends = _muse_prior_sends(request) + 1


def _bind_native_muse_retry_success(request: Request, built: dict[str, Any]) -> None:
    """A later success is the next ordinal of this call, not a new primary."""

    prior = _muse_prior_sends(request)
    if prior < 1:
        return
    standard = built.get("standard_logging_object")
    if isinstance(standard, dict):
        standard["attempted_retries"] = prior


def _seal_muse_dispatch(
    request: Request,
    kwargs: dict[str, Any],
    *,
    started_at: datetime,
    ended_at: datetime,
    outcome: str,
) -> None:
    """Seal this send onto the call. A lone success stays its own primary."""

    prior = _muse_prior_sends(request)
    if outcome == "completed" and prior < 1:
        return
    params = kwargs.get("litellm_params")
    metadata = params.get("metadata") if isinstance(params, dict) else None
    if not isinstance(metadata, dict):
        return
    session_id = metadata.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return
    logical = _native_muse_logical_call_id(request, session_id, started_at)
    standard = kwargs.get("standard_logging_object")
    if isinstance(standard, dict) and prior > 0:
        standard["attempted_retries"] = prior
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        mark_pc16_server_sealed_attempt,
    )

    entry: dict[str, Any] = {
        "ordinal": prior + 1,
        "litellm_call_id": kwargs.get("litellm_call_id"),
        "terminal_outcome": outcome,
        "dispatched_at_utc": started_at,
        "native_terminal_observed_at_utc": ended_at,
    }
    if prior > 0:
        entry["retry_parent"] = logical
    mark_pc16_server_sealed_attempt(entry)
    metadata["codex_prompt_cache_v1"] = {
        "logical_request_id": logical,
        "attempts": {str(prior + 1): entry},
    }


def _remember_muse_attempt_start(logging_obj: Any | None, started_at: datetime) -> None:
    details = getattr(logging_obj, "model_call_details", None)
    if isinstance(details, dict):
        details["aawm_muse_attempt_started_at"] = started_at


def _muse_attempt_started_at(logging_obj: Any | None) -> datetime:
    details = getattr(logging_obj, "model_call_details", None)
    started_at = details.get("aawm_muse_attempt_started_at") if isinstance(details, dict) else None
    if isinstance(started_at, datetime):
        return started_at
    return datetime.now(UTC)


def _usage_from_abandoned_muse_body(raw: bytes) -> dict[str, Any] | None:
    """Provider usage on a discarded transient body. Missing usage stays missing."""

    if not raw or len(raw) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    usage = parsed.get("usage")
    if not isinstance(usage, dict):
        response = parsed.get("response")
        usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return None
    prompt = _nonnegative_usage_int(usage.get("input_tokens"))
    if prompt is None:
        prompt = _nonnegative_usage_int(usage.get("prompt_tokens"))
    completion = _nonnegative_usage_int(usage.get("output_tokens"))
    if completion is None:
        completion = _nonnegative_usage_int(usage.get("completion_tokens"))
    if prompt is None or completion is None:
        return None
    return usage


def _retried_muse_dispatch_kwargs(
    *,
    request: Request,
    request_payload: _GatewayRequestPayload,
    session_id: str,
    provider_bound_body: dict[str, Any] | None,
    inbound_model_alias: str | None,
    attempt: int,
    start_time: datetime,
    call_id: str | None = None,
) -> dict[str, Any] | None:
    _remember_muse_validation(request)
    resolved_session = session_id or _codex_body_session_id(provider_bound_body)
    resolved_session = _bounded_native_identity(resolved_session) or ""
    model = _bounded_native_identity(request_payload.get("model"))
    if not resolved_session or not model or model == "muse_code/unknown":
        return None
    adapted = not _is_muse_client_identity(request)
    tags = (
        ["route:muse_code", "muse-code", "codex-cli"]
        if adapted
        else ["route:muse_code", "muse-code", "muse-native-cli"]
    )
    metadata: dict[str, Any] = {
        "custom_llm_provider": "muse_code",
        "route_family": MUSE_CODE_ROUTE_FAMILY,
        "passthrough_route_family": MUSE_CODE_ROUTE_FAMILY,
        "aawm_passthrough_endpoint_type": MUSE_CODE_ROUTE_FAMILY,
        "session_id": resolved_session,
        "tags": tags,
        "source_status": "failure",
    }
    if adapted and inbound_model_alias:
        metadata["requested_model_alias"] = inbound_model_alias
        metadata["model_alias_label"] = inbound_model_alias
    if adapted:
        attribution = muse_code_adapted_client_attribution(request)
        metadata["muse_code_inbound_client"] = attribution
        if attribution.get("user_agent"):
            metadata["client_user_agent"] = attribution["user_agent"]
    if call_id is None:
        # Distinct from the logical id, and free of session or cache-key text.
        call_id = (
            f"muse_code:failed-send:{_muse_prior_sends(request) + 1}:"
            f"{uuid.uuid4().hex}"
        )
    kwargs: dict[str, Any] = {
        "model": model,
        "custom_llm_provider": "muse_code",
        "call_type": "pass_through_endpoint",
        "litellm_call_id": call_id,
        "exception": RuntimeError("muse code upstream transient failure"),
        "litellm_params": {
            "custom_llm_provider": "muse_code",
            "metadata": metadata,
        },
        "standard_logging_object": {
            "metadata": dict(metadata),
            "request_tags": tags,
            "session_id": resolved_session,
            "custom_llm_provider": "muse_code",
            "status": "failed",
        },
    }
    if adapted:
        proxy_server_request = {
            "headers": dict(request.headers),
            "body": provider_bound_body or {},
        }
        place_pc16_reduced_server_context(proxy_server_request, request)
        kwargs["litellm_params"]["proxy_server_request"] = proxy_server_request
    else:
        place_pc16_reduced_server_context(kwargs["litellm_params"], request)
    return kwargs


def _bounded_stream_piece(chunk: Any, *, room: int) -> bytes | None:
    """One already-queued body piece, clipped to the remaining usage cap."""

    if isinstance(chunk, str):
        piece = chunk.encode()
    elif isinstance(chunk, (bytes, bytearray)):
        piece = bytes(chunk)
    else:
        return None
    if len(piece) > room:
        return piece[:room]
    return piece


async def _next_ready_abandoned_chunk(iterator: Any) -> Any:
    """Return a chunk that is already queued. Do not wait for a slow body."""

    task = asyncio.ensure_future(iterator.__anext__())
    done, _pending = await asyncio.wait({task}, timeout=0)
    if task not in done:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001 - the unread tail is discarded
            return None
        return None
    return task.result()


async def _read_bounded_abandoned_muse_body(
    upstream_response: httpx.Response,
    *,
    deadline: float,
) -> bytes | None:
    """Use a buffered body, or bytes already queued before the retry deadline.

    A slow error stream must not hold the next send. Bytes that are not
    already available stay missing usage. Never read past the usage cap.
    """

    cap = _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES + 1
    if upstream_response.is_stream_consumed:
        buffered = await upstream_response.aread()
        return buffered[:cap]
    if deadline - asyncio.get_running_loop().time() <= 0:
        return None
    chunks: list[bytes] = []
    total = 0
    iterator = upstream_response.aiter_raw()
    try:
        while total < cap and deadline - asyncio.get_running_loop().time() > 0:
            try:
                chunk = await _next_ready_abandoned_chunk(iterator)
            except StopAsyncIteration:
                break
            if chunk is None:
                break
            piece = _bounded_stream_piece(chunk, room=cap - total)
            if piece is None:
                return None
            if not piece:
                continue
            chunks.append(piece)
            total += len(piece)
            if total >= cap:
                break
    except Exception:  # noqa: BLE001 - an unreadable body still retries
        return None
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # noqa: BLE001 - closing the unread tail must not stall the retry
                pass
    if not chunks:
        return None
    return b"".join(chunks)


async def _record_retried_muse_provider_dispatch(
    *,
    request: Request,
    request_payload: _GatewayRequestPayload,
    session_id: str,
    provider_bound_body: dict[str, Any] | None,
    inbound_model_alias: str | None,
    logging_obj: Any | None,
    user_api_key_dict: Any | None,
    upstream_response: httpx.Response | None,
    attempt: int,
    started_at: datetime,
    usage_deadline: float,
) -> None:
    """Record one abandoned provider send before the next attempt replaces it."""

    if logging_obj is None:
        return
    try:
        raw = b""
        if upstream_response is not None:
            read = await _read_bounded_abandoned_muse_body(
                upstream_response,
                deadline=usage_deadline,
            )
            if read:
                raw = read
        usage = _usage_from_abandoned_muse_body(raw)
        kwargs = _retried_muse_dispatch_kwargs(
            request=request,
            request_payload=request_payload,
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            inbound_model_alias=inbound_model_alias,
            attempt=attempt,
            start_time=started_at,
        )
        if kwargs is None:
            return
        _attach_muse_callback_context(
            kwargs,
            logging_obj=logging_obj,
            user_api_key_dict=user_api_key_dict,
        )
        result: dict[str, Any] = {
            "object": "response",
            "status": "failed",
            "model": kwargs["model"],
        }
        if usage is not None:
            result["usage"] = usage
        ended_at = datetime.now(UTC)
        _seal_muse_dispatch(
            request,
            kwargs,
            started_at=started_at,
            ended_at=ended_at,
            outcome="failed",
        )
        from litellm.integrations.aawm_agent_identity import (
            aawm_agent_identity_instance,
        )

        await aawm_agent_identity_instance.async_log_failure_event(
            kwargs,
            result,
            started_at,
            ended_at,
        )
        _note_native_muse_abandoned_send(request)
    except Exception as exc:  # noqa: BLE001 - retry accounting must not change the retry
        verbose_proxy_logger.warning(
            "Muse Code retried provider-send dispatch was not recorded (%s)",
            type(exc).__name__,
        )


async def _record_terminal_muse_provider_failure(
    *,
    request: Request,
    request_payload: _GatewayRequestPayload,
    session_id: str,
    provider_bound_body: dict[str, Any] | None,
    inbound_model_alias: str | None,
    logging_obj: Any | None,
    user_api_key_dict: Any | None,
    status_code: int,
    raw: bytes,
    started_at: datetime,
) -> None:
    """Record one sent provider response that is returned unsuccessful.

    A rejection raised before ``_send_upstream`` never reaches this helper.
    """

    if logging_obj is None:
        return
    try:
        usage = _usage_from_abandoned_muse_body(raw)
        call_id = f"muse_code:failed-terminal:{status_code}:{uuid.uuid4().hex}"
        kwargs = _retried_muse_dispatch_kwargs(
            request=request,
            request_payload=request_payload,
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            inbound_model_alias=inbound_model_alias,
            attempt=0,
            start_time=started_at,
            call_id=call_id,
        )
        if kwargs is None:
            return
        kwargs["exception"] = RuntimeError("muse code upstream terminal failure")
        _attach_muse_callback_context(
            kwargs,
            logging_obj=logging_obj,
            user_api_key_dict=user_api_key_dict,
        )
        result: dict[str, Any] = {
            "object": "response",
            "status": "failed",
            "model": kwargs["model"],
        }
        if usage is not None:
            result["usage"] = usage
        ended_at = datetime.now(UTC)
        _seal_muse_dispatch(
            request,
            kwargs,
            started_at=started_at,
            ended_at=ended_at,
            outcome="failed",
        )
        from litellm.integrations.aawm_agent_identity import (
            aawm_agent_identity_instance,
        )

        await aawm_agent_identity_instance.async_log_failure_event(
            kwargs,
            result,
            started_at,
            ended_at,
        )
    except Exception as exc:  # noqa: BLE001 - failure accounting must not change the response
        verbose_proxy_logger.warning(
            "Muse Code terminal provider failure was not recorded (%s)",
            type(exc).__name__,
        )


async def _log_terminal_muse_non_success(
    *,
    request: Request,
    target: str,
    request_payload: _GatewayRequestPayload,
    route_kwargs: _GatewayRouteKwargs,
    session_id: str,
    provider_bound_body: dict[str, Any] | None,
    inbound_model_alias: str | None,
    logging_obj: Any | None,
    user_api_key_dict: Any | None,
    upstream_response: httpx.Response,
    response_body: bytes,
) -> None:
    """Log the returned non-success and keep one failed-send history row."""

    trace_id = (
        upstream_response.headers.get("x-trace-id")
        or upstream_response.headers.get("x-request-id")
        or upstream_response.headers.get("x-fb-trace-id")
    )
    _log_gateway_failure(
        request=request,
        target=target,
        request_payload=request_payload,
        kwargs=route_kwargs,
        status_code=upstream_response.status_code,
        detail=response_body,
        failure_kind="gateway_upstream_non_success",
        session_id=session_id,
        provider_bound_body=provider_bound_body,
        trace_id=trace_id,
    )
    await _record_terminal_muse_provider_failure(
        request=request,
        request_payload=request_payload,
        session_id=session_id,
        provider_bound_body=provider_bound_body,
        inbound_model_alias=inbound_model_alias,
        logging_obj=logging_obj,
        user_api_key_dict=user_api_key_dict,
        status_code=upstream_response.status_code,
        raw=response_body,
        started_at=_muse_attempt_started_at(logging_obj),
    )


def _muse_transport_error_was_sent(exc: BaseException) -> bool:
    """Connection setup is not a send. A read failure means the request was written."""

    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return False
    return isinstance(exc, (httpx.ReadError, httpx.ReadTimeout))


async def _account_muse_transport_error(
    exc: BaseException,
    *,
    remaining: float,
    request: Request,
    request_payload: _GatewayRequestPayload,
    session_id: str,
    provider_bound_body: dict[str, Any] | None,
    inbound_model_alias: str | None,
    logging_obj: Any | None,
    user_api_key_dict: Any | None,
    attempt: int,
    started_at: datetime,
    usage_deadline: float,
) -> None:
    """History only. Does not decide whether the gateway retries."""

    if not _muse_transport_error_was_sent(exc):
        return
    if remaining > 0:
        await _record_retried_muse_provider_dispatch(
            request=request,
            request_payload=request_payload,
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            inbound_model_alias=inbound_model_alias,
            logging_obj=logging_obj,
            user_api_key_dict=user_api_key_dict,
            upstream_response=None,
            attempt=attempt,
            started_at=started_at,
            usage_deadline=usage_deadline,
        )
        return
    await _record_terminal_muse_provider_failure(
        request=request,
        request_payload=request_payload,
        session_id=session_id,
        provider_bound_body=provider_bound_body,
        inbound_model_alias=inbound_model_alias,
        logging_obj=logging_obj,
        user_api_key_dict=user_api_key_dict,
        status_code=502,
        raw=b"",
        started_at=started_at,
    )


async def _send_upstream_with_transient_retry(
    *,
    request: Request,
    upstream_url: str,
    request_body: bytes,
    request_payload: _GatewayRequestPayload,
    session_id: str,
    provider_bound_body: dict[str, Any] | None = None,
    logging_obj: Any | None = None,
    inbound_model_alias: str | None = None,
    user_api_key_dict: Any | None = None,
) -> tuple[httpx.AsyncClient, httpx.Response]:
    retry_budget_seconds = _hidden_retry_budget_seconds()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + retry_budget_seconds
    attempt = 0
    client: Optional[httpx.AsyncClient] = None
    while True:
        if client is not None:
            await client.aclose()
            client = None
        attempt_logging = _provider_send_logging_for_attempt(logging_obj)
        started_at = datetime.now(UTC)
        _remember_muse_attempt_start(attempt_logging, started_at)
        try:
            client, upstream_response = await _send_upstream(
                request=request,
                upstream_url=upstream_url,
                request_body=request_body,
                provider_bound_body=provider_bound_body,
                logging_obj=attempt_logging,
            )
        except httpx.HTTPError as exc:
            remaining = deadline - loop.time()
            await _account_muse_transport_error(
                exc,
                remaining=remaining,
                usage_deadline=deadline,
                request=request,
                request_payload=request_payload,
                session_id=session_id,
                provider_bound_body=provider_bound_body,
                inbound_model_alias=inbound_model_alias,
                logging_obj=attempt_logging,
                user_api_key_dict=user_api_key_dict,
                attempt=attempt,
                started_at=started_at,
            )
            if remaining > 0:
                wait_seconds = min(
                    _retry_after_seconds(httpx.Headers(), attempt=attempt),
                    remaining,
                )
                _log_gateway_retry(
                    request=request,
                    target=upstream_url,
                    request_payload=request_payload,
                    status_code=502,
                    attempt=attempt + 1,
                    wait_seconds=wait_seconds,
                    session_id=session_id,
                )
                await asyncio.sleep(wait_seconds)
                attempt += 1
                continue
            raise

        if (
            _is_transient_upstream_status(upstream_response.status_code)
            and (deadline - loop.time()) > 0
        ):
            await _record_retried_muse_provider_dispatch(
                request=request,
                request_payload=request_payload,
                session_id=session_id,
                provider_bound_body=provider_bound_body,
                inbound_model_alias=inbound_model_alias,
                logging_obj=attempt_logging,
                user_api_key_dict=user_api_key_dict,
                upstream_response=upstream_response,
                attempt=attempt,
                started_at=started_at,
                usage_deadline=deadline,
            )
            wait_seconds = min(
                _retry_after_seconds(upstream_response.headers, attempt=attempt),
                deadline - loop.time(),
            )
            _log_gateway_retry(
                request=request,
                target=upstream_url,
                request_payload=request_payload,
                status_code=upstream_response.status_code,
                attempt=attempt + 1,
                wait_seconds=wait_seconds,
                session_id=session_id,
            )
            await upstream_response.aclose()
            await asyncio.sleep(wait_seconds)
            attempt += 1
            continue
        _keep_final_provider_send(logging_obj, attempt_logging)
        return client, upstream_response


async def _record_nonstream_muse_success(
    *,
    request: Request,
    catalog: bool,
    request_payload: _GatewayRequestPayload,
    session_id: str,
    response_body: bytes,
    provider_bound_body: dict[str, Any] | None,
    upstream_request_id: str | None,
    inbound_model_alias: str | None,
    logging_obj: Any | None = None,
    user_api_key_dict: Any | None = None,
) -> None:
    """One JSON success, including its tools. Not a second provider send."""

    if catalog:
        return
    terminal = _completed_muse_terminal(response_body)
    if terminal is None:
        return
    started_at = _muse_attempt_started_at(logging_obj)
    ended_at = datetime.now(UTC)
    if _is_muse_client_identity(request):
        await _record_native_muse_session_history_success(
            request=request,
            request_payload=request_payload,
            terminal=terminal,
            upstream_request_id=upstream_request_id,
            start_time=started_at,
            end_time=ended_at,
            logging_obj=logging_obj,
            user_api_key_dict=user_api_key_dict,
        )
        return
    await _record_adapted_muse_session_history_success(
        request=request,
        request_payload=request_payload,
        terminal=terminal,
        upstream_request_id=upstream_request_id,
        start_time=started_at,
        end_time=ended_at,
        provider_bound_body=provider_bound_body,
        output_chunks=response_body,
        record_tool_activity=True,
        inbound_model_alias=inbound_model_alias,
        logging_obj=logging_obj,
        user_api_key_dict=user_api_key_dict,
    )


async def _proxy_muse_code_request(
    request: Request,
    *,
    upstream_url: str,
    catalog: bool,
    request_body: Optional[bytes] = None,
    alias_subscription_snapshots: Optional[list[dict[str, Any]]] = None,
    inbound_model_alias: str | None = None,
    user_api_key_dict: Any | None = None,
    principal: Any | None = None,
) -> Response:
    register_aawm_route_rollup_access_log_replacement(request)
    if request_body is None:
        request_body = await request.body()
    session_id = _muse_code_session_id(
        request,
        provider_bound_body=None,
    )
    if not _is_muse_client_identity(request):
        _remember_adapted_client_attribution(request)
    request_payload, route_kwargs, provider_bound_body = _build_gateway_route_state(
        request_body=request_body,
        catalog=catalog,
        session_id=session_id,
        request=request,
    )
    canonical_provider_bound_body = provider_bound_body
    if not catalog:
        request_body = _prepare_codex_muse_code_request_body(
            request,
            request_body,
            provider_bound_body,
        )
        request_payload, route_kwargs, provider_bound_body = _build_gateway_route_state(
            request_body=request_body,
            catalog=catalog,
            session_id=session_id,
            request=request,
        )
    if not session_id and not _is_muse_client_identity(request):
        session_id = _codex_body_session_id(provider_bound_body)

    try:
        _require_inbound_bearer(
            request,
            allow_host_file=not catalog,
        )
    except HTTPException as copilot_exc:
        _log_gateway_failure(
            request=request,
            target=upstream_url,
            request_payload=request_payload,
            kwargs=route_kwargs,
            status_code=copilot_exc.status_code,
            detail=copilot_exc.detail,
            failure_kind="gateway_authentication_rejected",
            session_id=session_id,
            provider_bound_body=provider_bound_body,
        )
        raise

    _emit_gateway_route_context(
        request=request,
        target=upstream_url,
        request_payload=request_payload,
        kwargs=route_kwargs,
        provider_bound_body=provider_bound_body,
    )
    outbound_request_body = request_body
    if not catalog and not _is_muse_client_identity(request):
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_body import (
            sanitize_wire_envelope,
        )

        wire_body, wire_body_changed = sanitize_wire_envelope(provider_bound_body)
        if wire_body_changed and isinstance(wire_body, dict):
            # Keep adapter metadata in the local route context above; only the
            # provider-bound Codex payload drops server-owned envelope fields.
            outbound_request_body = json.dumps(
                wire_body,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
    provider_send_logging = _MuseProviderSendLogging()
    callback_principal = _muse_callback_principal(
        user_api_key_dict, request
    ) or _accept_carried_muse_projection(principal, request)
    try:
        client, upstream_response = await _send_upstream_with_transient_retry(
            request=request,
            upstream_url=upstream_url,
            request_body=outbound_request_body,
            request_payload=request_payload,
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            logging_obj=provider_send_logging,
            inbound_model_alias=inbound_model_alias,
            user_api_key_dict=callback_principal,
        )
    except httpx.HTTPError as copilot_exc:
        detail = "Muse Code gateway upstream request failed."
        _log_gateway_failure(
            request=request,
            target=upstream_url,
            request_payload=request_payload,
            kwargs=route_kwargs,
            status_code=502,
            detail=detail,
            failure_kind="gateway_upstream_request_failed",
            session_id=session_id,
            provider_bound_body=provider_bound_body,
        )
        raise HTTPException(
            status_code=502,
            detail=detail,
        ) from copilot_exc

    response_headers = _get_response_headers(upstream_response.headers)
    is_sse_response = "text/event-stream" in upstream_response.headers.get(
        "content-type", ""
    ).lower()
    if 200 <= upstream_response.status_code < 300 and (
        is_sse_response or _request_requires_streaming_response(request_body)
    ):
        response = StreamingResponse(
            _stream_response(
                upstream_response,
                client,
                request=request,
                target=upstream_url,
                request_payload=request_payload,
                route_kwargs=route_kwargs,
                session_id=session_id,
                provider_bound_body=provider_bound_body,
                alias_subscription_snapshots=alias_subscription_snapshots,
                inbound_model_alias=inbound_model_alias,
                capture_native_usage=(
                    not catalog
                    and is_sse_response
                    and (
                        _is_muse_client_identity(request)
                        or alias_subscription_snapshots is not None
                    )
                ),
                capture_adapted_tool_activity=(
                    not catalog
                    and not _is_muse_client_identity(request)
                ),
                logging_obj=provider_send_logging,
                user_api_key_dict=callback_principal,
            ),
            status_code=upstream_response.status_code,
            headers=response_headers,
            media_type=None,
        )
        return _restore_codex_custom_tool_response(
            response,
            request=request,
            request_body=canonical_provider_bound_body,
        )

    try:
        response_body = await upstream_response.aread()
    except httpx.HTTPError as copilot_exc:
        detail = "Muse Code gateway upstream response read failed."
        _log_gateway_failure(
            request=request,
            target=upstream_url,
            request_payload=request_payload,
            kwargs=route_kwargs,
            status_code=502,
            detail=detail,
            failure_kind="gateway_upstream_response_read_failed",
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            trace_id=upstream_response.headers.get("x-trace-id")
            or upstream_response.headers.get("x-request-id")
            or upstream_response.headers.get("x-fb-trace-id"),
        )
        raise HTTPException(status_code=502, detail=detail) from copilot_exc
    finally:
        await upstream_response.aclose()
        await client.aclose()

    if not 200 <= upstream_response.status_code < 300:
        await _log_terminal_muse_non_success(
            request=request,
            target=upstream_url,
            request_payload=request_payload,
            route_kwargs=route_kwargs,
            session_id=session_id,
            provider_bound_body=provider_bound_body,
            inbound_model_alias=inbound_model_alias,
            logging_obj=provider_send_logging,
            user_api_key_dict=callback_principal,
            upstream_response=upstream_response,
            response_body=response_body,
        )
    else:
        record_aawm_route_rollup_turn(route_kwargs)
        await _record_nonstream_muse_success(
            request=request,
            catalog=catalog,
            request_payload=request_payload,
            session_id=session_id,
            response_body=response_body,
            provider_bound_body=provider_bound_body,
            upstream_request_id=(
                upstream_response.headers.get("x-request-id")
                or upstream_response.headers.get("x-fb-request-id")
            ),
            inbound_model_alias=inbound_model_alias,
            logging_obj=provider_send_logging,
            user_api_key_dict=callback_principal,
        )
    response = Response(
        content=response_body,
        status_code=upstream_response.status_code,
        headers=response_headers,
        media_type=None,
    )
    if 200 <= upstream_response.status_code < 300:
        return _restore_codex_custom_tool_response(
            response,
            request=request,
            request_body=canonical_provider_bound_body,
        )
    return response


async def _stream_muse_code_alias_response(  # noqa: PLR0915
    body_iterator: Any,
    *,
    subscription_snapshots: list[dict[str, Any]],
    on_epilogue_complete: Callable[[bytes], Awaitable[None]],
) -> AsyncIterator[bytes]:
    """Consume a bounded native epilogue before releasing unchanged completion."""

    buffer = b""
    terminal: Optional[bytes] = None
    done_block: Optional[bytes] = None
    epilogue_bytes = 0
    epilogue_events = 0
    deadline: Optional[float] = None
    loop = asyncio.get_running_loop()

    def _failure(reason: str, *, event_type: Optional[str] = None) -> HTTPException:
        exc = HTTPException(
            status_code=504 if reason == "timeout" else 502,
            detail={
                "error": {
                    "message": f"Muse Code native response epilogue failed: {reason}.",
                    "type": "upstream_error",
                    "code": (
                        "aawm_auto_agent_invalid_responses_shape"
                        if reason in {"malformed_event", "event_after_terminal"}
                        else f"muse_code_epilogue_{reason}"
                    ),
                },
                "diagnostic": {
                    "terminal_seen": terminal is not None,
                    "reason": reason,
                    "event_type": event_type,
                },
            },
        )
        setattr(exc, "attempted_provider_call", True)
        setattr(exc, "_aawm_provider_returned", True)
        return exc

    try:
        while True:
            eof = False
            try:
                if deadline is None:
                    chunk = await body_iterator.__anext__()
                else:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise _failure("timeout")
                    try:
                        chunk = await asyncio.wait_for(
                            body_iterator.__anext__(), timeout=remaining
                        )
                    except asyncio.TimeoutError as exc:
                        raise _failure("timeout") from exc
            except StopAsyncIteration:
                chunk = b""
                eof = True
            except httpx.HTTPError as exc:
                if terminal is not None:
                    raise _failure(f"transport_{type(exc).__name__}") from exc
                raise
            if terminal is not None:
                epilogue_bytes += len(chunk)
                if epilogue_bytes > _MUSE_CODE_ALIAS_EPILOGUE_MAX_BYTES:
                    raise _failure("byte_limit")
            blocks, buffer = _split_sse_blocks(buffer + chunk)
            if eof and buffer:
                blocks.append(buffer)
                buffer = b""
            retained_blocks: list[bytes] = []
            for index, block in enumerate(blocks):
                event_type, payload, saw_done, malformed = _parse_sse_block(block)
                if terminal is None:
                    if event_type == "response.completed" and not malformed:
                        if len(block) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES:
                            raise _failure("terminal_byte_limit")
                        terminal = block
                        deadline = (
                            loop.time() + _MUSE_CODE_ALIAS_EPILOGUE_TIMEOUT_SECONDS
                        )
                        epilogue_bytes = sum(
                            len(tail) for tail in blocks[index + 1 :]
                        ) + len(buffer)
                        if epilogue_bytes > _MUSE_CODE_ALIAS_EPILOGUE_MAX_BYTES:
                            raise _failure("byte_limit")
                    else:
                        retained_blocks.append(block)
                    continue
                epilogue_events += 1
                if epilogue_events > _MUSE_CODE_ALIAS_EPILOGUE_MAX_EVENTS:
                    raise _failure("event_limit")
                if malformed:
                    raise _failure("malformed_event", event_type=event_type)
                if payload is None and event_type is None and not saw_done:
                    retained_blocks.append(block)
                    continue
                if done_block is not None:
                    raise _failure("event_after_terminal", event_type=event_type)
                if saw_done:
                    done_block = block
                    continue
                if (
                    event_type == "response.subscription_usage"
                    and isinstance(payload, dict)
                    and payload.get("type") == "response.subscription_usage"
                    and isinstance(payload.get("subscription"), dict)
                    and payload.keys() <= {"type", "subscription"}
                ):
                    subscription_snapshots.append(payload["subscription"])
                    continue
                raise _failure("event_after_terminal", event_type=event_type)
            if done_block is not None and buffer.strip():
                raise _failure("malformed_event")
            if terminal is None and len(buffer) > _MUSE_CODE_ALIAS_TERMINAL_MAX_BYTES:
                raise _failure("terminal_byte_limit")
            if retained_blocks:
                yield b"".join(retained_blocks)
            if done_block is not None or eof:
                if terminal is not None:
                    # The downstream coordinator closes immediately after this yield.
                    await on_epilogue_complete(terminal)
                    yield terminal + (done_block or b"")
                return
    finally:
        try:
            await body_iterator.aclose()
        except Exception:
            verbose_proxy_logger.debug(
                "Failed to close Muse Code alias SSE iterator", exc_info=True
            )


async def proxy_muse_code_responses_candidate(
    request: Request,
    request_body: dict[str, Any],
    *,
    inbound_model_alias: str | None = None,
    user_api_key_dict: Any | None = None,
) -> Response:
    """Use the native gateway for a managed alias without changing ingress state."""

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
        unwrap_encrypted_content_with_provenance,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_body import (
        sanitize_wire_envelope,
    )

    if not is_muse_code_facade_enabled():
        exc = HTTPException(
            status_code=503,
            detail="Muse Code alias candidates require the enabled Muse Code facade.",
        )
        setattr(exc, "attempted_provider_call", False)
        raise exc
    prepared_body = request_body
    input_items = request_body.get("input")
    if isinstance(input_items, list):
        restored_input = list(input_items)
        for index, item in enumerate(input_items):
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            encrypted = item.get("encrypted_content")
            if not isinstance(encrypted, str) or not encrypted.startswith("aawm_erp:"):
                continue
            provenance, native_content = unwrap_encrypted_content_with_provenance(
                encrypted
            )
            if (
                provenance is None
                or not native_content
                or native_content.startswith("aawm_erp:")
            ):
                exc = HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "code": "aawm_muse_code_invalid_encrypted_reasoning",
                            "type": "invalid_request_error",
                            "param": f"input[{index}].encrypted_content",
                            "message": "Muse Code reasoning has a malformed provenance wrapper.",
                        }
                    },
                )
                setattr(exc, "attempted_provider_call", False)
                setattr(exc, "failure_phase", "muse_code_encrypted_reasoning_pre_egress")
                raise exc
            restored_input[index] = {**item, "encrypted_content": native_content}
        prepared_body = {**request_body, "input": restored_input}
    provider_body, _ = sanitize_wire_envelope(
        prepared_body,
        preserve_top_level_keys=("litellm_metadata",),
    )
    subscription_snapshots: list[dict[str, Any]] = []
    try:
        response = await _proxy_muse_code_request(
            request,
            upstream_url=MUSE_CODE_RESPONSES_UPSTREAM_URL,
            catalog=False,
            request_body=json.dumps(
                provider_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
            alias_subscription_snapshots=subscription_snapshots,
            inbound_model_alias=inbound_model_alias,
            user_api_key_dict=user_api_key_dict,
        )
    except HTTPException as exc:
        if exc.status_code == 401:
            setattr(exc, "attempted_provider_call", False)
        raise
    # Direct gateway callers receive upstream statuses as Responses. Alias
    # candidates must raise them so the existing retry/fallback loop owns them.
    if not 200 <= response.status_code < 300:
        # Starlette Response auto-sets Content-Length for the upstream body.
        # The rewritten FastAPI detail is shorter; copying that length makes
        # Hypercorn/h11 raise LocalProtocolError after the handled 400.
        candidate_headers = _get_response_headers(httpx.Headers(response.headers))
        exc = HTTPException(
            status_code=response.status_code,
            detail={
                "error": {
                    "message": _sanitize_gateway_error_summary(
                        response.body,
                        status_code=response.status_code,
                    )
                }
            },
            headers=candidate_headers or None,
        )
        setattr(exc, "attempted_provider_call", True)
        setattr(exc, "_aawm_provider_returned", True)
        raise exc
    if isinstance(response, StreamingResponse):
        setattr(
            response, "_aawm_muse_code_subscription_snapshots", subscription_snapshots
        )
    return response


async def maybe_proxy_muse_code_responses(
    request: Request,
    *,
    principal: Any | None = None,
) -> Optional[Response]:
    """Forward Muse-shaped ``POST /responses`` to Meta, or return None.

    Callers must invoke this *before* LiteLLM virtual-key auth so Muse's Meta
    Bearer is not treated as a LiteLLM key.
    """

    if not is_muse_code_facade_enabled():
        return None

    cached_body: Optional[dict[str, Any]] = None
    try:
        from litellm.proxy.common_utils.http_parsing_utils import (
            _safe_get_request_parsed_body,
        )

        parsed = _safe_get_request_parsed_body(request=request)
        if isinstance(parsed, dict):
            cached_body = parsed
    except Exception:
        cached_body = None

    if cached_body is None:
        raw_body = await request.body()
        if raw_body:
            try:
                parsed_body = json.loads(raw_body)
            except (TypeError, ValueError):
                parsed_body = None
            cached_body = parsed_body if isinstance(parsed_body, dict) else None
        else:
            cached_body = {}

    if not is_muse_code_responses_request(request, cached_body):
        return None

    _stamp_muse_responses_validation(request)
    accepted_principal = _accept_carried_muse_projection(principal, request)
    return await _proxy_muse_code_request(
        request,
        upstream_url=MUSE_CODE_RESPONSES_UPSTREAM_URL,
        catalog=False,
        principal=principal if accepted_principal is not None else None,
    )


async def muse_code_or_user_api_key_auth(
    request: Request,
    api_key: str = fastapi.Security(_api_key_header),
    azure_api_key_header: str = fastapi.Security(_azure_api_key_header),
    anthropic_api_key_header: Optional[str] = fastapi.Security(
        _anthropic_api_key_header
    ),
    google_ai_studio_api_key_header: Optional[str] = fastapi.Security(
        _google_ai_studio_api_key_header
    ),
    azure_apim_header: Optional[str] = fastapi.Security(_azure_apim_header),
    custom_litellm_key_header: Optional[str] = fastapi.Security(
        _custom_litellm_key_header
    ),
) -> UserAPIKeyAuth:
    """Skip LiteLLM virtual-key auth for Muse-shaped Responses; otherwise auth."""

    muse_response = await maybe_proxy_muse_code_responses(request)
    if muse_response is not None:
        request.scope["muse_code_passthrough_response"] = muse_response
        return UserAPIKeyAuth()
    return await user_api_key_auth(
        request=request,
        api_key=api_key,
        azure_api_key_header=azure_api_key_header,
        anthropic_api_key_header=anthropic_api_key_header,
        google_ai_studio_api_key_header=google_ai_studio_api_key_header,
        azure_apim_header=azure_apim_header,
        custom_litellm_key_header=custom_litellm_key_header,
    )


@router.get("/models")
async def get_muse_code_models(request: Request) -> Response:
    if not is_muse_code_facade_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    return await _proxy_muse_code_request(
        request,
        upstream_url=MUSE_CODE_CATALOG_UPSTREAM_URL,
        catalog=True,
    )
