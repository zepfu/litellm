from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import json
import os
import re
import sys
import traceback
from base64 import b64encode
from collections import deque
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from math import isfinite
import time
from dataclasses import dataclass
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    NoReturn,
    Tuple,
    Union,
    cast,
)
from urllib.parse import parse_qsl, urlencode, urlparse
from uuid import UUID

import httpx
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    status,
)
from fastapi.responses import StreamingResponse
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.websockets import WebSocketState
from websockets.asyncio.client import connect
from websockets.exceptions import (
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidStatus,
)

import litellm
from litellm.integrations.aawm_session_history.grok_prompt_cache import (
    attach_continuity_metadata,
    record_forwarded_continuity,
)
from litellm.integrations.aawm_session_history.waits import (
    claim_request_call_id,
    wait_for,
)
from litellm._logging import (
    _redact_string,
    emit_aawm_error_intake_only,
    trigger_egress_guard_alert,
    verbose_aawm_route_logger,
    verbose_proxy_logger,
)
from litellm._uuid import uuid
from litellm.constants import MAXIMUM_TRACEBACK_LINES_TO_LOG, PASS_THROUGH_HEADER_PREFIX
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.aawm_passthrough_shape_capture import (
    capture_responses_failure_evidence,
    capture_passthrough_shape,
)

_capture_passthrough_error_shape = capture_passthrough_shape
from litellm.llms.anthropic.experimental_pass_through.providers.opencode_zen.constants import (
    _OPENCODE_GO_CREDENTIAL_FAMILY,
    _OPENCODE_GO_TARGET_FAMILY,
    _OPENCODE_ZEN_CREDENTIAL_FAMILY,
    _OPENCODE_ZEN_TARGET_FAMILY,
)
from litellm.llms.xai.route_descriptors import (
    GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
    GROK_NATIVE_OAUTH_ROUTE_FAMILY,
    XAI_OAUTH_CREDENTIAL_FAMILY,
    XAI_OAUTH_ROUTE_FAMILY,
    get_xai_target_route_family,
    validate_xai_oauth_api_target,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.passthrough import BasePassthroughUtils
from litellm.proxy._types import (
    ConfigFieldInfo,
    ConfigFieldUpdate,
    LiteLLMRoutes,
    PassThroughEndpointResponse,
    PassThroughGenericEndpoint,
    ProxyException,
    UserAPIKeyAuth,
    hash_token,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.aawm_route_logging import (
    build_aawm_route_access_log_line,  # noqa: F401 - re-exported for existing tests/callers
    emit_aawm_route_access_log,
    is_aawm_openai_passthrough_responses_ingress,
    record_aawm_route_rollup_failure,
    register_aawm_route_rollup_access_log_replacement,
)
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.litellm_pre_call_utils import clean_headers
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.alpha_probe_control import (
    ALPHA_OVERLOAD_PROBE_PLAN_HEADER,
)
from litellm.proxy.common_utils.http_parsing_utils import (
    _read_request_body,
    _safe_get_request_headers,
)
from litellm.proxy.aawm_runtime_error_logging import (
    persist_agent_terminal_error,
)
from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body
from litellm.proxy.utils import get_server_root_path, normalize_route_for_root_path
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_generated_send_message_gate import (
    CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR,
    build_codex_send_message_output_gate,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.capacity_recovery import (
    CapacityRecoveryAction,
    CapacityRecoveryObservation,
    annotate_capacity_recovery,
    get_or_create_capacity_recovery_owner,
)
from litellm.responses.function_name_sanitization import (
    ResponsesFunctionNameRewrite,
    restore_function_names_in_responses_body,
    sanitize_responses_function_names,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    EndpointType,
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import (
    AllMessageValues,
    StandardLoggingUserAPIKeyMetadata,
    all_litellm_params,
)

# Keep these names defined before aawm_adapter_runtime imports. Package
# __init__ loads anthropic_adapter_calls, which imports the retryable-status
# frozenset at module scope while this file is still initializing.
PASSTHROUGH_PRE_FIRST_BYTE_RETRY_BACKOFF_SECONDS: Tuple[int, ...] = (
    5,
    15,
    30,
    60,
    120,
)
PASSTHROUGH_PRE_FIRST_BYTE_RETRYABLE_STATUS_CODES = frozenset(
    {500, 502, 503, 504, 520, 529}
)
# Wall-clock ceiling for shared pre-first-byte hidden retries (RR-056 / B2).
# Bounds total elapsed time across attempts + backoff, independent of per-attempt
# HTTP timeouts (which can be many minutes each and otherwise amplify outages).
# Override via AAWM_PASSTHROUGH_HIDDEN_RETRY_BUDGET_SECONDS.
# Set to 0 to disable the wall-clock bound (attempt-count limit still applies).
# Default equals the sum of the fixed backoff schedule so fast failures can still
# exercise the full attempt budget, while slow timed-out attempts abort early.
DEFAULT_PASSTHROUGH_PRE_FIRST_BYTE_HIDDEN_RETRY_BUDGET_SECONDS = float(
    sum(PASSTHROUGH_PRE_FIRST_BYTE_RETRY_BACKOFF_SECONDS)
)


class _PassthroughHiddenRetryBudgetTimeout(httpx.ReadTimeout):
    """The shared pre-first-byte retry budget canceled an in-flight attempt."""


_PASSTHROUGH_TERMINAL_RETRY_AFTER_MAX_SECONDS = 7200.0


_operational_passthrough_request: ContextVar[Any] = ContextVar(
    "aawm_operational_passthrough_request",
    default=None,
)

_OPERATIONAL_PASSTHROUGH_REQUEST_ATTR = (
    "_aawm_operational_passthrough_request"
)


def _set_operational_passthrough_request(
    request: Any,
) -> Token[Any]:
    return _operational_passthrough_request.set(request)


def get_operational_passthrough_request(
    kwargs: Optional[dict] = None,
) -> Any:
    """Return the live pass-through request on the internal operational path."""

    explicit_request = _get_explicit_operational_passthrough_request(kwargs)
    if explicit_request is not None:
        return explicit_request
    return _operational_passthrough_request.get()


def _bind_operational_passthrough_request_to_logging_obj(
    logging_obj: Any,
) -> Any:
    """Retain the live request on the operational logging object."""

    request = _operational_passthrough_request.get()
    if logging_obj is None or request is None:
        return None
    setattr(logging_obj, _OPERATIONAL_PASSTHROUGH_REQUEST_ATTR, request)
    return request


def _get_explicit_operational_passthrough_request(
    kwargs: Optional[dict],
) -> Any:
    """Read the request retained by supported operational boundaries."""

    if not isinstance(kwargs, dict):
        return None
    for key in ("logging_obj", "litellm_logging_obj"):
        request = getattr(
            kwargs.get(key),
            _OPERATIONAL_PASSTHROUGH_REQUEST_ATTR,
            None,
        )
        if request is not None:
            return request
    return None


from .aawm_adapter_runtime.repetitive_output import (
    _CleanupBoundAsyncIterator,
    bind_output_guard_to_streaming_response,
    maybe_reject_passthrough_responses_body,
    maybe_wrap_passthrough_responses_stream,
)
from .aawm_adapter_runtime.openai_responses_wire import (
    OpenAIResponsesBufferedResponse,
    OpenAIResponsesStreamingResponse,
    OpenAIResponsesWireDisposition,
    OpenAIResponsesWireState,
    OpenAIResponsesWireTrace,
    bind_openai_responses_wire_trace_to_request,
    wrap_openai_responses_stream,
)
from .aawm_adapter_runtime.openai_responses_body import (
    get_bound_openai_responses_wire_body,
)
from .aawm_text_watermark.config import load_text_watermark_config
from .aawm_text_watermark.response_hooks import (
    maybe_apply_passthrough_watermark_response,
    maybe_wrap_passthrough_watermark_responses_stream,
)
from .aawm_text_watermark.policy import (
    apply_request_watermark_egress,
)
from .aawm_alias_routing.output_guard_config import (
    output_guard_context_from_passthrough,
)
from .aawm_alias_routing import audit_persist as _aawm_audit_persist
from .aawm_alias_routing.audit_persist import _emit_aawm_terminal_error
from .aawm_adapter_runtime.deferred_success import (
    DeferredPassthroughSuccess,
    bind_deferred_success_holder,
)
from .aawm_adapter_runtime.openai_responses_events import (
    ResponsesEventPipeline,
    ResponsesWireEmission,
    attach_responses_emissions,
    create_responses_event_pipeline,
    responses_emissions_from_chunk,
)
from .streaming_handler import (
    RESPONSES_PRE_COMMIT_TRANSIENT_MAX_ATTEMPTS,
    RESPONSES_PRE_COMMIT_TRANSIENT_RETRY_WAIT_SECONDS,
    PassThroughStreamingHandler,
    ResponsesStreamPreCommitFailure,
    _RESPONSES_ORDINARY_RETRY_CLASSES,
    _RESPONSES_TRANSIENT_CAPACITY_CLASSES,
    _RESPONSES_TRANSIENT_STREAM_CLASSES,
)
from .aawm_adapter_runtime.codex_terminal_errors import (
    codex_verified_reset_at,
)
from .aawm_alias_routing.pre_commit_retry import (
    ClientDisconnectedCancellation,
    OpenAIAlphaCapacityRetryCoordinator,
    _build_openai_capacity_target_identity,
    await_with_client_disconnect,
    get_or_create_openai_alpha_capacity_retry_coordinator,
)
from .aawm_alias_routing.pre_commit_cleanup import (
    PrecommitCleanupTimeout,
    PrecommitFence,
    cancel_and_drain_precommit,
    ensure_precommit_send_active,
    run_fenced_precommit,
    run_with_precommit_cleanup_owner,
)
from litellm.llms.xai.managed_send_counter import (
    record_managed_xai_actual_send,
)
from .aawm_adapter_runtime.provider_call_ledger import (
    authorize_capacity_recovery_replay,
    ProviderCallLedgerExhausted,
    ProviderCallReplayBlocked,
    close_active_upstream_response,
    current_candidate_context,
    ensure_openai_wire_replay_allowed,
    get_or_create_openai_provider_call_ledger,
    get_request_openai_wire_commitment,
    get_request_provider_call_ledger,
    get_request_provider_call_ledger_snapshot,
    get_responses_first_semantic_commitment,
    get_responses_replay_commitment_reason,
    is_openai_capacity_recovery_safe,
    relax_openai_wire_replay_for_capacity,
    publish_reservation_metadata,
    publish_responses_replay_commitment,
    publish_wire_commitment_snapshot,
    record_transport_connection_attempt,
    register_active_upstream_response,
    responses_effective_provider_tools_allowed,
    clear_active_upstream_response,
)
from .aawm_adapter_runtime.codex_prompt_cache_native import (
    publish_prompt_cache_attempts,
    record_native_response_body,
    record_native_response_headers,
    seal_prompt_cache_attempt,
)
from .aawm_adapter_runtime.codex_prompt_cache_transport import (
    bind_prompt_cache_preparation,
    ensure_logical_prompt_cache_context,
    freeze_prompt_cache_attempt,
    get_logical_prompt_cache_context,
    mark_prompt_cache_undispatched,
    mark_prompt_cache_request_aborted,
    observe_prompt_cache_final_send,
    record_prompt_cache_transport_outcome,
    record_prompt_cache_turn_state,
)
from .aawm_adapter_runtime.codex_prompt_cache_runtime import (
    prepare_prompt_cache_attempt,
    prompt_cache_producer_enabled,
)
from .aawm_alias_routing.durable import get_aawm_alias_routing_state_namespace
from .aawm_alias_routing.codex_turn_state import (
    CODEX_TURN_STATE_HEADER,
    CodexTurnScope,
    resolve_codex_turn_scope,
)
from .success_handler import PassThroughEndpointLogging

from .provider_failure_classifiers import (  # noqa: F401
    PassthroughProviderFailureClassification,
    _coerce_upstream_error_payload,
    _extract_passthrough_exception_detail,
    _get_known_anthropic_passthrough_failure_kind,
    _get_passthrough_chatgpt_codex_model_not_supported_failure_kind,
    _get_passthrough_grok_billing_timeout_failure_kind,
    _get_passthrough_grok_build_usage_balance_exhausted_failure_kind,
    _get_passthrough_grok_personal_team_spending_limit_failure_kind,
    _get_passthrough_grok_replicas_update_not_owned_failure_kind,
    _get_passthrough_grok_signals_auth_context_failure_kind,
    _is_known_chatgpt_codex_block_page_response,
    _is_known_chatgpt_codex_invalid_encrypted_content_response,
    _is_known_chatgpt_codex_model_not_supported_for_account_response,
    _is_known_openai_invalid_encrypted_content_response,
    _is_known_grok_billing_passthrough_timeout_cancel_response,
    _is_known_grok_build_usage_balance_exhausted_response,
    _is_known_grok_personal_team_spending_limit_response,
    _is_known_grok_replicas_update_not_owned_response,
    _is_known_grok_signals_auth_context_response,
    _is_xai_passthrough_target,
    _run_passthrough_provider_failure_classifiers,
)
from litellm.integrations.aawm_agent_identity import (
    aawm_agent_identity_instance as _CANONICAL_AAWM_AGENT_IDENTITY_INSTANCE,
)


router = APIRouter()

pass_through_endpoint_logging = PassThroughEndpointLogging()

_AAWM_AGENT_IDENTITY_CALLBACK_MARKERS = (
    "aawm_agent_identity",
    "aawm_litellm_callbacks.agent_identity",
)
_AAWM_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS = (
    "AAWM_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS"
)
_DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS = 600.0
_AAWM_PASSTHROUGH_STREAM_TIMEOUT_DEFAULT_SOURCE = "compatibility_default"
_MANAGED_XAI_OAUTH_BLOCKED_PASSTHROUGH_HEADERS = (
    "authorization",
    "api-key",
    "x-api-key",
)
_OPENAI_PROTECTED_PASSTHROUGH_HEADERS = (
    "authorization",
    "api-key",
    "openai-api-key",
    "x-api-key",
    "proxy-authorization",
    "chatgpt-account-id",
    "openai-organization",
    "openai-project",
    "session_id",
    "session-id",
)
_OPENAI_NATIVE_FORBIDDEN_HEADERS = frozenset(
    {
        "api-key",
        "openai-api-key",
        "x-api-key",
        "proxy-authorization",
        "chatgpt-account-id",
    }
)
_OPENAI_MANAGED_FORBIDDEN_HEADERS = frozenset(
    {
        "api-key",
        "openai-api-key",
        "x-api-key",
        "proxy-authorization",
    }
)
_OPENAI_ALLOWED_REDIRECT_STATUS_CODES = frozenset()


@dataclass(frozen=True)
class _OpenAIEgressBinding:
    """Immutable server-owned contract for one OpenAI egress attempt."""

    custom_llm_provider: Optional[str]
    egress_credential_family: Optional[str]
    route_family: str
    expected_target_family: str
    target_url: str
    selected_openai_headers: tuple[tuple[str, str], ...]
    expected_account_hash: Optional[str]
    expected_lane_key: Optional[str]
    expected_model: Optional[str]
    account_label: Optional[str]
    credential_affinity: Optional[str]
    endpoint_contract: str
    state_format: str
    follow_redirects: bool = False

    @property
    def protected_openai_headers(self) -> dict[str, str]:
        return dict(self.selected_openai_headers)

    @property
    def account_context(self) -> dict[str, Any]:
        return {
            "account_hash": self.expected_account_hash,
            "lane_key": self.expected_lane_key,
            "account_label": self.account_label,
            "credential_affinity": self.credential_affinity,
        }

    @property
    def candidate_context(self) -> dict[str, Any]:
        return {
            "provider": "openai",
            "model": self.expected_model,
            "route_family": self.route_family,
            "account_hash": self.expected_account_hash,
            "lane_key": self.expected_lane_key,
        }


def _is_xai_egress_credential_family(value: Optional[str]) -> bool:
    return str(value or "").strip().casefold() in {
        "xai",
        XAI_OAUTH_CREDENTIAL_FAMILY,
        GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
    }


@dataclass(frozen=True)
class _PassThroughStreamReadTimeoutPolicy:
    timeout: httpx.Timeout
    source: str
    stream_read_timeout_seconds: float
    connect_timeout_seconds: float
    write_timeout_seconds: float
    pool_timeout_seconds: float


def _resolve_aawm_passthrough_stream_read_timeout_policy() -> (
    _PassThroughStreamReadTimeoutPolicy
):
    """Resolve passthrough stream timeout policy.

    Do not read from generic `REQUEST_TIMEOUT` / `litellm.request_timeout`. This
    resolver is intentionally local and checks only
    `AAWM_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS` via `get_secret_str`.
    """
    configured_read_timeout_seconds = _DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS
    source = _AAWM_PASSTHROUGH_STREAM_TIMEOUT_DEFAULT_SOURCE

    raw_timeout = get_secret_str(
        _AAWM_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS
    )
    if raw_timeout is not None:
        try:
            parsed_timeout = float(str(raw_timeout).strip())
        except Exception:
            parsed_timeout = None

        if (
            parsed_timeout is not None
            and parsed_timeout > 0
            and isfinite(parsed_timeout)
        ):
            configured_read_timeout_seconds = parsed_timeout
            source = _AAWM_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS

    return _PassThroughStreamReadTimeoutPolicy(
        timeout=httpx.Timeout(
            read=configured_read_timeout_seconds,
            connect=_DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS,
            write=_DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS,
            pool=_DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS,
        ),
        source=source,
        stream_read_timeout_seconds=configured_read_timeout_seconds,
        connect_timeout_seconds=_DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS,
        write_timeout_seconds=_DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS,
        pool_timeout_seconds=_DEFAULT_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS,
    )


def _is_openai_responses_function_name_target(
    *,
    url: httpx.URL,
    custom_llm_provider: Optional[str],
) -> bool:
    path = str(url.path or "").lower().rstrip("/")
    if not (
        path == "responses"
        or path.endswith("/responses")
        or "/responses/" in path
    ):
        return False
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
        is_openai_responses_egress,
    )

    provider = (
        custom_llm_provider.value
        if isinstance(custom_llm_provider, litellm.LlmProviders)
        else custom_llm_provider
    )
    return is_openai_responses_egress(
        custom_llm_provider=provider,
        url_path=path,
        url=url,
    )


def _record_responses_function_name_diagnostics(
    metadata: dict[str, Any],
    rewrite: ResponsesFunctionNameRewrite,
) -> None:
    diagnostics = rewrite.diagnostics
    metadata.update(
        {
            "responses_function_name_sanitization_algorithm": (
                diagnostics.algorithm_version
            ),
            "responses_function_name_sanitization_max_length": (diagnostics.max_length),
            "responses_function_name_sanitized_distinct_count": (
                diagnostics.distinct_rewritten_count
            ),
            "responses_function_name_sanitized_occurrence_count": (
                diagnostics.rewritten_occurrence_count
            ),
            "responses_function_name_sanitized_surfaces": list(
                diagnostics.affected_surfaces
            ),
            "responses_function_name_sanitization_collision_fallback": (
                diagnostics.collision_fallback_used
            ),
        }
    )


def _restore_responses_sse_payload(
    payload: Any,
    rewrite: ResponsesFunctionNameRewrite,
) -> Any:
    restored = restore_function_names_in_responses_body(
        payload,
        rewrite.upstream_to_original,
        rewrite.upstream_to_original_identities,
    )
    if not isinstance(restored, dict):
        return restored
    if restored.get("type") != "response.function_call_arguments.done":
        return restored
    name = restored.get("name")
    original_name, original_namespace = rewrite.restore_identity(
        name,
        restored.get("namespace"),
    )
    if (
        original_name == name
        and original_namespace == restored.get("namespace")
    ):
        return restored
    updated = dict(restored)
    updated["name"] = original_name
    if original_namespace is None:
        updated.pop("namespace", None)
    else:
        updated["namespace"] = original_namespace
    return updated


def _build_cfg072_send_message_output_gate(
    request: Any,
    request_body: Any,
    rewrite: ResponsesFunctionNameRewrite,
) -> Any:
    """Build the output gate from identities bound to this request."""
    return build_codex_send_message_output_gate(
        request,
        request_body,
        upstream_to_original_identities=rewrite.upstream_to_original_identities,
    )


def _gate_responses_send_message_calls_in_body(
    response_body: Any,
    *,
    request: Any,
    request_body: Any,
    rewrite: ResponsesFunctionNameRewrite,
    output_gate: Any = None,
) -> Any:
    """Gate generated send-message calls in a fully restored response body."""
    if not isinstance(response_body, dict):
        return response_body
    gate = output_gate or _build_cfg072_send_message_output_gate(
        request,
        request_body,
        rewrite,
    )
    if gate is None:
        return response_body
    original_output = response_body.get("output")
    gated_output = gate.gate_output(
        original_output,
        allow_selected_copies=True,
    )
    if gated_output is original_output:
        return response_body
    return {**response_body, "output": gated_output}


def _replace_responses_sse_frame_payload(
    frame: bytes,
    payload: Any,
    original_payload: Any,
) -> bytes:
    if payload is None or payload is original_payload:
        return frame
    data_lines: list[tuple[int, bytes, bytes, bytes]] = []
    for index, line in enumerate(frame.splitlines(keepends=True)):
        line_ending = b""
        content = line
        if line.endswith(b"\r\n"):
            content = line[:-2]
            line_ending = b"\r\n"
        elif line.endswith(b"\n"):
            content = line[:-1]
            line_ending = b"\n"
        elif line.endswith(b"\r"):
            content = line[:-1]
            line_ending = b"\r"
        if not content.startswith(b"data:"):
            continue

        prefix = b"data: " if content.startswith(b"data: ") else b"data:"
        payload_bytes = content[len(prefix) :]
        if payload_bytes.strip() == b"[DONE]":
            return frame
        data_lines.append((index, prefix, payload_bytes, line_ending))

    if not data_lines:
        return frame

    first_data_index = data_lines[0][0]
    data_line_indexes = {index for index, _, _, _ in data_lines}
    first_prefix = data_lines[0][1]
    first_line_ending = data_lines[0][3]
    rendered_payload = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    updated_lines: list[bytes] = []
    for index, line in enumerate(frame.splitlines(keepends=True)):
        if index not in data_line_indexes:
            updated_lines.append(line)
        elif index == first_data_index:
            updated_lines.append(
                first_prefix + rendered_payload + first_line_ending
            )
    return b"".join(updated_lines)


def _restore_responses_sse_frame(
    frame: bytes,
    rewrite: ResponsesFunctionNameRewrite,
    *,
    output_gate: Any = None,
) -> list[bytes]:
    data_lines: list[bytes] = []
    saw_done = False
    for line in frame.splitlines(keepends=True):
        content = line
        if content.endswith(b"\r\n"):
            content = content[:-2]
        elif content.endswith(b"\n"):
            content = content[:-1]
        if not content.startswith(b"data:"):
            continue
        prefix = b"data: " if content.startswith(b"data: ") else b"data:"
        payload_bytes = content[len(prefix) :]
        if payload_bytes.strip() == b"[DONE]":
            saw_done = True
        data_lines.append(payload_bytes)

    original_payload: Any = None
    restored_payload: Any = None
    if data_lines and not saw_done:
        try:
            original_payload = json.loads(
                b"\n".join(data_lines).decode("utf-8")
            )
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        else:
            restored_payload = _restore_responses_sse_payload(
                original_payload,
                rewrite,
            )

    if output_gate is None:
        return [
            _replace_responses_sse_frame_payload(
                frame,
                restored_payload,
                original_payload,
            )
        ]

    context = (frame, original_payload, restored_payload)
    emitted = output_gate.process_event(restored_payload, context)
    rendered: list[bytes] = []
    for (
        original_frame,
        original_frame_payload,
        _restored_frame_payload,
    ), payload in emitted:
        rendered.append(
            _replace_responses_sse_frame_payload(
                original_frame,
                payload,
                original_frame_payload,
            )
        )
    return rendered


def _next_sse_frame_boundary(buffer: bytes) -> Optional[tuple[int, int]]:
    from .aawm_adapter_runtime.openai_responses_events import _find_event_boundary

    return _find_event_boundary(buffer)


async def _restore_responses_function_names_in_sse_chunks(
    chunks: Any,
    rewrite: ResponsesFunctionNameRewrite,
    *,
    output_gate: Any = None,
) -> AsyncIterator[bytes]:
    from .aawm_adapter_runtime.sse import (
        _iter_sse_event_blocks_with_separator,
        _sse_block_wire_bytes,
    )

    async for event_block, had_separator in _iter_sse_event_blocks_with_separator(
        chunks
    ):
        associated_emissions = responses_emissions_from_chunk(event_block)
        wire = _sse_block_wire_bytes(event_block, had_separator)
        if associated_emissions is None:
            for rendered_frame in _restore_responses_sse_frame(
                wire,
                rewrite,
                output_gate=output_gate,
            ):
                yield rendered_frame
            continue
        restored_emissions = []
        for emission in associated_emissions:
            restored_payload = _restore_responses_sse_payload(
                copy.deepcopy(emission.effective_payload)
                if isinstance(emission.effective_payload, dict)
                else emission.effective_payload,
                rewrite,
            )
            if restored_payload == emission.effective_payload:
                restored_emissions.append(emission)
                continue
            restored_emissions.append(emission.transformed(restored_payload))
        if output_gate is None:
            yield attach_responses_emissions(b"", restored_emissions)
            continue

        gated_emissions: list[ResponsesWireEmission] = []
        for emission in restored_emissions:
            context = (
                emission,
                emission.effective_payload,
                emission.effective_payload,
            )
            emitted = output_gate.process_event(
                emission.effective_payload,
                context,
            )
            for (
                _original_emission,
                _original_payload,
                _restored_payload,
            ), final_payload in emitted:
                if final_payload is None:
                    source_event = _original_emission.source_event
                    substantive_gated_payload = (
                        source_event is not None
                        and not source_event.is_done_marker
                        and not source_event.is_malformed
                        and source_event.event_type is not None
                    )
                    if substantive_gated_payload:
                        continue
                    gated_emissions.append(_original_emission)
                    continue
                gated_emissions.append(_original_emission.transformed(final_payload))
        yield attach_responses_emissions(b"", gated_emissions)
    if output_gate is not None:
        output_gate.finish()


# Global registry to track registered pass-through routes and prevent memory leaks
_registered_pass_through_routes: Dict[
    str, Dict[str, Union[str, List[str], Dict[str, Any]]]
] = {}
# RR-056 #10 indexes:
# - exact: normalized route path -> [route_key, ...] (O(1) lookup)
# - subpath: trie of path segments -> {"__keys__": [...], children...}
#   so longest-prefix match walks segments without scanning all prefixes.
_registered_pass_through_exact_index: Dict[str, List[str]] = {}
_registered_pass_through_subpath_trie: Dict[str, Any] = {}
# Compatibility alias used by older tests/helpers that still clear/read the
# pre-trie dict name. Kept empty; rebuild populates exact + trie only.
_registered_pass_through_subpath_index: Dict[str, List[str]] = {}
# Max parsed upstream WS messages retained for cost/logging (RR-056 #4).
_WEBSOCKET_PASSTHROUGH_MESSAGE_BUFFER_MAX = 256

_AAWM_PASSTHROUGH_ERROR_LOG_MAX_FIELD_CHARS = 240
_AAWM_OPENAI_RAW_RETRY_EVENT_STATE_KEY = "aawm_openai_raw_retry_events"
_AAWM_OPENAI_RAW_RETRY_EVENT_METADATA_KEY = "aawm_openai_raw_retry_events"
_AAWM_VALIDATED_XAI_OAUTH_SERVER_ACCOUNT_METADATA_KEY = (
    "aawm_validated_xai_oauth_server_account"
)
_AAWM_OPENAI_RAW_RETRY_EVENT_SEQUENCE_STATE_KEY = (
    "aawm_openai_raw_retry_event_sequence"
)
_AAWM_OPENAI_RAW_RETRY_EVENT_DROPPED_STATE_KEY = (
    "aawm_openai_raw_retry_event_dropped"
)
_AAWM_OPENAI_RAW_RETRY_FAILURE_ORIGIN_ATTR = (
    "_aawm_openai_raw_retry_failure_origin"
)
_AAWM_OPENAI_RAW_RETRY_EVENT_SOURCE = "server"
_AAWM_OPENAI_RAW_RETRY_ROUTE = "openai_responses"
_AAWM_OPENAI_RAW_RETRY_EVENT_MAX = 32
_AAWM_PASSTHROUGH_ERROR_LOG_SAFE_QUERY_KEYS = frozenset(
    {
        "alt",
        "api-version",
        "beta",
        "stream",
    }
)
_AAWM_PASSTHROUGH_ERROR_LOG_AUTH_HEADER_NAMES = (
    "authorization",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
)
_AAWM_PASSTHROUGH_ERROR_LOG_MODEL_METADATA_KEYS = (
    "codex_auto_agent_selected_model",
    "anthropic_auto_agent_selected_model",
    "anthropic_adapter_model",
    "xai_oauth_upstream_model",
    "xai_oauth_public_model",
    "grok_model_override",
    "model_group",
)
_AAWM_PASSTHROUGH_ERROR_LOG_MODEL_ALIAS_METADATA_KEYS = (
    "inbound_model_alias",
    "requested_model_alias",
    "model_alias_label",
    "anthropic_auto_agent_alias",
    "codex_auto_agent_alias",
)
_AAWM_PASSTHROUGH_ERROR_LOG_PROVIDER_METADATA_KEYS = (
    "provider",
    "custom_llm_provider",
    "litellm_provider",
)
_AAWM_PASSTHROUGH_ERROR_LOG_ROUTE_FAMILY_METADATA_KEYS = (
    "route_family",
    "passthrough_route_family",
    "openai_passthrough_route_family",
)
_AAWM_PASSTHROUGH_ERROR_LOG_TRACE_METADATA_KEYS = (
    "trace_id",
    "langfuse_trace_id",
    "existing_trace_id",
    "langfuse_existing_trace_id",
)
_AAWM_PASSTHROUGH_ERROR_LOG_REQUEST_SHAPE_KEYS = (
    "aawm_passthrough_inbound_content_type",
    "aawm_passthrough_json_egress_content_type_removed",
    "aawm_passthrough_json_egress_content_type_removed_value",
    "aawm_passthrough_body_container_type",
    "aawm_passthrough_body_top_level_keys",
    "aawm_passthrough_previous_response_id_state",
    "aawm_passthrough_input_container_type",
    "aawm_passthrough_input_item_count",
    "aawm_passthrough_input_item_type_counts",
    "aawm_passthrough_input_item_shape_samples",
    "aawm_passthrough_tool_count",
    "aawm_passthrough_tool_type_counts",
    "aawm_passthrough_request_shape_error_class",
    "aawm_passthrough_request_shape_error_message_class",
    "aawm_passthrough_request_shape_error_body_preview",
    "aawm_passthrough_request_shape_summary",
    "aawm_passthrough_request_shape_fingerprint",
    "aawm_passthrough_request_shape_error_fingerprint",
)
_AAWM_PASSTHROUGH_REQUEST_SHAPE_DESERIALIZATION_MARKERS = (
    "failed to deserialize the json body",
    "failed to deserialize json body",
)
_AAWM_PASSTHROUGH_REQUEST_SHAPE_DESERIALIZATION_VARIANT_MARKERS = (
    "untagged enum modelinput",
    "unknown variant",
    "did not match any variant",
    "expected one of",
)
_AAWM_PASSTHROUGH_REQUEST_SHAPE_FAILURE_LOGGING_PAYLOAD_ALLOWLIST = (
    "url",
    "request_method",
    "cost_per_request",
    "start_time",
    "end_time",
)
_AAWM_PASSTHROUGH_REQUEST_SHAPE_ERROR_PREVIEW_TRUNCATE_PATTERNS = (
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?prompt"?\s*[:=]'),
    re.compile(r"(?i)(?:[;]|^)\s*input\s*="),
    re.compile(r'(?i)"input"\s*:'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?messages"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?content"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?tools?"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?arguments"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?output"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?authorization"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?api[_-]?key"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?token"?\s*[:=]'),
    re.compile(r'(?i)(?:[;,\s{]|^)\s*"?bearer"?\s*[:=]'),
    re.compile(r"(?i)\bsk-[a-z0-9_-]+\b"),
)
_AAWM_PASSTHROUGH_ERROR_LOG_GROK_SIDE_CHANNEL_FIELDS = (
    "grok_side_channel",
    "grok_side_channel_endpoint_type",
    "grok_side_channel_endpoint_path_template",
    "grok_side_channel_request_content_type",
    "grok_side_channel_request_body_byte_length",
    "grok_side_channel_request_body_digest_source",
    "grok_side_channel_request_json_container_type",
    "grok_side_channel_request_array_length",
)


def get_response_body(response: httpx.Response) -> Optional[dict]:
    try:
        return response.json()
    except Exception:
        return None


def _normalize_openai_function_tool_parameters(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}}

    normalized_parameters = dict(parameters)
    if normalized_parameters.get("type") is None:
        normalized_parameters["type"] = "object"
    _sanitize_openai_object_schema_properties(normalized_parameters)

    return normalized_parameters


def _sanitize_openai_object_schema_properties(schema_node: Any) -> int:
    fix_count = 0
    if isinstance(schema_node, dict):
        if schema_node.get("type") == "object" and not isinstance(
            schema_node.get("properties"), dict
        ):
            schema_node["properties"] = {}
            fix_count += 1
        for value in schema_node.values():
            fix_count += _sanitize_openai_object_schema_properties(value)
    elif isinstance(schema_node, list):
        for item in schema_node:
            fix_count += _sanitize_openai_object_schema_properties(item)
    return fix_count


def _should_normalize_openai_function_tool_schemas(
    *,
    url: Optional[httpx.URL],
    custom_llm_provider: Optional[str],
    endpoint_type: Optional[EndpointType] = None,
) -> bool:
    """Gate OpenAI tool-schema normalization to OpenAI-like targets (RR-056 #9)."""
    provider = (custom_llm_provider or "").strip().lower()
    if (
        provider
        in {
            "openai",
            "azure",
            "azure_ai",
            "text-completion-openai",
            "openai_like",
            "hostedaio",
        }
        or provider.startswith("openai")
        or provider.startswith("azure")
    ):
        return True
    if endpoint_type is not None and str(
        getattr(endpoint_type, "value", endpoint_type)
    ).lower() in {
        "openai",
        "azure",
    }:
        return True
    if url is not None:
        host = (url.host or "").lower()
        if any(
            marker in host
            for marker in (
                "openai.com",
                "api.openai",
                "azure.com",
                "openai.azure",
                "chatgpt.com",
                "api.grok.com",  # OpenAI-compatible Grok Responses/Chat shapes
            )
        ):
            return True
        # Also when host/path looks like OpenAI Responses function tools
        if _is_openai_responses_function_name_target(
            url=url, custom_llm_provider=custom_llm_provider
        ):
            return True
    return False


def _normalize_openai_function_tool_schemas_in_body(body: Optional[dict]) -> int:
    if not isinstance(body, dict):
        return 0

    tools = body.get("tools")
    if not isinstance(tools, list):
        return 0

    normalized_count = 0
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue

        if "parameters" in tool:
            normalized_parameters = _normalize_openai_function_tool_parameters(
                tool.get("parameters")
            )
            if normalized_parameters != tool.get("parameters"):
                normalized_count += 1
            tool["parameters"] = normalized_parameters

        function_block = tool.get("function")
        if isinstance(function_block, dict):
            normalized_parameters = _normalize_openai_function_tool_parameters(
                function_block.get("parameters")
            )
            if normalized_parameters != function_block.get("parameters"):
                normalized_count += 1
            function_block["parameters"] = normalized_parameters

    return normalized_count


def _collect_invalid_openai_function_tool_schemas(
    body: Optional[dict],
) -> list[dict[str, Any]]:
    if not isinstance(body, dict):
        return []

    tools = body.get("tools")
    if not isinstance(tools, list):
        return []

    invalid_tools: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue

        parameters = tool.get("parameters")
        if isinstance(parameters, dict):
            invalid_nodes = _collect_invalid_openai_object_schema_nodes(
                parameters,
                path=f"tools[{index}].parameters",
            )
            if invalid_nodes:
                invalid_tools.append(
                    {
                        "index": index,
                        "name": tool.get("name"),
                        "shape": "flat",
                        "invalid_nodes": invalid_nodes[:10],
                    }
                )

        function_block = tool.get("function")
        if isinstance(function_block, dict):
            parameters = function_block.get("parameters")
            if isinstance(parameters, dict):
                invalid_nodes = _collect_invalid_openai_object_schema_nodes(
                    parameters,
                    path=f"tools[{index}].function.parameters",
                )
                if invalid_nodes:
                    invalid_tools.append(
                        {
                            "index": index,
                            "name": function_block.get("name"),
                            "shape": "nested",
                            "invalid_nodes": invalid_nodes[:10],
                        }
                    )

    return invalid_tools


def _collect_invalid_openai_object_schema_nodes(
    schema_node: Any,
    *,
    path: str,
) -> list[dict[str, Any]]:
    invalid_nodes: list[dict[str, Any]] = []
    if isinstance(schema_node, dict):
        if schema_node.get("type") == "object" and not isinstance(
            schema_node.get("properties"), dict
        ):
            invalid_nodes.append({"path": path, "schema": schema_node})
        for key, value in schema_node.items():
            invalid_nodes.extend(
                _collect_invalid_openai_object_schema_nodes(
                    value,
                    path=f"{path}.{key}",
                )
            )
    elif isinstance(schema_node, list):
        for index, item in enumerate(schema_node):
            invalid_nodes.extend(
                _collect_invalid_openai_object_schema_nodes(
                    item,
                    path=f"{path}[{index}]",
                )
            )
    return invalid_nodes


def _coerce_positive_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        parsed = int(float(value))
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _chatgpt_codex_usage_limit_retry_after_seconds(
    error_block: dict[str, Any],
) -> Optional[int]:
    now_epoch = time.time()
    reset_at = codex_verified_reset_at(error_block, now_epoch=now_epoch)
    if reset_at is None:
        return None
    return max(1, reset_at - int(now_epoch))


def _build_chatgpt_codex_usage_limit_detail(
    *,
    error: httpx.HTTPStatusError,
    upstream_payload: dict[str, Any],
) -> Optional[tuple[dict[str, Any], Optional[int]]]:
    if error.response.status_code != 429:
        return None
    request_url = error.request.url
    if (
        str(request_url.host or "").lower() != "chatgpt.com"
        or "/backend-api/codex/" not in str(request_url.path or "").lower()
    ):
        return None
    upstream_error = upstream_payload.get("error")
    if not isinstance(upstream_error, dict):
        return None
    if upstream_error.get("type") != "usage_limit_reached":
        return None

    now_epoch = time.time()
    reset_at = codex_verified_reset_at(upstream_payload, now_epoch=now_epoch)
    retry_after_seconds = (
        max(1, reset_at - int(now_epoch)) if reset_at is not None else None
    )
    structured_detail = {
        "error": {
            "message": "The managed Codex account usage limit has been reached.",
            "type": "usage_limit_reached",
            "code": "usage_limit_reached",
        },
        "retry_after_seconds": retry_after_seconds,
        "failover_disposition": "usage_limit_reached",
    }
    if reset_at is not None:
        structured_detail["quota"] = {
            "resets_at": reset_at,
            "resets_in_seconds": max(1, reset_at - int(now_epoch)),
        }
        structured_detail["terminal_reset"] = {"resets_at": reset_at}
    return structured_detail, retry_after_seconds


def _build_http_exception_from_upstream_status_error(
    error: httpx.HTTPStatusError, detail: Any
) -> HTTPException:
    upstream_headers = {
        str(header_name): str(header_value)
        for header_name, header_value in error.response.headers.items()
    }
    upstream_payload = _coerce_upstream_error_payload(detail)
    if upstream_payload is not None:
        usage_limit_detail = _build_chatgpt_codex_usage_limit_detail(
            error=error,
            upstream_payload=upstream_payload,
        )
        if usage_limit_detail is not None:
            structured_detail, retry_after_seconds = usage_limit_detail
            if retry_after_seconds is not None:
                upstream_headers["Retry-After"] = str(retry_after_seconds)
            http_exception = HTTPException(
                status_code=error.response.status_code,
                detail=structured_detail,
                headers=upstream_headers or None,
            )
            setattr(http_exception, "_aawm_provider_returned", True)
            return http_exception

    http_exception = HTTPException(
        status_code=error.response.status_code,
        detail=detail,
        headers=upstream_headers or None,
    )
    setattr(http_exception, "_aawm_provider_returned", True)
    return http_exception


def _get_passthrough_terminal_wire_headers(exc: Exception) -> Dict[str, str]:
    """Expose retry metadata only for coordinator-owned capacity expiry."""
    if not getattr(exc, "_aawm_openai_capacity_expired", False):
        return {}
    fallback = {"Retry-After": "10"}
    for headers in (
        getattr(exc, "headers", None),
        getattr(exc, "upstream_headers", None),
        getattr(getattr(exc, "response", None), "headers", None),
    ):
        header_items = getattr(headers, "items", None)
        if not callable(header_items):
            continue
        for header_name, header_value in header_items():
            if str(header_name).lower() != "retry-after":
                continue
            retry_after_header = _sanitize_passthrough_terminal_retry_after(
                header_value
            )
            if retry_after_header is not None:
                return {"Retry-After": retry_after_header}
    return fallback


def _sanitize_passthrough_terminal_retry_after(value: Any) -> Optional[str]:
    """Return one bounded Retry-After delta, including valid HTTP-dates."""
    try:
        retry_after_seconds = float(str(value).strip())
    except (TypeError, ValueError):
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            error_signals,
        )

        retry_after_seconds = (
            error_signals._parse_alibaba_token_plan_retry_after_wait_seconds(
                {"Retry-After": value},
                now_epoch=time.time(),
                max_cooldown_seconds=(
                    _PASSTHROUGH_TERMINAL_RETRY_AFTER_MAX_SECONDS
                ),
            )
        )
        if retry_after_seconds is None:
            return None
    if not isfinite(retry_after_seconds) or retry_after_seconds < 0:
        return None
    bounded_retry_after = min(
        retry_after_seconds,
        _PASSTHROUGH_TERMINAL_RETRY_AFTER_MAX_SECONDS,
    )
    if bounded_retry_after == int(bounded_retry_after):
        return str(int(bounded_retry_after))
    return str(bounded_retry_after)


def _mark_passthrough_capacity_exception_terminal(
    exc: Exception,
) -> Exception:
    if isinstance(exc, ResponsesStreamPreCommitFailure):
        exc.pre_commit_retry_exhausted = True
        try:
            retry_after_seconds = float(exc.retry_after_seconds)
        except (TypeError, ValueError):
            retry_after_seconds = 10.0
        if not isfinite(retry_after_seconds) or retry_after_seconds <= 0:
            retry_after_seconds = 10.0
        exc.retry_after_seconds = min(
            retry_after_seconds,
            _PASSTHROUGH_TERMINAL_RETRY_AFTER_MAX_SECONDS,
        )
        exc = exc.as_http_exception()
    elif isinstance(exc, httpx.HTTPStatusError):
        exc = _build_http_exception_from_upstream_status_error(
            exc, exc.response.text
        )
    elif isinstance(exc, HTTPException) and getattr(exc, "status_code", None) in (
        PASSTHROUGH_PRE_FIRST_BYTE_RETRYABLE_STATUS_CODES
    ):
        # Preserve provider detail while exposing the standard retryable 503
        # contract after the coordinator's capacity budget is exhausted.
        headers = dict(getattr(exc, "headers", None) or {})
        headers.setdefault("Retry-After", "10")
        exc = HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=getattr(exc, "detail", None),
            headers=headers,
        )
    setattr(exc, "_aawm_openai_capacity_expired", True)
    return exc


def _extract_exception_status_code(exc: Exception) -> Optional[int]:
    if isinstance(exc, (httpx.TimeoutException, httpx.ReadTimeout)):
        return status.HTTP_504_GATEWAY_TIMEOUT
    if isinstance(exc, httpx.ConnectError):
        return status.HTTP_503_SERVICE_UNAVAILABLE
    for attr_name in ("status_code", "code"):
        value = getattr(exc, attr_name, None)
        if isinstance(value, int):
            return value
        try:
            if value is not None:
                return int(value)
        except Exception:
            continue
    return None


def _is_handled_session_owner_redispatch_required(
    exc: Exception,
    *,
    status_code: Optional[int],
) -> bool:
    """Match only the central session-owner 409 already recorded by D1-614."""
    if not isinstance(exc, HTTPException) or status_code != status.HTTP_409_CONFLICT:
        return False
    detail = getattr(exc, "detail", None)
    if not isinstance(detail, dict):
        return False
    error = detail.get("error")
    return bool(
        detail.get("redispatch_required") is True
        and detail.get("attempted_provider_call") is False
        and isinstance(error, dict)
        and error.get("code") == "aawm_session_owner_redispatch_required"
    )


def _emit_openai_encrypted_reasoning_redispatch_terminal_error(
    exc: Exception,
    *,
    marker: Any = None,
    correlation_id: Any = None,
) -> bool:
    """Emit the bounded encrypted-reasoning 409 once per request marker."""
    status_code = _extract_exception_status_code(exc)
    if not isinstance(exc, HTTPException) or status_code != status.HTTP_409_CONFLICT:
        return False
    detail = getattr(exc, "detail", None)
    if not isinstance(detail, dict):
        return False
    error = detail.get("error")
    if (
        not isinstance(error, dict)
        or error.get("code") != "aawm_encrypted_reasoning_redispatch_required"
    ):
        return False
    return _emit_aawm_terminal_error(
        {
            "event_type": "redispatch_required",
            "status_code": status_code,
            "error_code": error.get("code"),
            "failure_class": "encrypted_reasoning_incompatible",
            "failure_phase": detail.get("failure_phase"),
            "attempted_provider_call": detail.get("attempted_provider_call"),
            "redispatch_required": detail.get("redispatch_required"),
            "terminal_outcome": "redispatch_required",
            "fallback_result": "none",
            "correlation_id": correlation_id,
        },
        marker=marker,
    )


@dataclass(frozen=True)
class PassthroughRequestObservabilityEnvelope:
    """Reusable passthrough request-body observability envelope."""

    parsed_body: Optional[dict]
    serialized_body: str
    logging_input: List[AllMessageValues]

    @property
    def complete_input_dict(self) -> Optional[dict]:
        return self.parsed_body


def _build_passthrough_request_observability_envelope(
    parsed_body: Optional[dict],
) -> PassthroughRequestObservabilityEnvelope:
    serialized_body = safe_dumps(parsed_body)
    return PassthroughRequestObservabilityEnvelope(
        parsed_body=parsed_body,
        serialized_body=serialized_body,
        logging_input=cast(
            List[AllMessageValues],
            [{"role": "user", "content": serialized_body}],
        ),
    )


def _build_passthrough_logging_input(
    parsed_body: Optional[dict],
) -> List[AllMessageValues]:
    """Build the serialized passthrough logging envelope once for reuse."""
    return _build_passthrough_request_observability_envelope(parsed_body).logging_input


def _shallow_copy_request_dict(body: dict) -> dict:
    return dict(body)


def _copy_custom_body_for_passthrough(custom_body: dict) -> dict:
    """Shallow-copy route-owned custom bodies instead of deep-copying large payloads."""
    return _shallow_copy_request_dict(custom_body)


def _detach_passthrough_body_for_kwargs(
    parsed_body: Optional[dict],
) -> tuple[dict, Optional[dict]]:
    """
    Copy-on-write detach for litellm param stripping.

    When litellm-owned keys are present, return a shallow mutable copy for kwargs
    construction while preserving the original body reference for observability
    envelopes and logging.
    """
    if not isinstance(parsed_body, dict):
        return {}, None

    # all_litellm_params is imported at module scope (RR-056 #8).
    litellm_param_keys = [key for key in all_litellm_params if key in parsed_body]
    if not litellm_param_keys:
        return parsed_body, parsed_body

    working_body = _shallow_copy_request_dict(parsed_body)
    return working_body, parsed_body


def _provider_bound_body_from_kwargs(kwargs: Optional[dict]) -> Optional[dict]:
    if not isinstance(kwargs, dict):
        return None

    litellm_params = kwargs.get("litellm_params")
    if not isinstance(litellm_params, dict):
        return None

    proxy_server_request = litellm_params.get("proxy_server_request")
    if not isinstance(proxy_server_request, dict):
        return None

    provider_bound_body = proxy_server_request.get("body")
    if isinstance(provider_bound_body, dict):
        return provider_bound_body

    return None


def _bind_final_transport_query(
    *,
    url: httpx.URL,
    requested_query_params: Optional[dict],
) -> httpx.URL:
    """Bind the selected query parameters to the exact transport URL."""
    if requested_query_params is None:
        return url
    query_params = httpx.QueryParams(requested_query_params)
    return url.copy_with(query=str(query_params).encode("ascii"))


def _headers_for_multipart_passthrough_egress(headers: dict) -> dict:
    # HTTPX must generate a boundary matching the reconstructed form.
    return {key: value for key, value in headers.items() if key.lower() != "content-type"}


async def _build_passthrough_transport_kwargs(
    *,
    request: Request,
    headers: dict,
    raw_body: Optional[bytes],
    json_egress_body: Optional[dict],
) -> Dict[str, Any]:
    """Select method, headers, and body representation for both send paths."""
    transport_kwargs: Dict[str, Any] = {
        "method": request.method,
        "headers": headers,
    }
    if request.method == "GET":
        return transport_kwargs
    if raw_body is not None:
        transport_kwargs["content"] = raw_body
    elif (
        json_egress_body is None
        and HttpPassThroughEndpointHelpers.is_multipart(request)
    ):
        transport_kwargs["headers"] = _headers_for_multipart_passthrough_egress(headers)
        transport_kwargs.update(
            await HttpPassThroughEndpointHelpers._build_multipart_transport_kwargs(
                request
            )
        )
    else:
        transport_kwargs["headers"], _ = _headers_for_json_passthrough_egress(headers)
        transport_kwargs["json"] = json_egress_body
    return transport_kwargs


def _get_case_insensitive_mapping_value(
    values: Optional[dict],
    key_name: str,
) -> Optional[str]:
    if not isinstance(values, dict):
        return None
    wanted = key_name.lower()
    for key, value in values.items():
        if str(key).lower() != wanted or value is None:
            continue
        value_text = str(value).strip()
        if value_text:
            return value_text
    return None


def _enrich_passthrough_failure_request_payload(
    *,
    request_payload: dict,
    request: Request,
    url: Optional[httpx.URL],
    custom_llm_provider: Optional[str],
) -> None:
    if custom_llm_provider:
        request_payload["custom_llm_provider"] = custom_llm_provider
        litellm_params = request_payload.setdefault("litellm_params", {})
        if isinstance(litellm_params, dict):
            metadata = litellm_params.setdefault("metadata", {})
            if isinstance(metadata, dict):
                metadata.setdefault("custom_llm_provider", custom_llm_provider)
                if url is not None:
                    metadata.setdefault("api_base", str(url))

    if not _is_xai_passthrough_target(
        url=url,
        custom_llm_provider=custom_llm_provider,
    ):
        return

    litellm_params = request_payload.setdefault("litellm_params", {})
    if not isinstance(litellm_params, dict):
        return
    metadata = litellm_params.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        return

    metadata.setdefault("custom_llm_provider", "xai")
    metadata.setdefault("passthrough_route_family", "grok_cli_chat_proxy")
    metadata.setdefault("xai_cli_chat_proxy", True)
    if url is not None:
        metadata.setdefault("api_base", str(url))

    headers = _safe_get_request_headers(request)
    model_override = _get_case_insensitive_mapping_value(
        headers,
        "x-grok-model-override",
    )
    if model_override:
        metadata.setdefault("grok_model_override", model_override)
        metadata.setdefault("model_group", model_override)
        if not str(request_payload.get("model") or "").strip():
            request_payload["model"] = model_override


def _iter_litellm_failure_surface_callbacks() -> List[Any]:
    """Return callbacks that receive async_post_call_failure_hook."""
    callbacks: List[Any] = []
    for attr_name in ("callbacks", "failure_callback"):
        value = getattr(litellm, attr_name, None)
        if not value:
            continue
        if isinstance(value, (list, tuple, set)):
            callbacks.extend(value)
        else:
            callbacks.append(value)
    return callbacks


def _is_aawm_agent_identity_callback_entry(callback: Any) -> bool:
    """True when a litellm callback entry is the AAWM agent-identity hook."""
    if callback is None:
        return False

    if isinstance(callback, str):
        normalized = callback.strip().lower()
        return any(
            marker in normalized for marker in _AAWM_AGENT_IDENTITY_CALLBACK_MARKERS
        )

    module_name = str(getattr(type(callback), "__module__", "") or "").lower()
    class_name = str(getattr(type(callback), "__name__", "") or "")
    if any(marker in module_name for marker in _AAWM_AGENT_IDENTITY_CALLBACK_MARKERS):
        return True
    if class_name == "AawmAgentIdentity":
        return True

    # Match the documented module-level singleton even if it was wrapped/proxied.
    instance_module = str(getattr(callback, "__module__", "") or "").lower()
    instance_name = str(getattr(callback, "__name__", "") or "").lower()
    if (
        "aawm_agent_identity" in instance_module
        or instance_name == "aawm_agent_identity_instance"
    ):
        return True
    return False


def _is_aawm_agent_identity_registered_in_litellm_callbacks() -> bool:
    """
    Return True when generic post_call_failure_hook will already invoke
    AawmAgentIdentity.async_post_call_failure_hook via litellm.callbacks /
    litellm.failure_callback (RR-056 / B7).
    """
    return any(
        _is_aawm_agent_identity_callback_entry(callback)
        for callback in _iter_litellm_failure_surface_callbacks()
    )


async def _direct_capture_xai_passthrough_failure(
    *,
    request_payload: dict,
    original_exception: Exception,
    user_api_key_dict: Any,
    traceback_str: Optional[str],
    url: Optional[httpx.URL],
    custom_llm_provider: Optional[str],
) -> None:
    if not _is_xai_passthrough_target(
        url=url,
        custom_llm_provider=custom_llm_provider,
    ):
        return

    # Avoid double session_history / failure bookkeeping when agent identity is
    # already registered on the generic failure-callback surface. Keep the
    # direct path only as a fallback for deployments that forgot to register it.
    if _is_aawm_agent_identity_registered_in_litellm_callbacks():
        return

    try:
        # RR-056 #7 / RR-003: single canonical import. Wheel packaging force-includes
        # litellm.integrations.aawm_agent_identity into aawm_litellm_callbacks.agent_identity
        # at build time; checkout wheel loader re-exports the same module.
        await _CANONICAL_AAWM_AGENT_IDENTITY_INSTANCE.async_post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=original_exception,
            request_data=request_payload,
            traceback_str=traceback_str,
        )
    except Exception as exc:
        verbose_proxy_logger.warning(
            "Failed to directly capture xAI passthrough failure for provider health: %s",
            exc,
        )


def _ensure_passthrough_metadata(kwargs: Optional[dict]) -> Dict[str, Any]:
    if not isinstance(kwargs, dict):
        return {}

    litellm_params = kwargs.get("litellm_params")
    if not isinstance(litellm_params, dict):
        litellm_params = {}
        kwargs["litellm_params"] = litellm_params

    metadata = litellm_params.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        litellm_params["metadata"] = metadata

    return metadata


def _seal_current_prompt_cache_attempt(
    request: Request,
    terminal_outcome: str,
) -> None:
    """Seal the request's current reservation ordinal; never raises.

    Sibling closures cannot rely on the ``reservation`` local bound inside
    ``_send_prepared_openai_request``, so the ordinal published at reservation
    time is the canonical source here.  No-op off the native ledger route.
    """

    try:
        state = getattr(request, "state", None)
        ordinal = getattr(state, "aawm_openai_send_ledger_ordinal", None)
        if not isinstance(ordinal, int) or isinstance(ordinal, bool):
            return
        seal_prompt_cache_attempt(
            request=request,
            ordinal=ordinal,
            terminal_outcome=terminal_outcome,
        )
    except Exception:  # noqa: BLE001
        return


def _build_openai_raw_retry_ledger_snapshot(
    request: Optional[Request],
) -> Optional[Dict[str, Any]]:
    if request is None:
        return None
    try:
        snapshot = get_request_provider_call_ledger_snapshot(request)
    except Exception:
        return None
    if not isinstance(snapshot, Mapping):
        return None

    request_state = getattr(request, "state", None)
    current_ordinal = (
        getattr(request_state, "aawm_openai_send_ledger_ordinal", None)
        if request_state is not None
        else None
    )
    if not isinstance(current_ordinal, int) or isinstance(current_ordinal, bool):
        current_ordinal = None
    if current_ordinal is not None and current_ordinal <= 0:
        current_ordinal = None
    logical_provider_calls = snapshot.get("logical_provider_calls")
    if (
        current_ordinal is None
        and isinstance(logical_provider_calls, int)
        and not isinstance(logical_provider_calls, bool)
        and logical_provider_calls > 0
    ):
        next_attempt_ordinal = snapshot.get("next_attempt_ordinal")
        if isinstance(next_attempt_ordinal, int) and not isinstance(
            next_attempt_ordinal, bool
        ) and next_attempt_ordinal > 1:
            current_ordinal = next_attempt_ordinal - 1

    result: Dict[str, Any] = {}
    request_fingerprint = _clean_passthrough_error_context_value(
        snapshot.get("request_fingerprint")
    )
    if request_fingerprint is not None:
        result["request_fingerprint"] = request_fingerprint
    if current_ordinal is not None:
        result["ledger_current_ordinal"] = current_ordinal
    for key in (
        "logical_provider_calls",
        "max_logical_provider_calls",
        "remaining_logical_provider_calls",
        "next_attempt_ordinal",
    ):
        value = snapshot.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            result[key] = value
    capacity_retry_authorized = snapshot.get("capacity_retry_authorized")
    if isinstance(capacity_retry_authorized, bool):
        result["capacity_retry_authorized"] = capacity_retry_authorized
    capacity_retry_authorization = snapshot.get(
        "capacity_retry_authorization"
    )
    if isinstance(capacity_retry_authorization, Mapping):
        authorization: Dict[str, Any] = {}
        prior_ordinal = capacity_retry_authorization.get("prior_ordinal")
        if (
            isinstance(prior_ordinal, int)
            and not isinstance(prior_ordinal, bool)
            and prior_ordinal > 0
        ):
            authorization["prior_ordinal"] = prior_ordinal
        for key in (
            "target_fingerprint",
            "model_fingerprint",
            "account_fingerprint",
        ):
            value = _clean_passthrough_error_context_value(
                capacity_retry_authorization.get(key)
            )
            if value is not None:
                authorization[key] = value
        if authorization:
            result["capacity_retry_authorization"] = authorization
    return result


def _build_openai_raw_retry_failure_origin(
    request: Optional[Request],
    response: Optional[Any],
) -> Dict[str, Any]:
    """Capture only send identity known at the response/failure boundary."""

    origin: Dict[str, Any] = {}
    try:
        if request is not None:
            snapshot = get_request_provider_call_ledger_snapshot(request)
            if isinstance(snapshot, Mapping):
                request_fingerprint = _clean_passthrough_error_context_value(
                    snapshot.get("request_fingerprint")
                )
                if request_fingerprint is not None:
                    origin["request_fingerprint"] = request_fingerprint

            ledger = get_request_provider_call_ledger(request)
            reservations = getattr(ledger, "reservations", None)
            if isinstance(reservations, (list, tuple)) and reservations:
                reservation = reservations[-1]
                ordinal = getattr(reservation, "ordinal", None)
                if (
                    isinstance(ordinal, int)
                    and not isinstance(ordinal, bool)
                    and ordinal > 0
                ):
                    origin["send_ordinal"] = ordinal
                for attribute_name in (
                    "target_fingerprint",
                    "candidate_fingerprint",
                    "model_fingerprint",
                    "account_fingerprint",
                ):
                    value = _clean_passthrough_error_context_value(
                        getattr(reservation, attribute_name, None)
                    )
                    if value is not None:
                        origin[attribute_name] = value

        observed_status_code = getattr(response, "status_code", None)
        if (
            isinstance(observed_status_code, int)
            and not isinstance(observed_status_code, bool)
            and 100 <= observed_status_code <= 599
        ):
            origin["observed_http_status_code"] = observed_status_code
        if response is not None:
            # A received HTTP response is observation, not authorship of a
            # locally synthesized EOF, policy, or transport failure.
            origin["response_observed"] = True
            origin["provider_provenance_source"] = "response_observation"
    except Exception:
        # The origin is diagnostic-only and must remain best effort.
        return origin
    return origin


def _ensure_openai_raw_retry_failure_origin(
    failure: Optional[Exception],
    *,
    request: Optional[Request],
    response: Optional[Any],
) -> Dict[str, Any]:
    if failure is None:
        return {}
    try:
        existing_origin = getattr(
            failure,
            _AAWM_OPENAI_RAW_RETRY_FAILURE_ORIGIN_ATTR,
            None,
        )
        if isinstance(existing_origin, Mapping):
            return dict(existing_origin)
        if response is None:
            return {}
        origin = _build_openai_raw_retry_failure_origin(request, response)
        if origin:
            setattr(
                failure,
                _AAWM_OPENAI_RAW_RETRY_FAILURE_ORIGIN_ATTR,
                dict(origin),
            )
        return origin
    except Exception:
        return {}


def _openai_raw_retry_provider_returned(
    failure: Optional[Exception],
    origin: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[bool], str]:
    if failure is None:
        return None, "unknown"
    if isinstance(origin, Mapping):
        value = origin.get("provider_returned")
        source = _clean_passthrough_error_context_value(
            origin.get("provider_provenance_source")
        )
        if isinstance(value, bool):
            return value, source or "origin_observation"
    private_marker = getattr(failure, "_aawm_provider_returned", None)
    if isinstance(private_marker, bool):
        return private_marker, "private_transport_marker"
    if isinstance(failure, ResponsesStreamPreCommitFailure):
        typed_marker = getattr(failure, "provider_returned", None)
        if isinstance(typed_marker, bool):
            return typed_marker, "typed_precommit_failure"
    return None, "unknown"


def _copy_openai_raw_retry_event(
    event: Any,
) -> Optional[Dict[str, Any]]:
    """Isolate one already allowlisted server-generated retry event."""

    if not isinstance(event, Mapping):
        return None
    try:
        return copy.deepcopy(dict(event))
    except Exception:
        return None


def _append_openai_raw_retry_event_to_state(
    request_state: Any,
    event: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    try:
        state_events = getattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_STATE_KEY,
            None,
        )
        dropped = getattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_DROPPED_STATE_KEY,
            0,
        )
        if not isinstance(dropped, int) or isinstance(dropped, bool):
            dropped = 0
        if isinstance(state_events, list):
            checked_events = [
                existing_event
                for existing_event in state_events
                if isinstance(existing_event, Mapping)
            ]
            dropped += len(state_events) - len(checked_events)
        else:
            checked_events = []
            if state_events is not None:
                dropped += 1

        sequence = getattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_SEQUENCE_STATE_KEY,
            0,
        )
        if not isinstance(sequence, int) or isinstance(sequence, bool):
            sequence = 0
        sequence += 1
        checked_event = _copy_openai_raw_retry_event(event)
        if checked_event is None:
            return None
        checked_event["event_sequence"] = sequence
        checked_events.append(checked_event)
        overflow = max(0, len(checked_events) - _AAWM_OPENAI_RAW_RETRY_EVENT_MAX)
        if overflow:
            del checked_events[:overflow]
            dropped += overflow
        checked_event["history_dropped_count"] = dropped
        checked_events[-1] = checked_event
        setattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_STATE_KEY,
            checked_events,
        )
        setattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_SEQUENCE_STATE_KEY,
            sequence,
        )
        setattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_DROPPED_STATE_KEY,
            dropped,
        )
        return checked_event
    except Exception:
        return None


def _export_openai_raw_retry_event_history(
    request_state: Any,
) -> Optional[Dict[str, Any]]:
    try:
        state_events = getattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_STATE_KEY,
            None,
        )
        if not isinstance(state_events, list):
            return None
        events = []
        for event in state_events:
            isolated_event = _copy_openai_raw_retry_event(event)
            if isolated_event is not None:
                events.append(isolated_event)
        dropped = getattr(
            request_state,
            _AAWM_OPENAI_RAW_RETRY_EVENT_DROPPED_STATE_KEY,
            0,
        )
        if not isinstance(dropped, int) or isinstance(dropped, bool):
            dropped = 0
        sequence_values = [
            event["event_sequence"]
            for event in events
            if isinstance(event.get("event_sequence"), int)
            and not isinstance(event.get("event_sequence"), bool)
        ]
        return {
            "events": events,
            "dropped_count": max(0, dropped),
            "sequence_start": sequence_values[0] if sequence_values else None,
            "sequence_end": sequence_values[-1] if sequence_values else None,
            "complete": dropped == 0,
        }
    except Exception:
        return None


def _openai_raw_retry_console_should_emit(event: Mapping[str, Any]) -> bool:
    """Healthy non-retryable RAW_RETRY INFO is opt-in; retryable capacity stays on.

    ``AAWM_ALIAS_ROUTE_LOG_HEALTHY=1`` emits every recorded event. Default-off
    keeps gpt-6-astra 400 ``status_not_retryable`` / denied-authorization
    snapshots quiet. Request metadata is still attached either way.
    """
    if _aawm_audit_persist._aawm_alias_route_healthy_json_enabled():
        return True
    if event.get("retryable") is True:
        return True
    if event.get("authorization_result") == "authorized":
        return True
    error_class = event.get("error_class")
    if (
        isinstance(error_class, str)
        and error_class in _RESPONSES_TRANSIENT_CAPACITY_CLASSES
    ):
        return True
    status_code = event.get("classification_status_code")
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        status_code = event.get("observed_http_status_code")
    if (
        isinstance(status_code, int)
        and not isinstance(status_code, bool)
        and (
            status_code == status.HTTP_429_TOO_MANY_REQUESTS
            or status_code in PASSTHROUGH_PRE_FIRST_BYTE_RETRYABLE_STATUS_CODES
        )
    ):
        return True
    return False


def _openai_raw_retry_request_context(
    request: Optional[Request],
    kwargs: Optional[dict],
) -> tuple[Optional[Any], Mapping[str, Any]]:
    """Resolve observable request metadata, state, and selected-route context."""
    try:
        request_metadata = _ensure_passthrough_metadata(kwargs)
    except Exception:
        request_metadata = None

    candidate_context = current_candidate_context(request) if request is not None else {}
    if not isinstance(candidate_context, Mapping):
        candidate_context = {}
    return request_metadata, candidate_context


def _openai_raw_retry_correlation_id(
    litellm_call_id: Optional[str],
    request_state: Optional[Any],
    kwargs: Optional[dict],
) -> Optional[str]:
    """Use the explicit call ID, then kwargs, then request-local aliases."""
    correlation_id = litellm_call_id
    if correlation_id is None and isinstance(kwargs, dict):
        candidate_call_id = kwargs.get("litellm_call_id")
        if candidate_call_id is not None:
            correlation_id = str(candidate_call_id)
    if correlation_id is None and request_state is not None:
        for state_key in (
            "aawm_alias_request_litellm_call_id",
            "litellm_call_id",
            "call_id",
            "request_id",
        ):
            candidate_call_id = getattr(request_state, state_key, None)
            if candidate_call_id is not None:
                correlation_id = str(candidate_call_id)
                break
    return correlation_id


def _openai_raw_retry_failure_origin(
    failure: Optional[Exception],
    failure_origin: Optional[Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Prefer explicit origin, otherwise use origin attached to the failure."""
    if isinstance(failure_origin, Mapping):
        return failure_origin
    if failure is None:
        return {}
    attached_origin = getattr(
        failure,
        _AAWM_OPENAI_RAW_RETRY_FAILURE_ORIGIN_ATTR,
        None,
    )
    return attached_origin if isinstance(attached_origin, Mapping) else {}


def _openai_raw_retry_status_code(
    value: Any,
) -> Optional[int]:
    """Retain real HTTP ordinal values while rejecting booleans."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _openai_raw_retry_provider_provenance(
    provider_returned: Optional[bool],
) -> str:
    if provider_returned is True:
        return "provider_returned"
    if provider_returned is False:
        return "not_returned"
    return "unknown"


def _build_openai_raw_retry_event(
    *,
    event_type: str,
    event_stage: str,
    correlation_id: Optional[str],
    candidate_context: Mapping[str, Any],
    custom_llm_provider: Optional[str],
    origin: Mapping[str, Any],
    observed_classification_status_code: Optional[int],
    provider_returned: Optional[bool],
    provider_provenance_source: Optional[str],
    error_class: Optional[str],
    classification: Optional[str],
    retryable: Optional[bool],
    classification_reason: Optional[str],
    authorization_result: Optional[str],
    authorization_denial_reason: Optional[str],
    ledger: Any,
    provider_error_code: Optional[str],
    provider_error_type: Optional[str],
    provider_error_message: Optional[str],
    failure_origin_label: Optional[str],
) -> Dict[str, Any]:
    """Build the redacted, schema-stable raw-retry observability payload."""
    return {
        "event_source": _AAWM_OPENAI_RAW_RETRY_EVENT_SOURCE,
        "event_type": _clean_passthrough_error_context_value(event_type),
        "event_stage": _clean_passthrough_error_context_value(event_stage),
        "litellm_call_id": _clean_passthrough_error_context_value(correlation_id),
        "provider": _clean_passthrough_error_context_value(
            candidate_context.get("provider") or custom_llm_provider
        ),
        "model": _clean_passthrough_error_context_value(candidate_context.get("model")),
        "route": _AAWM_OPENAI_RAW_RETRY_ROUTE,
        "route_family": _clean_passthrough_error_context_value(
            candidate_context.get("route_family")
        ),
        "selected_account_hash": _clean_passthrough_error_context_value(
            candidate_context.get("account_hash")
        ),
        "selected_account_lane": _clean_passthrough_error_context_value(
            candidate_context.get("lane_key")
        ),
        "selected_account_context_source": "server_selected_account_context",
        "observed_http_status_code": _openai_raw_retry_status_code(
            origin.get("observed_http_status_code")
        ),
        "classification_status_code": _openai_raw_retry_status_code(
            observed_classification_status_code
        ),
        "provider_returned": provider_returned,
        "provider_provenance": _openai_raw_retry_provider_provenance(
            provider_returned
        ),
        "provider_provenance_source": provider_provenance_source,
        "error_class": _clean_passthrough_error_context_value(error_class),
        "classification": _clean_passthrough_error_context_value(classification),
        "retryable": retryable if isinstance(retryable, bool) else None,
        "classification_reason": _clean_passthrough_error_context_value(
            classification_reason
        ),
        "authorization_result": _clean_passthrough_error_context_value(
            authorization_result
        ),
        "authorization_denial_reason": _clean_passthrough_error_context_value(
            authorization_denial_reason
        ),
        "ledger": ledger,
        "provider_error_code": _clean_passthrough_error_context_value(
            provider_error_code
        ),
        "provider_error_type": _clean_passthrough_error_context_value(
            provider_error_type
        ),
        "provider_error_message": _bounded_redacted_retry_message(
            provider_error_message
        ),
        "failure_origin_label": _clean_passthrough_error_context_value(
            failure_origin_label
        ),
    }


def _merge_openai_raw_retry_authorization_fields(
    event: Dict[str, Any],
    ledger: Mapping[str, Any],
) -> None:
    """Add ledger ordinals and authorization fingerprints when present."""
    ledger_current_ordinal = ledger.get("ledger_current_ordinal")
    if (
        isinstance(ledger_current_ordinal, int)
        and not isinstance(ledger_current_ordinal, bool)
        and ledger_current_ordinal > 0
    ):
        event["ledger_current_ordinal"] = ledger_current_ordinal
    authorization = ledger.get("capacity_retry_authorization")
    if not isinstance(authorization, Mapping):
        return
    prior_ordinal = authorization.get("prior_ordinal")
    if (
        isinstance(prior_ordinal, int)
        and not isinstance(prior_ordinal, bool)
        and prior_ordinal > 0
    ):
        event["authorization_prior_ordinal"] = prior_ordinal
    authorization_fingerprints = {
        key: authorization[key]
        for key in (
            "target_fingerprint",
            "model_fingerprint",
            "account_fingerprint",
        )
        if authorization.get(key) is not None
    }
    if authorization_fingerprints:
        event["authorization_fingerprints"] = authorization_fingerprints


def _record_openai_raw_retry_event(  # noqa: PLR0915
    *,
    event_type: str,
    event_stage: str,
    request: Optional[Request],
    kwargs: Optional[dict],
    custom_llm_provider: Optional[str],
    litellm_call_id: Optional[str],
    failure: Optional[Exception],
    response: Optional[Any] = None,
    failure_origin: Optional[Mapping[str, Any]] = None,
    classification_status_code: Optional[int] = None,
    error_class: Optional[str] = None,
    classification: Optional[str] = None,
    retryable: Optional[bool] = None,
    classification_reason: Optional[str] = None,
    authorization_result: Optional[str] = None,
    authorization_denial_reason: Optional[str] = None,
    diagnostic_enabled: bool = False,
    provider_error_code: Optional[str] = None,
    provider_error_type: Optional[str] = None,
    provider_error_message: Optional[str] = None,
    failure_origin_label: Optional[str] = None,
    extras: Optional[Mapping[str, Any]] = None,
) -> None:
    if diagnostic_enabled is not True:
        return
    try:
        observed_classification_status_code = classification_status_code
        if (
            observed_classification_status_code is None
            and isinstance(failure, ResponsesStreamPreCommitFailure)
        ):
            try:
                observed_classification_status_code = failure.status_code
            except Exception:
                observed_classification_status_code = None

        request_metadata, candidate_context = _openai_raw_retry_request_context(
            request,
            kwargs,
        )
        request_state = getattr(request, "state", None) if request is not None else None
        correlation_id = _openai_raw_retry_correlation_id(
            litellm_call_id,
            request_state,
            kwargs,
        )
        origin = _openai_raw_retry_failure_origin(failure, failure_origin)
        ledger = _build_openai_raw_retry_ledger_snapshot(request)
        provider_returned, provider_provenance_source = (
            _openai_raw_retry_provider_returned(failure, origin)
        )
        event: Dict[str, Any] = _build_openai_raw_retry_event(
            event_type=event_type,
            event_stage=event_stage,
            correlation_id=correlation_id,
            candidate_context=candidate_context,
            custom_llm_provider=custom_llm_provider,
            origin=origin,
            observed_classification_status_code=observed_classification_status_code,
            provider_returned=provider_returned,
            provider_provenance_source=provider_provenance_source,
            error_class=error_class,
            classification=classification,
            retryable=retryable,
            classification_reason=classification_reason,
            authorization_result=authorization_result,
            authorization_denial_reason=authorization_denial_reason,
            ledger=ledger,
            provider_error_code=provider_error_code,
            provider_error_type=provider_error_type,
            provider_error_message=provider_error_message,
            failure_origin_label=failure_origin_label,
        )
        origin_field_map = {
            "failure_source_request_fingerprint": "request_fingerprint",
            "failure_source_send_ordinal": "send_ordinal",
            "failure_source_target_fingerprint": "target_fingerprint",
            "failure_source_candidate_fingerprint": "candidate_fingerprint",
            "failure_source_model_fingerprint": "model_fingerprint",
            "failure_source_account_fingerprint": "account_fingerprint",
        }
        for event_key, origin_key in origin_field_map.items():
            value = origin.get(origin_key)
            if event_key.endswith("_ordinal"):
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value > 0
                ):
                    event[event_key] = value
            else:
                cleaned_value = _clean_passthrough_error_context_value(value)
                if cleaned_value is not None:
                    event[event_key] = cleaned_value

        if extras is not None:
            allowed_extras = {
                key: extras[key]
                for key in (
                    "schema",
                    "sequence",
                    "action",
                    "error_code",
                    "synthetic",
                    "attempted_provider_call",
                    "plan",
                    "source",
                    "environment",
                    "provider_returned",
                )
                if key in extras
            }
            if allowed_extras:
                event.update(allowed_extras)

        if isinstance(ledger, Mapping):
            _merge_openai_raw_retry_authorization_fields(event, ledger)

        checked_event = _copy_openai_raw_retry_event(event)
        if checked_event is None:
            return
        if request_state is not None:
            sequenced_event = _append_openai_raw_retry_event_to_state(
                request_state,
                checked_event,
            )
            if sequenced_event is None:
                return
            checked_event = sequenced_event

        if request_metadata is not None and request_state is not None:
            history = _export_openai_raw_retry_event_history(request_state)
            if history is not None:
                request_metadata[_AAWM_OPENAI_RAW_RETRY_EVENT_METADATA_KEY] = (
                    history
                )

        event_json = json.dumps(
            checked_event,
            sort_keys=True,
            separators=(",", ":"),
        )
        if _openai_raw_retry_console_should_emit(checked_event):
            verbose_proxy_logger.info(
                "AAWM_OPENAI_RAW_RETRY: %s",
                event_json,
                extra={
                    "aawm_openai_raw_retry": True,
                    "aawm_openai_raw_retry_event": checked_event,
                },
            )
    except Exception:
        # Observability must never change retry or terminal behavior.
        return


_XAI_OAUTH_SEND_AUTH_SHAPE_FIELDS = (
    "xai_oauth_send_bearer_authorization_present",
    "xai_oauth_send_api_key_absent",
    "xai_oauth_send_x_api_key_absent",
)
_XAI_OAUTH_SEND_AUTH_SHAPE_STATE_FIELD = "_aawm_xai_oauth_send_auth_shape"


def _record_xai_oauth_send_auth_shape(
    *,
    request: Request,
    prepared_request: httpx.Request,
    managed_xai_oauth_request: bool,
) -> dict[str, bool]:
    """Record only the managed xAI outbound authentication header shape."""
    if not managed_xai_oauth_request:
        return {}

    authorization = prepared_request.headers.get("authorization")
    bearer_authorization_present = (
        isinstance(authorization, str)
        and authorization.strip().lower().startswith("bearer ")
        and bool(authorization.strip()[len("bearer ") :].strip())
    )
    header_names = {str(key).lower() for key in prepared_request.headers}
    observation = {
        "xai_oauth_send_bearer_authorization_present": (
            bearer_authorization_present
        ),
        "xai_oauth_send_api_key_absent": "api-key" not in header_names,
        "xai_oauth_send_x_api_key_absent": "x-api-key" not in header_names,
    }

    request_state = getattr(request, "state", None)
    if request_state is not None:
        setattr(
            request_state,
            _XAI_OAUTH_SEND_AUTH_SHAPE_STATE_FIELD,
            dict(observation),
        )

    verbose_proxy_logger.info(
        "Managed xAI OAuth actual-send auth shape: "
        "bearer_authorization_present=%s api_key_absent=%s x_api_key_absent=%s",
        observation["xai_oauth_send_bearer_authorization_present"],
        observation["xai_oauth_send_api_key_absent"],
        observation["xai_oauth_send_x_api_key_absent"],
    )
    return observation


def _xai_oauth_send_auth_shape_metadata(
    request: Request,
) -> dict[str, bool]:
    request_state = getattr(request, "state", None)
    observation = (
        getattr(request_state, _XAI_OAUTH_SEND_AUTH_SHAPE_STATE_FIELD, None)
        if request_state is not None
        else None
    )
    if not isinstance(observation, dict):
        return {}
    return {
        key: observation[key]
        for key in _XAI_OAUTH_SEND_AUTH_SHAPE_FIELDS
        if isinstance(observation.get(key), bool)
    }


def _clear_xai_oauth_send_auth_shape(request: Request) -> None:
    request_state = getattr(request, "state", None)
    if request_state is not None:
        setattr(request_state, _XAI_OAUTH_SEND_AUTH_SHAPE_STATE_FIELD, None)


def _watermark_endpoint_from_path(*parts: Any) -> str:
    combined = " ".join(
        str(part or "") for part in parts if part is not None
    ).lower()
    if "chat/completions" in combined or "chat_completions" in combined:
        return "chat_completions"
    return "responses"


def _get_runtime_text_watermark_config() -> Any:
    payload = None
    try:
        from litellm.proxy.proxy_server import general_settings as _gs

        if isinstance(_gs, dict):
            payload = _gs.get("openai_passthrough_text_watermark")
        else:
            payload = getattr(_gs, "openai_passthrough_text_watermark", None)
    except Exception:
        payload = None
    return load_text_watermark_config(payload)


async def _consume_native_responses_stream_prefix(
    source: Any,
) -> List[Any]:
    """Read one wrapped chunk so pre-header policy failures can surface."""

    consumed_chunks: List[Any] = []
    try:
        consumed_chunks.append(await source.__anext__())
    except StopAsyncIteration:
        pass
    return consumed_chunks


class _PrefixedNativeResponsesAsyncIterator:
    """Replay prefetched chunks while retaining source cleanup ownership."""

    def __init__(self, source: Any, consumed_chunks: List[Any]) -> None:
        self._source = source
        self._consumed_chunks = list(consumed_chunks)
        self._consumed_index = 0
        self._closed = False

    def __aiter__(self) -> _PrefixedNativeResponsesAsyncIterator:
        return self

    def prepend(self, consumed_chunks: List[Any]) -> None:
        if not consumed_chunks:
            return
        remaining = self._consumed_chunks[self._consumed_index :]
        self._consumed_chunks = list(consumed_chunks) + remaining
        self._consumed_index = 0

    async def __anext__(self) -> Any:
        if self._consumed_index < len(self._consumed_chunks):
            chunk = self._consumed_chunks[self._consumed_index]
            self._consumed_index += 1
            return chunk
        try:
            return await self._source.__anext__()
        except StopAsyncIteration:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._source, "aclose", None)
        if callable(close):
            await close()


def _replay_native_responses_stream_prefix(
    source: Any,
    consumed_chunks: List[Any],
) -> AsyncIterator[Any]:
    return _PrefixedNativeResponsesAsyncIterator(source, consumed_chunks)


def _build_native_responses_wrapper_failure_body(
    *,
    wire_trace: OpenAIResponsesWireTrace,
    wrapper_setup_failure: BaseException,
) -> Tuple[bytes, int, Dict[str, str]]:
    """Build one failed terminal while retaining marked policy causes."""

    policy_failure_recorded = wire_trace.record_policy_failure_from_exception(
        wrapper_setup_failure
    )
    precommit_failure = (
        wrapper_setup_failure
        if isinstance(wrapper_setup_failure, ResponsesStreamPreCommitFailure)
        else None
    )
    precommit_http_exception = (
        precommit_failure.as_http_exception()
        if precommit_failure is not None
        else None
    )
    failure_metadata = {
        key: wire_trace.metadata.get(key)
        for key in (
            "policy_failure_kind",
            "policy_failure_code",
            "policy_failure_class",
        )
        if wire_trace.metadata.get(key) is not None
    }
    if policy_failure_recorded:
        failure_code = (
            failure_metadata.get("policy_failure_code")
            or "aawm_stream_wrapper_setup_failed"
        )
        failure_type = (
            failure_metadata.get("policy_failure_class")
            or failure_metadata.get("policy_failure_kind")
            or type(wrapper_setup_failure).__name__
        )
        failure_message = (
            "OpenAI Responses output policy rejected the "
            f"delivered stream: {failure_code}"
        )
    elif precommit_failure is not None:
        failure_code = precommit_failure.error_code or precommit_failure.error_class
        failure_type = precommit_failure.error_type or precommit_failure.error_class
        failure_message = precommit_failure.message
        failure_metadata = {
            "error_class": precommit_failure.error_class,
            "failure_kind": precommit_failure.classification,
            "retryable": precommit_failure.retryable,
            "stream_failure_stage": "stream_interrupted_before_emit",
            "stream_hidden_retry_safe": False,
        }
    else:
        failure_code = "aawm_stream_wrapper_setup_failed"
        failure_type = type(wrapper_setup_failure).__name__
        failure_message = str(wrapper_setup_failure)

    terminal_payload = {
        "type": "response.failed",
        "response": {
            "object": "response",
            "status": "failed",
            "error": {
                "type": failure_type,
                "code": failure_code,
                "message": failure_message,
                "param": None,
            },
            "metadata": failure_metadata,
        },
    }
    wire_trace.terminal_event_type = "response.failed"
    wire_trace.terminal_selected = True
    wire_trace.disposition = OpenAIResponsesWireDisposition.FAILED
    wire_trace.state = OpenAIResponsesWireState.TERMINAL_SELECTED
    wire_trace._done_body = b"data: [DONE]\n\n"
    if precommit_failure is not None:
        wire_trace.metadata.update(
            {
                "aawm_responses_stream_failed": True,
                "aawm_responses_stream_failure_class": precommit_failure.error_class,
                "aawm_stream_failure_stage": "stream_interrupted_before_emit",
                "aawm_route_rollup_turn_suppressed": True,
            }
        )
    else:
        wire_trace.metadata["aawm_stream_wrapper_setup_failed"] = type(
            wrapper_setup_failure
        ).__name__

    status_code = status.HTTP_502_BAD_GATEWAY
    headers: Dict[str, str] = {}
    if precommit_http_exception is not None:
        status_code = precommit_http_exception.status_code
        if precommit_http_exception.headers:
            headers.update(precommit_http_exception.headers)
    elif policy_failure_recorded:
        marked_status_code = getattr(wrapper_setup_failure, "status_code", None)
        if isinstance(marked_status_code, int) and 100 <= marked_status_code <= 599:
            status_code = marked_status_code
    failure_body = (
        b"event: response.failed\ndata: "
        + json.dumps(terminal_payload, separators=(",", ":")).encode("utf-8")
        + b"\n\ndata: [DONE]\n\n"
    )
    wire_trace._terminal_body = failure_body
    return failure_body, status_code, headers


def _is_passthrough_output_policy_exception(exc: BaseException) -> bool:
    marker = getattr(exc, "_aawm_policy_failure", None)
    if isinstance(marker, dict):
        return True
    detail = getattr(exc, "detail", None)
    if not isinstance(detail, dict):
        return False
    metadata = detail.get("metadata")
    if isinstance(metadata, dict) and (
        metadata.get("failure_kind")
        or metadata.get("policy_failure_kind")
        or metadata.get("policy_failure_code")
    ):
        return True
    error = detail.get("error")
    return isinstance(error, dict) and str(
        error.get("code") or ""
    ).startswith("aawm_")


def _serialize_passthrough_policy_exception(exc: BaseException) -> bytes:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, (dict, list)):
        payload: Any = detail
    else:
        payload = {"error": {"message": str(detail or exc)}}
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _set_passthrough_stream_timeout_metadata(
    *, kwargs: Optional[dict], policy: _PassThroughStreamReadTimeoutPolicy
) -> None:
    metadata = _ensure_passthrough_metadata(kwargs)
    metadata["aawm_passthrough_stream_read_timeout_seconds"] = (
        policy.stream_read_timeout_seconds
    )
    metadata["aawm_passthrough_stream_read_timeout_source"] = policy.source
    metadata["aawm_passthrough_connect_timeout_seconds"] = (
        policy.connect_timeout_seconds
    )
    metadata["aawm_passthrough_write_timeout_seconds"] = policy.write_timeout_seconds
    metadata["aawm_passthrough_pool_timeout_seconds"] = policy.pool_timeout_seconds


def _passthrough_header_value(headers: dict, header_name: str) -> Optional[str]:
    normalized_name = header_name.lower()
    for key, value in headers.items():
        if str(key).lower() == normalized_name and value is not None:
            return str(value)
    return None


def _safe_passthrough_query_keys(
    *,
    url: httpx.URL,
    requested_query_params: Optional[dict],
) -> list[str]:
    query_keys = {
        key
        for key, _value in parse_qsl(
            str(urlparse(str(url)).query),
            keep_blank_values=True,
        )
        if key
    }
    if isinstance(requested_query_params, dict):
        query_keys.update(str(key) for key in requested_query_params if str(key))
    return sorted(query_keys)


def _is_grok_billing_passthrough_request(
    *,
    request: Request,
    url: httpx.URL,
    metadata: dict[str, Any],
    custom_llm_provider: Optional[str],
) -> bool:
    route_text = " ".join(
        str(value)
        for value in (
            str(url),
            getattr(request, "url", ""),
            metadata.get("user_api_key_request_route"),
            metadata.get("passthrough_route_family"),
            custom_llm_provider,
        )
        if value is not None
    ).lower()
    return "/billing" in route_text and (
        "grok" in route_text or "xai" in route_text or "x.ai" in route_text
    )


def _record_grok_billing_passthrough_request_contract(
    *,
    request: Request,
    url: httpx.URL,
    headers: dict,
    requested_query_params: Optional[dict],
    metadata: dict[str, Any],
    custom_llm_provider: Optional[str],
) -> None:
    if not _is_grok_billing_passthrough_request(
        request=request,
        url=url,
        metadata=metadata,
        custom_llm_provider=custom_llm_provider,
    ):
        return

    header_names = sorted({str(key).lower() for key in headers if str(key)})
    query_keys = _safe_passthrough_query_keys(
        url=url,
        requested_query_params=requested_query_params,
    )
    user_agent = _passthrough_header_value(headers, "user-agent")
    fingerprint_payload = {
        "header_names": header_names,
        "http_client": "httpx",
        "method": getattr(request, "method", None),
        "query_keys": query_keys,
        "target_host": url.host,
        "target_path": url.path or "/",
        "user_agent": user_agent,
        "x_xai_token_auth_configured": "x-xai-token-auth" in header_names,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()

    metadata.update(
        {
            "grok_billing_passthrough_http_client": "httpx",
            "grok_billing_passthrough_request_method": getattr(
                request,
                "method",
                None,
            ),
            "grok_billing_passthrough_target_host": url.host,
            "grok_billing_passthrough_target_path": url.path or "/",
            "grok_billing_passthrough_query_keys": query_keys,
            "grok_billing_passthrough_query_present": bool(query_keys),
            "grok_billing_passthrough_header_names": header_names,
            "grok_billing_passthrough_user_agent": user_agent,
            "grok_billing_passthrough_x_xai_token_auth_configured": (
                "x-xai-token-auth" in header_names
            ),
            "grok_billing_passthrough_request_contract_fingerprint": fingerprint,
        }
    )


async def _passthrough_hidden_retry_sleep(seconds: float) -> None:
    await wait_for("retry_backoff", asyncio.sleep(seconds))


async def _await_passthrough_pre_first_byte_operation(
    operation: Any,
    *,
    timeout_seconds: Optional[float],
    operation_name: str,
    request: Optional[Request] = None,
) -> Any:
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise _PassthroughHiddenRetryBudgetTimeout(
            f"Pass-through {operation_name} hidden retry budget exhausted"
        )

    async def _run_operation() -> Any:
        if timeout_seconds is None:
            return await operation()

        fence = PrecommitFence()
        operation_coroutine = run_fenced_precommit(operation, fence)
        try:
            operation_task = asyncio.create_task(operation_coroutine, eager_start=True)
        except TypeError:
            operation_coroutine.close()
            operation_task = asyncio.create_task(run_fenced_precommit(operation, fence))
        try:
            if operation_task.done():
                return operation_task.result()
            done, _ = await asyncio.wait(
                {operation_task},
                timeout=timeout_seconds,
            )
            if operation_task not in done:
                raise _PassthroughHiddenRetryBudgetTimeout(
                    f"Pass-through {operation_name} hidden retry budget exhausted"
                )
            return operation_task.result()
        finally:
            if not operation_task.done():
                fence.stopped = True
            pending = await cancel_and_drain_precommit(
                operation_task,
                request=request,
                operation_task=operation_task,
            )
            if pending:
                # Never enter hidden retries while the old operation is unsettled.
                # Preserve caller cancellation; timeout failures use the local 503.
                if not isinstance(sys.exc_info()[1], asyncio.CancelledError):
                    raise PrecommitCleanupTimeout()

    if request is None:
        return await _run_operation()
    return await await_with_client_disconnect(
        _run_operation,
        request=request,
    )


def _get_passthrough_hidden_retry_wait_seconds(attempt_index: int) -> float:
    if attempt_index < 0:
        return 0.0
    if attempt_index < len(PASSTHROUGH_PRE_FIRST_BYTE_RETRY_BACKOFF_SECONDS):
        return float(PASSTHROUGH_PRE_FIRST_BYTE_RETRY_BACKOFF_SECONDS[attempt_index])
    return float(PASSTHROUGH_PRE_FIRST_BYTE_RETRY_BACKOFF_SECONDS[-1])


def _get_passthrough_hidden_retry_budget_seconds() -> float:
    """
    Wall-clock budget for shared pre-first-byte hidden retries.

    Independent of per-attempt HTTP timeouts. When the budget is exceeded the
    retry loop stops even if attempt-count budget remains. Env:
    AAWM_PASSTHROUGH_HIDDEN_RETRY_BUDGET_SECONDS (0 disables the wall-clock bound).
    """
    raw_value = os.getenv("AAWM_PASSTHROUGH_HIDDEN_RETRY_BUDGET_SECONDS")
    if raw_value is None or not str(raw_value).strip():
        return DEFAULT_PASSTHROUGH_PRE_FIRST_BYTE_HIDDEN_RETRY_BUDGET_SECONDS
    try:
        parsed = float(str(raw_value).strip())
    except Exception:
        return DEFAULT_PASSTHROUGH_PRE_FIRST_BYTE_HIDDEN_RETRY_BUDGET_SECONDS
    return max(0.0, parsed)


def _classify_passthrough_hidden_retry_failure(
    exc: Exception,
) -> Tuple[Optional[int], str, Optional[str],]:
    if isinstance(exc, ResponsesStreamPreCommitFailure):
        status_code = 503 if exc.retryable else exc.status_code
        return (
            status_code,
            exc.error_class,
            exc.classification,
        )
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        return status_code, f"http_status_{status_code}", None

    if isinstance(exc, httpx.TimeoutException):
        return None, "upstream_connectivity_failure", "upstream_connectivity_failure"

    if isinstance(exc, httpx.ConnectError):
        message = str(exc).lower()
        if (
            "name resolution" in message
            or "temporary failure in name resolution" in message
        ):
            return None, "transport_dns_failure", "transport_dns_failure"
        return None, "upstream_connectivity_failure", "upstream_connectivity_failure"

    if isinstance(exc, httpx.ReadError):
        return None, "upstream_connectivity_failure", "upstream_connectivity_failure"

    extracted_status_code = _extract_exception_status_code(exc)
    if extracted_status_code is not None:
        return (
            extracted_status_code,
            f"http_status_{extracted_status_code}",
            None,
        )

    return None, exc.__class__.__name__, None


def _bounded_redacted_retry_message(value: Any) -> Optional[str]:
    """Keep a short redacted provider message without request echoes."""

    if not isinstance(value, str) or not value.strip():
        return None
    redacted = _redact_string(value.strip())
    return _clean_passthrough_error_context_value(redacted)


def _typed_precommit_diagnostic_status(
    failure: ResponsesStreamPreCommitFailure,
    status_code: Optional[int],
) -> Optional[int]:
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code
    if failure.retryable:
        return 503
    typed_status = failure.status_code
    if isinstance(typed_status, int) and not isinstance(typed_status, bool):
        return typed_status
    return None


def _classify_passthrough_raw_http_error(
    exc: Exception,
    *,
    status_code: Optional[int],
    request: Optional[Request] = None,
    kwargs: Optional[dict] = None,
    custom_llm_provider: Optional[str] = None,
    litellm_call_id: Optional[str] = None,
    event_stage: str = "raw_classifier",
    diagnostic_enabled: bool = False,
) -> Optional[Tuple[str, str, bool]]:
    def _finish(
        result: Optional[Tuple[str, str, bool]],
        *,
        reason: str,
    ) -> Optional[Tuple[str, str, bool]]:
        result_error_class = result[0] if result is not None else None
        result_classification = result[1] if result is not None else None
        result_retryable = result[2] if result is not None else None
        _record_openai_raw_retry_event(
            event_type="openai_raw_http_classification",
            event_stage=event_stage,
            request=request,
            kwargs=kwargs,
            custom_llm_provider=custom_llm_provider,
            litellm_call_id=litellm_call_id,
            failure=exc,
            classification_status_code=status_code,
            error_class=result_error_class,
            classification=result_classification,
            retryable=result_retryable,
            classification_reason=reason,
            diagnostic_enabled=diagnostic_enabled,
        )
        return result

    if isinstance(exc, ResponsesStreamPreCommitFailure):
        # Typed failures already own control-flow classification. Record that
        # classification instead of an unsupported/null raw result, and return
        # None so this diagnostic cannot overwrite the retry decision.
        _record_openai_raw_retry_event(
            event_type="openai_typed_precommit_classification",
            event_stage=event_stage,
            request=request,
            kwargs=kwargs,
            custom_llm_provider=custom_llm_provider,
            litellm_call_id=litellm_call_id,
            failure=exc,
            classification_status_code=_typed_precommit_diagnostic_status(
                exc,
                status_code,
            ),
            error_class=exc.error_class,
            classification=exc.classification,
            retryable=bool(exc.retryable),
            classification_reason="typed_precommit_failure",
            provider_error_code=exc.error_code,
            provider_error_type=exc.error_type,
            provider_error_message=exc.message,
            failure_origin_label=getattr(exc, "failure_origin", None),
            diagnostic_enabled=diagnostic_enabled,
        )
        return None

    if not isinstance(exc, (HTTPException, httpx.HTTPStatusError)):
        return _finish(None, reason="unsupported_exception")
    if (
        status_code != status.HTTP_429_TOO_MANY_REQUESTS
        and status_code not in PASSTHROUGH_PRE_FIRST_BYTE_RETRYABLE_STATUS_CODES
    ):
        return _finish(None, reason="status_not_retryable")
    provider_returned_429 = (
        status_code == status.HTTP_429_TOO_MANY_REQUESTS
        and getattr(exc, "_aawm_provider_returned", False) is True
    )
    detail: Any = getattr(exc, "detail", None)
    if detail is None and isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.content
        except Exception:
            detail = None

    payload = _coerce_upstream_error_payload(detail)
    error_text = _extract_passthrough_upstream_error_text(exc)
    if payload is None:
        payload = _coerce_upstream_error_payload(error_text)
    if payload is None and error_text.strip():
        payload = {"message": error_text}
    if payload is None:
        if status_code == 520:
            return _finish(
                ("upstream_transient_internal", "transient_upstream", True),
                reason="status_520_fallback",
            )
        if provider_returned_429:
            return _finish(
                ("server_overloaded", "transient_capacity", True),
                reason="provider_429_empty_payload",
            )
        return _finish(None, reason="upstream_payload_unavailable")

    if not payload.get("message") and error_text.strip():
        payload = {**payload, "message": error_text}
    if PassThroughStreamingHandler._is_openai_response_protection_unavailable_payload(
        payload
    ):
        return _finish(
            (
                "openai_response_protection_unavailable",
                "transient_upstream",
                True,
            ),
            reason="openai_response_protection_unavailable",
        )
    classified = PassThroughStreamingHandler._classify_responses_pre_commit_error(
        payload,
        openai_alpha_capacity_retry_enabled=provider_returned_429,
    )
    code, error_type, message = (
        PassThroughStreamingHandler._extract_responses_stream_error_fields(payload)
    )
    payload_text = ""
    try:
        payload_text = json.dumps(payload, sort_keys=True, default=str).lower()
    except Exception:
        payload_text = str(payload).lower()
    fields = " ".join(value or "" for value in (code, error_type, message)).lower()
    fields = f"{fields} {payload_text}"
    if any(
        marker in fields
        for marker in (
            "quota", "usage_limit", "usage limit", "weekly limit",
            "auth", "invalid_api_key", "invalid api key", "credential",
            "token_invalidated", "invalid_token", "invalid_request_error",
            "invalid request", "forbidden",
        )
    ):
        return _finish(
            classified
            if not classified[2]
            else (
                "provider_terminal_error",
                "provider_terminal_error",
                False,
            ),
            reason="explicit_terminal_semantics",
        )
    if status_code == 520:
        return _finish(
            ("upstream_transient_internal", "transient_upstream", True),
            reason="status_520_fallback",
        )
    # Provider-attributed availability statuses are transient even when the
    # body is an opaque/plain-text envelope that the Responses classifier does
    # not recognize.  Keep local/proxy statuses terminal by requiring the
    # private provider-returned marker, and preserve explicit auth/quota
    # semantics above.
    if (
        getattr(exc, "_aawm_provider_returned", False) is True
        and status_code in {500, 502, 503, 504, 529}
        and classified[0] == "provider_terminal_error"
    ):
        return _finish(
            ("upstream_transient_internal", "transient_upstream", True),
            reason="provider_availability_unclassified_payload",
        )
    # Some OpenAI capacity responses contain no body, or a provider-specific
    # shape that the shared Responses classifier cannot recognize. The
    # provider-returned marker is required so local/pre-egress 429s remain
    # terminal instead of entering the long capacity retry budget.
    # A provider-attributed 429 is a transient capacity/rate-limit signal when
    # the payload did not carry one of the explicit account/quota semantics
    # above. Providers commonly return an arbitrary string such as
    # ``{"error":"throttled"}``; treating that unknown envelope as a
    # terminal provider error is what stopped lncrawl/egress sessions instead
    # of allowing the normal retry/failover path to run.
    if provider_returned_429 and classified[0] == "provider_terminal_error":
        return _finish(
            ("server_overloaded", "transient_capacity", True),
            reason="provider_429_unclassified_payload",
        )
    if provider_returned_429 and (
        code in {"capacity_exhausted", "server_is_overloaded"}
        or error_type in {
            "capacity_exhausted",
            "server_is_overloaded",
        }
    ):
        return _finish(
            ("server_overloaded", "transient_capacity", True),
            reason="provider_capacity_alias",
        )
    if (
        code in {"capacity_exhausted", "server_is_overloaded"}
        or error_type in {
            "capacity_exhausted",
            "server_is_overloaded",
        }
    ):
        return _finish(
            ("server_overloaded", "transient_capacity", True),
            reason="raw_capacity_alias",
        )
    return _finish(classified, reason="responses_classifier")


def _is_passthrough_pre_first_byte_hidden_retryable(
    exc: Exception,
    *,
    status_code: Optional[int],
    failure_class: str,
    url: Optional[httpx.URL] = None,
    custom_llm_provider: Optional[str] = None,
    raw_http_classification: Optional[Tuple[str, str, bool]] = None,
) -> bool:
    if (
        getattr(exc, "aawm_call_ledger_exhausted", False)
        or getattr(exc, "aawm_openai_wire_replay_blocked", False)
    ):
        return False
    classified_status_code = status_code
    if (
        classified_status_code is None
        and isinstance(exc, ResponsesStreamPreCommitFailure)
        and not exc.retryable
    ):
        classified_status_code = status.HTTP_502_BAD_GATEWAY
    if _is_known_openai_invalid_encrypted_content_response(
        url=url,
        custom_llm_provider=custom_llm_provider,
        status_code=classified_status_code,
        exc=exc,
    ):
        return False
    if isinstance(exc, ResponsesStreamPreCommitFailure):
        return bool(
            exc.retryable
            and exc.error_class
            in (
                _RESPONSES_TRANSIENT_CAPACITY_CLASSES
                | _RESPONSES_TRANSIENT_STREAM_CLASSES
                | _RESPONSES_ORDINARY_RETRY_CLASSES
            )
            and not exc.pre_commit_retry_exhausted
        )
    if status_code == 429:
        # Retry only provider-returned rate limits that the raw classifier
        # identifies as transient. Account-usage/quota 429s remain terminal so
        # alias routing can apply its normal account failover semantics.
        classification = raw_http_classification
        if classification is None:
            classification = _classify_passthrough_raw_http_error(
                exc,
                status_code=status_code,
                custom_llm_provider=custom_llm_provider,
            )
        return bool(classification is not None and classification[2])
    if status_code in PASSTHROUGH_PRE_FIRST_BYTE_RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
        return True
    if failure_class in {"transport_dns_failure", "upstream_connectivity_failure"}:
        return True
    return False


def _should_log_passthrough_terminal_failure_without_traceback(
    *,
    exc: Exception,
    kwargs: Optional[dict],
    status_code: Optional[int],
) -> bool:
    try:
        metadata = _ensure_passthrough_metadata(kwargs)
        final_outcome = metadata.get("aawm_passthrough_hidden_retry_final_outcome")
        if final_outcome not in {"failed_after_retry", "failed_without_retry"}:
            return False

        if (
            status_code in PASSTHROUGH_PRE_FIRST_BYTE_RETRYABLE_STATUS_CODES
            or status_code == status.HTTP_429_TOO_MANY_REQUESTS
            or status_code == status.HTTP_507_INSUFFICIENT_STORAGE
        ):
            return True

        if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
            return True

        failure_classification = metadata.get(
            "aawm_passthrough_hidden_retry_failure_classification"
        )
        return failure_classification in {
            "upstream_connectivity_failure",
            "transport_dns_failure",
        }
    except Exception as classification_exc:
        verbose_proxy_logger.warning(
            "Failed to classify pass-through terminal failure logging: %s",
            classification_exc,
        )
        return False


def _is_passthrough_alias_managed_safety_policy_denial(
    *,
    exc: Exception,
    status_code: Optional[int],
    error_log_context: Dict[str, Any],
) -> bool:
    if status_code != status.HTTP_403_FORBIDDEN:
        return False
    model_alias = _clean_passthrough_error_context_value(
        error_log_context.get("model_alias")
    )
    if model_alias is None or not model_alias.lower().startswith("aawm-"):
        return False
    text = " ".join(
        str(value)
        for value in (
            exc,
            getattr(exc, "message", None),
            getattr(exc, "detail", None),
        )
        if value is not None
    ).lower()
    return (
        "permission-denied" in text
        and "content violates usage guidelines" in text
        and "safety_check_type_cyber" in text
    )


def _is_passthrough_agent_terminal_error_context(
    error_log_context: Dict[str, Any],
) -> bool:
    model_alias = _clean_passthrough_error_context_value(
        error_log_context.get("model_alias")
    )
    if model_alias and model_alias.lower().startswith("aawm-"):
        return True
    return any(
        error_log_context.get(field)
        for field in (
            "agent_id",
            "agent_name",
            "agent_role",
            "thread_source",
            "dispatch_id",
        )
    )


def _is_passthrough_rate_limit_retryable(
    *,
    status_code: Optional[int],
    metadata: dict,
) -> bool:
    if status_code != 429:
        return False
    return metadata.get("aawm_passthrough_rate_limit_retry_enabled") is True


def _is_passthrough_retryable(
    *,
    exc: Exception,
    status_code: Optional[int],
    metadata: dict,
) -> bool:
    if (
        getattr(exc, "aawm_call_ledger_exhausted", False)
        or getattr(exc, "aawm_openai_wire_replay_blocked", False)
    ):
        return False
    if _is_passthrough_rate_limit_retryable(status_code=status_code, metadata=metadata):
        return True

    if status_code in PASSTHROUGH_PRE_FIRST_BYTE_RETRYABLE_STATUS_CODES:
        # If the exception is a standard HTTPException (e.g. raised by LiteLLM or FastAPI),
        # we preserve the original behavior and log with traceback.
        if isinstance(exc, HTTPException):
            return False
        return True

    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
        return True

    failure_classification = metadata.get(
        "aawm_passthrough_hidden_retry_failure_classification"
    )
    return failure_classification in {
        "upstream_connectivity_failure",
        "transport_dns_failure",
    }


def _is_passthrough_expected_provider_rate_limit(
    *,
    status_code: Optional[int],
) -> bool:
    return status_code == status.HTTP_429_TOO_MANY_REQUESTS


def _is_direct_codex_usage_limit_error_for_rollup(exc: Exception) -> bool:
    """Classify a structured direct-account quota error as failover-bound."""

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_oauth import (
        is_direct_codex_usage_limit_error,
    )

    return is_direct_codex_usage_limit_error(exc)


def _get_passthrough_terminal_failure_kind(
    *,
    hidden_retry_failure_classification: Optional[Any],
) -> str:
    if hidden_retry_failure_classification in {
        "transport_dns_failure",
        "upstream_connectivity_failure",
    }:
        return "transient_provider_connectivity"
    return "expected_upstream_capacity_or_internal"


def _openai_retry_reason_label(
    failure_class: str,
    failure_classification: Optional[str],
) -> Optional[str]:
    """Map a retry class to the operator rollup reason without relabeling transport."""

    normalized_class = str(failure_class or "").strip()
    normalized_classification = str(failure_classification or "").strip()
    if not normalized_class or normalized_class == "success":
        return None
    if (
        normalized_class in _RESPONSES_TRANSIENT_STREAM_CLASSES
        or normalized_class == "stream_interrupted"
        or normalized_classification == "transient_stream_interruption"
    ):
        return "Stream interruption"
    if normalized_class in {
        "upstream_connectivity_failure",
        "transport_dns_failure",
    }:
        return "Transport"
    if normalized_class in {
        "server_overloaded",
        "upstream_overloaded",
        "capacity_exhausted",
    } or normalized_classification == "transient_capacity":
        return "Capacity"
    if (
        normalized_class == "upstream_transient_internal"
        or normalized_classification == "transient_upstream"
    ):
        return "Upstream"
    return None


def _copy_openai_retry_progress(metadata: Dict[str, Any], retry_count: int) -> None:
    """Replace rollup totals with the latest measured snapshot."""

    metadata["aawm_openai_retry_logical_count"] = retry_count
    progress = metadata.get("_aawm_openai_retry_progress")
    if not isinstance(progress, dict):
        return
    measured_wait = progress.get("measured_wait_seconds")
    if isinstance(measured_wait, (int, float)) and not isinstance(measured_wait, bool):
        metadata["aawm_openai_retry_elapsed_wait_seconds"] = round(
            max(0.0, float(measured_wait)),
            3,
        )
    failed_attempt = progress.get("failed_attempt_seconds")
    if isinstance(failed_attempt, (int, float)) and not isinstance(failed_attempt, bool):
        metadata["aawm_openai_retry_failed_attempt_seconds"] = round(
            max(0.0, float(failed_attempt)),
            3,
        )
    scheduled_wait = progress.get("scheduled_wait_seconds")
    if isinstance(scheduled_wait, (int, float)) and not isinstance(scheduled_wait, bool):
        metadata["aawm_openai_retry_scheduled_wait_seconds"] = round(
            max(0.0, float(scheduled_wait)),
            3,
        )
    reasons = progress.get("reasons")
    if isinstance(reasons, list):
        metadata["aawm_openai_retry_reasons"] = [
            reason
            for reason in reasons
            if isinstance(reason, str) and reason.strip()
        ]


def _record_passthrough_hidden_retry_metadata(
    kwargs: Optional[dict],
    *,
    attempt_number: int,
    max_attempts: int,
    status_code: Optional[int],
    failure_class: str,
    wait_seconds: float,
    final_outcome: Optional[str] = None,
    failure_classification: Optional[str] = None,
    request: Optional[Request] = None,
    logical_provider_call_start: Optional[int] = None,
    reservation_rejected: bool = False,
    immutable_openai_binding: Optional[Any] = None,
) -> None:
    if not isinstance(kwargs, dict):
        return
    metadata = _ensure_passthrough_metadata(kwargs)

    attempts = metadata.get("aawm_passthrough_hidden_retry_attempts")
    if not isinstance(attempts, list):
        attempts = []
        metadata["aawm_passthrough_hidden_retry_attempts"] = attempts

    attempt_record: Dict[str, Any] = {
        "attempt": attempt_number,
        "max_attempts": max_attempts,
        "failure_class": failure_class,
        "wait_seconds": round(wait_seconds, 3),
        "attempt_kind": (
            "reservation_denied"
            if reservation_rejected
            else "logical_provider_send_retry"
        ),
    }
    if reservation_rejected:
        attempt_record["attempted_provider_call"] = False
    if status_code is not None:
        attempt_record["status_code"] = status_code
    if failure_classification is not None:
        attempt_record["failure_classification"] = failure_classification
    if isinstance(immutable_openai_binding, _OpenAIEgressBinding):
        attempt_record["expected_model"] = immutable_openai_binding.expected_model
        attempt_record["route_family"] = immutable_openai_binding.route_family

    logical_provider_send_count: Optional[int] = None
    request_ledger = (
        get_request_provider_call_ledger(request)
        if request is not None
        else None
    )
    if request_ledger is not None:
        if logical_provider_call_start is not None:
            logical_provider_send_count = max(
                0,
                request_ledger.logical_provider_calls
                - logical_provider_call_start,
            )
            attempt_record["logical_provider_send_count"] = (
                logical_provider_send_count
            )
        transport_connection_attempts = getattr(
            request_ledger,
            "transport_connection_attempts",
            getattr(request_ledger, "transport_connection_failures", 0),
        )
        metadata["aawm_passthrough_hidden_connection_attempts"] = (
            transport_connection_attempts
        )
        metadata["aawm_passthrough_hidden_connection_failures"] = (
            transport_connection_attempts
        )
    attempts.append(attempt_record)

    if logical_provider_send_count is not None:
        retry_count = max(0, logical_provider_send_count - 1)
    else:
        retry_count = sum(
            1
            for record in attempts
            if isinstance(record, dict)
            and record.get("attempt_kind") == "logical_provider_send_retry"
            and str(record.get("failure_class") or "").strip().lower()
            != "success"
        )
    metadata["aawm_passthrough_hidden_retry_count"] = retry_count
    metadata["aawm_passthrough_hidden_logical_retry_count"] = retry_count
    _copy_openai_retry_progress(metadata, retry_count)
    if final_outcome is not None:
        if logical_provider_send_count is not None:
            if final_outcome.startswith("success"):
                final_outcome = (
                    "success_after_retry" if retry_count > 0 else "success"
                )
            elif final_outcome.startswith("failed"):
                final_outcome = (
                    "failed_after_retry"
                    if retry_count > 0
                    else "failed_without_retry"
                )
        metadata["aawm_passthrough_hidden_retry_final_outcome"] = final_outcome
    if failure_classification is not None:
        metadata[
            "aawm_passthrough_hidden_retry_failure_classification"
        ] = failure_classification
    if isinstance(immutable_openai_binding, _OpenAIEgressBinding):
        metadata["aawm_openai_final_send_binding_expected_model"] = (
            immutable_openai_binding.expected_model
        )


def _mark_passthrough_hidden_retry_budget_exhausted(
    kwargs: Optional[dict],
    *,
    budget_seconds: float,
    elapsed_seconds: float,
) -> None:
    if not isinstance(kwargs, dict):
        return
    metadata = _ensure_passthrough_metadata(kwargs)
    metadata["aawm_passthrough_hidden_retry_budget_seconds"] = budget_seconds
    metadata["aawm_passthrough_hidden_retry_budget_exhausted"] = True
    metadata["aawm_passthrough_hidden_retry_elapsed_seconds"] = round(
        elapsed_seconds, 3
    )


async def _execute_passthrough_pre_first_byte_with_hidden_retries(  # noqa: PLR0915
    *,
    kwargs: Optional[dict],
    operation_name: str,
    operation: Any,
    caller_managed_hidden_retry: bool,
    request: Optional[Request] = None,
    url: Optional[httpx.URL] = None,
    custom_llm_provider: Optional[str] = None,
    immutable_openai_binding: Optional[_OpenAIEgressBinding] = None,
    openai_capacity_coordinator: Optional[
        OpenAIAlphaCapacityRetryCoordinator
    ] = None,
    capacity_recovery_owner: Optional[Any] = None,
) -> Any:
    if capacity_recovery_owner is None and request is not None:
        capacity_recovery_owner = get_or_create_capacity_recovery_owner(
            request,
            deadline_seconds=(
                openai_capacity_coordinator.deadline_seconds
                if openai_capacity_coordinator is not None
                else _get_passthrough_hidden_retry_budget_seconds()
            ),
            max_same_route_retries=(
                32 if openai_capacity_coordinator is not None else 1
            ),
        )

    async def _observe_caller_managed_failure(exc: Exception) -> None:
        """Keep alias-owned retries on the same request-scoped owner."""

        if capacity_recovery_owner is None:
            return
        # The inventory-bound caller decides generic failures using the bound
        # continuation and its one same-account retry. Observing them here
        # would cache a decision without that context, including on 429/529.
        if (
            getattr(getattr(request, "state", None), "aawm_direct_codex_oauth_inventory", False)
            and isinstance(exc, ResponsesStreamPreCommitFailure)
            and exc.error_class == "upstream_transient_internal"
        ):
            return
        status_code = _extract_exception_status_code(exc)
        failure_class, _failure_classification, retryable = (
            _classify_passthrough_hidden_retry_failure(exc)
        )
        error_payload = getattr(exc, "error_payload", None)
        if not isinstance(error_payload, Mapping):
            error_payload = None
        provider_returned = getattr(exc, "_aawm_provider_returned", None)
        if not isinstance(provider_returned, bool):
            provider_returned = getattr(exc, "provider_returned", None)
        capacity = (
            str(failure_class or "").strip().lower()
            in _RESPONSES_TRANSIENT_CAPACITY_CLASSES
            or status_code in {429, 529}
        )
        if not capacity:
            return
        ledger = get_request_provider_call_ledger(request) if request is not None else None
        decision = capacity_recovery_owner.observe(
            CapacityRecoveryObservation(
                provider_returned=provider_returned,
                status_code=status_code,
                error_class=failure_class,
                retryable=bool(retryable),
                commitment=(
                    get_request_openai_wire_commitment(request)
                    if request is not None
                    else None
                ),
                continuation=False,
                cancelled=False,
                ledger_valid=not getattr(exc, "aawm_call_ledger_exhausted", False),
                error_payload=error_payload,
                event_type=getattr(exc, "error_type", None),
                ledger_snapshot=ledger.snapshot() if ledger is not None else None,
                observation_key=exc,
            )
        )
        if isinstance(kwargs, dict):
            _ensure_passthrough_metadata(kwargs)[
                "aawm_capacity_recovery_decision"
            ] = decision.to_metadata()
        if request is not None:
            annotate_capacity_recovery(request, decision)

    if caller_managed_hidden_retry:
        # The alias loop owns retries here and must preserve this operation's
        # failure while checking the request-scoped wire commitment.
        try:
            if openai_capacity_coordinator is not None:
                return await _await_passthrough_pre_first_byte_operation(
                    operation,
                    timeout_seconds=openai_capacity_coordinator.remaining_seconds,
                    operation_name=operation_name,
                )
            return await operation()
        except Exception as exc:
            await _observe_caller_managed_failure(exc)
            raise

    max_attempts = (
        0
        if openai_capacity_coordinator is not None
        else len(PASSTHROUGH_PRE_FIRST_BYTE_RETRY_BACKOFF_SECONDS) + 1
    )
    # Wall-clock budget independent of per-attempt HTTP timeout (RR-056 / B2).
    budget_seconds = (
        openai_capacity_coordinator.deadline_seconds
        if openai_capacity_coordinator is not None
        else _get_passthrough_hidden_retry_budget_seconds()
    )
    start_monotonic = time.monotonic()
    attempt_number = 0
    last_capacity_exception: Optional[Exception] = None
    logical_provider_call_start: Optional[int] = None
    retry_progress: Dict[str, Any] = {
        "measured_wait_seconds": 0.0,
        "failed_attempt_seconds": 0.0,
        "scheduled_wait_seconds": 0.0,
        "reasons": [],
    }
    if isinstance(kwargs, dict):
        _ensure_passthrough_metadata(kwargs)[
            "_aawm_openai_retry_progress"
        ] = retry_progress
    if capacity_recovery_owner is None and request is not None:
        capacity_recovery_owner = get_or_create_capacity_recovery_owner(
            request,
            deadline_seconds=budget_seconds if budget_seconds > 0 else 7200.0,
            max_same_route_retries=(
                32 if openai_capacity_coordinator is not None else 1
            ),
        )

    def _note_retry_reason(class_name: str, classification_name: Optional[str]) -> None:
        label = _openai_retry_reason_label(class_name, classification_name)
        reasons = retry_progress.get("reasons")
        if label and isinstance(reasons, list) and label not in reasons:
            reasons.append(label)

    async def _accumulate_measured_wait(delay: float, sleep: Any) -> Any:
        started = time.monotonic()
        try:
            return await sleep
        finally:
            retry_progress["measured_wait_seconds"] = float(
                retry_progress.get("measured_wait_seconds") or 0.0
            ) + max(0.0, time.monotonic() - started)
            scheduled = float(retry_progress.get("scheduled_wait_seconds") or 0.0)
            retry_progress["scheduled_wait_seconds"] = scheduled + max(0.0, delay)
    if request is not None:
        request_ledger = get_request_provider_call_ledger(request)
        if request_ledger is not None:
            logical_provider_call_start = request_ledger.logical_provider_calls
    while True:
        attempt_number += 1
        if request is not None:
            request_state = getattr(request, "state", None)
            if request_state is not None:
                setattr(
                    request_state,
                    "aawm_openai_send_reason",
                    (
                        f"{operation_name}:initial_logical_send"
                        if attempt_number == 1
                        else f"{operation_name}:hidden_logical_retry"
                    ),
                )
        try:
            operation_started = time.monotonic()
            timeout_seconds: Optional[float] = None
            if budget_seconds > 0:
                timeout_seconds = (
                    openai_capacity_coordinator.remaining_seconds
                    if openai_capacity_coordinator is not None
                    else budget_seconds
                )
                if (
                    openai_capacity_coordinator is None
                    and attempt_number > 1
                ):
                    timeout_seconds = max(
                        0.0,
                        timeout_seconds - (time.monotonic() - start_monotonic),
                    )
            try:
                if request is not None and openai_capacity_coordinator is not None:
                    result = await _await_passthrough_pre_first_byte_operation(
                        operation,
                        timeout_seconds=timeout_seconds,
                        operation_name=operation_name,
                        request=request,
                    )
                else:
                    result = await _await_passthrough_pre_first_byte_operation(
                        operation,
                        timeout_seconds=timeout_seconds,
                        operation_name=operation_name,
                    )
            except ClientDisconnectedCancellation:
                retry_progress["failed_attempt_seconds"] = float(
                    retry_progress.get("failed_attempt_seconds") or 0.0
                ) + max(0.0, time.monotonic() - operation_started)
                if openai_capacity_coordinator is not None:
                    openai_capacity_coordinator.record_terminal(
                        "client_disconnected",
                        error_class="client_disconnected",
                        status_code=None,
                    )
                _record_passthrough_hidden_retry_metadata(
                    kwargs,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    status_code=None,
                    failure_class="client_disconnected",
                    wait_seconds=0.0,
                    final_outcome="cancelled",
                    request=request,
                    logical_provider_call_start=logical_provider_call_start,
                )
                raise
            except asyncio.CancelledError:
                retry_progress["failed_attempt_seconds"] = float(
                    retry_progress.get("failed_attempt_seconds") or 0.0
                ) + max(0.0, time.monotonic() - operation_started)
                if openai_capacity_coordinator is not None:
                    openai_capacity_coordinator.record_terminal(
                        "cancelled",
                        error_class="cancelled",
                        status_code=None,
                    )
                _record_passthrough_hidden_retry_metadata(
                    kwargs,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    status_code=None,
                    failure_class="cancelled",
                    wait_seconds=0.0,
                    final_outcome="cancelled",
                    request=request,
                    logical_provider_call_start=logical_provider_call_start,
                )
                raise
            if openai_capacity_coordinator is not None:
                await openai_capacity_coordinator.signal_success()
                success_response = (
                    result[0] if isinstance(result, tuple) and result else result
                )
                success_status_code = getattr(
                    success_response,
                    "status_code",
                    200,
                )
                if not isinstance(success_status_code, int):
                    success_status_code = 200
                openai_capacity_coordinator.record_terminal(
                    "success",
                    error_class="success",
                    status_code=success_status_code,
                )
            if attempt_number > 1:
                _record_passthrough_hidden_retry_metadata(
                    kwargs,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    status_code=None,
                    failure_class="success",
                    wait_seconds=0.0,
                    final_outcome="success_after_retry",
                    request=request,
                    logical_provider_call_start=logical_provider_call_start,
                    immutable_openai_binding=immutable_openai_binding,
                )
            return result
        except Exception as exc:
            if getattr(exc, "aawm_cleanup_timeout", False):
                if openai_capacity_coordinator is not None:
                    openai_capacity_coordinator.record_terminal(
                        "cleanup_timeout", error_class="aawm_cleanup_timeout",
                        status_code=503,
                    )
                raise
            retry_progress["failed_attempt_seconds"] = float(
                retry_progress.get("failed_attempt_seconds") or 0.0
            ) + max(0.0, time.monotonic() - operation_started)
            # A provider-confirmed capacity result must remain the failure
            # handed to alias routing when the next replacement reservation is
            # denied by the request-wide ledger. The reservation denial is a
            # local admission boundary, not a provider outcome; replacing the
            # prior capacity exception with ProviderCallLedgerExhausted makes
            # candidate/account rotation impossible and terminalizes the
            # request before the normal failover planner runs.
            if (
                isinstance(exc, ProviderCallLedgerExhausted)
                and last_capacity_exception is not None
                and (
                    getattr(last_capacity_exception, "_aawm_provider_returned", None)
                    is True
                    or getattr(last_capacity_exception, "provider_returned", None)
                    is True
                )
            ):
                prior_status_code, prior_failure_class, prior_classification = (
                    _classify_passthrough_hidden_retry_failure(
                        last_capacity_exception
                    )
                )
                setattr(
                    last_capacity_exception,
                    "aawm_capacity_retry_ledger_exhausted",
                    True,
                )
                ledger_snapshot = getattr(exc, "ledger_snapshot", None)
                if isinstance(ledger_snapshot, Mapping):
                    setattr(
                        last_capacity_exception,
                        "capacity_retry_ledger_snapshot",
                        dict(ledger_snapshot),
                    )
                if capacity_recovery_owner is not None:
                    ledger_decision = capacity_recovery_owner.observe(
                        CapacityRecoveryObservation(
                            provider_returned=True,
                            status_code=prior_status_code,
                            error_class=prior_failure_class,
                            retryable=False,
                            commitment=(
                                get_request_openai_wire_commitment(request)
                                if request is not None
                                else None
                            ),
                            ledger_valid=False,
                            error_payload=getattr(
                                last_capacity_exception,
                                "error_payload",
                                None,
                            ),
                            event_type=prior_classification,
                            ledger_snapshot=(
                                dict(ledger_snapshot)
                                if isinstance(ledger_snapshot, Mapping)
                                else None
                            ),
                            observation_key=exc,
                        )
                    )
                    setattr(
                        last_capacity_exception,
                        "aawm_capacity_recovery_decision",
                        ledger_decision.to_metadata(),
                    )
                    if request is not None:
                        annotate_capacity_recovery(request, ledger_decision)
                _record_passthrough_hidden_retry_metadata(
                    kwargs,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    status_code=prior_status_code,
                    failure_class=prior_failure_class,
                    wait_seconds=0.0,
                    final_outcome="failed_after_retry",
                    failure_classification=prior_classification,
                    request=request,
                    logical_provider_call_start=logical_provider_call_start,
                    reservation_rejected=True,
                    immutable_openai_binding=immutable_openai_binding,
                )
                raise last_capacity_exception from exc
            (
                status_code,
                failure_class,
                failure_classification,
            ) = _classify_passthrough_hidden_retry_failure(exc)
            if isinstance(exc, _PassthroughHiddenRetryBudgetTimeout):
                elapsed_seconds = time.monotonic() - start_monotonic
                _record_passthrough_hidden_retry_metadata(
                    kwargs,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    status_code=status_code,
                    failure_class=failure_class,
                    wait_seconds=0.0,
                    final_outcome=(
                        "failed_after_retry"
                        if attempt_number > 1
                        else "failed_without_retry"
                    ),
                    failure_classification=failure_classification,
                    request=request,
                    logical_provider_call_start=logical_provider_call_start,
                    immutable_openai_binding=immutable_openai_binding,
                )
                _mark_passthrough_hidden_retry_budget_exhausted(
                    kwargs,
                    budget_seconds=budget_seconds,
                    elapsed_seconds=elapsed_seconds,
                )
                verbose_proxy_logger.info(
                    "Pass-through %s stopping hidden retries after attempt %s/%s: "
                    "wall-clock budget %.1fs exhausted during in-flight operation "
                    "(elapsed %.1fs)",
                    operation_name,
                    attempt_number,
                    max_attempts,
                    budget_seconds,
                    elapsed_seconds,
                )
                if openai_capacity_coordinator is None:
                    raise
                if last_capacity_exception is not None:
                    terminal_status, terminal_class, _ = (
                        _classify_passthrough_hidden_retry_failure(
                            last_capacity_exception
                        )
                    )
                    raw_terminal = _classify_passthrough_raw_http_error(
                        last_capacity_exception,
                        status_code=terminal_status,
                        request=request,
                        kwargs=kwargs,
                        custom_llm_provider=custom_llm_provider,
                        event_stage="retry_budget_terminal",
                        diagnostic_enabled=True,
                    )
                    if raw_terminal is not None:
                        terminal_class = raw_terminal[0]
                    terminal_exception = (
                        _mark_passthrough_capacity_exception_terminal(
                            last_capacity_exception
                        )
                    )
                    openai_capacity_coordinator.record_terminal(
                        "deadline_exhausted",
                        error_class=terminal_class,
                        status_code=_extract_exception_status_code(terminal_exception),
                    )
                    raise terminal_exception from exc
                openai_capacity_coordinator.record_terminal(
                    "deadline_exhausted",
                    error_class=failure_class,
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                )
                raise _mark_passthrough_capacity_exception_terminal(
                    HTTPException(
                        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                        detail=str(exc),
                    )
                ) from exc
            raw_http_classification = (
                _classify_passthrough_raw_http_error(
                    exc,
                    status_code=status_code,
                    request=request,
                    kwargs=kwargs,
                    custom_llm_provider=custom_llm_provider,
                    event_stage="retry_loop",
                    diagnostic_enabled=True,
                )
                if openai_capacity_coordinator is not None or status_code == 429
                else None
            )
            should_retry = _is_passthrough_pre_first_byte_hidden_retryable(
                exc,
                status_code=status_code,
                failure_class=failure_class,
                url=url,
                custom_llm_provider=custom_llm_provider,
                raw_http_classification=raw_http_classification,
            )
            if raw_http_classification is not None:
                raw_error_class, raw_failure_classification, _ = raw_http_classification
                failure_classification = raw_failure_classification
                _note_retry_reason(
                    raw_error_class or failure_class,
                    failure_classification,
                )
            else:
                _note_retry_reason(failure_class, failure_classification)
            raw_http_capacity_overload = bool(
                raw_http_classification is not None
                and raw_http_classification[0]
                in _RESPONSES_TRANSIENT_CAPACITY_CLASSES
                and raw_http_classification[2]
            )
            capacity_failure = bool(
                (
                    isinstance(exc, ResponsesStreamPreCommitFailure)
                    and exc.error_class in _RESPONSES_TRANSIENT_CAPACITY_CLASSES
                    and exc.retryable
                )
                or raw_http_capacity_overload
            )
            ordinary_stream_retry = bool(
                isinstance(exc, ResponsesStreamPreCommitFailure)
                and (
                    exc.error_class in _RESPONSES_TRANSIENT_STREAM_CLASSES
                    or exc.error_class in _RESPONSES_ORDINARY_RETRY_CLASSES
                )
                and exc.retryable
                and not exc.pre_commit_retry_exhausted
                and not getattr(exc, "aawm_call_ledger_exhausted", False)
                and not getattr(exc, "aawm_openai_wire_replay_blocked", False)
            )
            # The send path publishes ``provider_execution_possible`` before
            # handing the request to httpx so an unknown cancellation cannot
            # be replayed.  A provider-returned pre-first-byte capacity error
            # is different: the provider has explicitly rejected the request
            # before producing output, and the coordinator has granted one
            # bounded replacement send.  Keep that retry eligible while
            # retaining the fail-closed rule for unknown outcomes, delivered
            # effects, and every other commitment reason.
            commitment_reason = (
                get_responses_replay_commitment_reason(request)
                if request is not None
                else None
            )
            provider_returned = getattr(exc, "_aawm_provider_returned", None)
            if not isinstance(provider_returned, bool):
                provider_returned = getattr(exc, "provider_returned", None)
            error_payload = getattr(exc, "error_payload", None)
            if not isinstance(error_payload, Mapping):
                error_payload = None
            event_type = getattr(exc, "error_type", None)
            if not isinstance(event_type, str) or not event_type.strip():
                event_type = (
                    error_payload.get("type")
                    if isinstance(error_payload, Mapping)
                    else None
                )
            request_ledger = (
                get_request_provider_call_ledger(request)
                if request is not None
                else None
            )
            recovery_decision = None
            if capacity_failure and capacity_recovery_owner is not None:
                recovery_decision = capacity_recovery_owner.observe(
                    CapacityRecoveryObservation(
                        provider_returned=provider_returned,
                        status_code=(
                            _extract_exception_status_code(exc)
                            if status_code is None
                            else status_code
                        ),
                        error_class=(
                            raw_http_classification[0]
                            if raw_http_classification is not None
                            else failure_class
                        ),
                        retryable=True,
                        commitment=(
                            get_request_openai_wire_commitment(request)
                            if request is not None
                            else None
                        ),
                        continuation=False,
                        cancelled=False,
                        ledger_valid=not getattr(
                            exc, "aawm_call_ledger_exhausted", False
                        ),
                        error_payload=error_payload,
                        event_type=event_type,
                        ledger_snapshot=(
                            request_ledger.snapshot()
                            if request_ledger is not None
                            else None
                        ),
                        observation_key=exc,
                    )
                )
                if isinstance(kwargs, dict):
                    _ensure_passthrough_metadata(kwargs)[
                        "aawm_capacity_recovery_decision"
                    ] = recovery_decision.to_metadata()
                if request is not None:
                    annotate_capacity_recovery(request, recovery_decision)
                if recovery_decision.action in {
                    CapacityRecoveryAction.REPLAY_VETO,
                    CapacityRecoveryAction.BUDGET_EXHAUSTED,
                    CapacityRecoveryAction.TERMINAL,
                }:
                    capacity_failure = False
                    should_retry = False
                elif recovery_decision.action == CapacityRecoveryAction.RETRY_SAME_ROUTE:
                    should_retry = True
                    capacity_recovery_owner.consume_decision(
                        recovery_decision,
                        consumer="hidden-pre-first-byte",
                    )
                    if request is not None and provider_returned is True:
                        authorize_capacity_recovery_replay(
                            request,
                            allow_unknown_semantics=(
                                isinstance(error_payload, Mapping)
                                and event_type == "response.failed"
                            ),
                        )
                elif recovery_decision.action in {
                    CapacityRecoveryAction.ROUTE_TRANSITION,
                    CapacityRecoveryAction.REDISPATCH,
                }:
                    # The hidden helper owns only same-route sends.  Return
                    # the provider failure to the outer route/candidate
                    # planner so it can select the next account or consume a
                    # server-side handoff under the same owner.
                    capacity_failure = False
                    should_retry = False
            capacity_retry_authorized = None
            if request_ledger is not None:
                capacity_retry_authorized = bool(
                    request_ledger.snapshot().get("capacity_retry_authorized")
                    is True
                )
            provisional_capacity_retry = bool(
                capacity_failure
                and openai_capacity_coordinator is not None
                and (
                    request is None
                    or provider_returned is True
                )
                and not getattr(exc, "aawm_call_ledger_exhausted", False)
                and not getattr(exc, "aawm_openai_wire_replay_blocked", False)
                and (
                    request is None
                    or is_openai_capacity_recovery_safe(
                        get_request_openai_wire_commitment(request),
                        provider_returned=provider_returned,
                        capacity_retry_authorized=capacity_retry_authorized,
                        status_code=(
                            _extract_exception_status_code(exc)
                            if status_code is None
                            else status_code
                        ),
                        error_class=(
                            raw_http_classification[0]
                            if raw_http_classification is not None
                            else failure_class
                        ),
                        error_payload=error_payload,
                        event_type=event_type,
                    )
                )
            )
            if provisional_capacity_retry and commitment_reason not in (
                None,
                "provider_execution_possible",
            ):
                # A typed response.failed envelope can prove that the
                # provisional/unknown latch carried no output or tool effect.
                # Normalize that one safe state before the next send so the
                # final-send replay guard sees the same bounded capacity
                # authorization as this retry owner.
                if relax_openai_wire_replay_for_capacity(
                    request,
                    provider_returned=provider_returned,
                    capacity_retry_authorized=capacity_retry_authorized,
                    status_code=(
                        _extract_exception_status_code(exc)
                        if status_code is None
                        else status_code
                    ),
                    error_class=(
                        raw_http_classification[0]
                        if raw_http_classification is not None
                        else failure_class
                    ),
                    error_payload=error_payload,
                    event_type=event_type,
                ):
                    commitment_reason = "provider_execution_possible"
            if commitment_reason is not None and not provisional_capacity_retry:
                if openai_capacity_coordinator is not None:
                    openai_capacity_coordinator.record_terminal(
                        "wire_replay_committed",
                        error_class=failure_class,
                        status_code=status_code,
                    )
                capacity_failure = False
                ordinary_stream_retry = False
                should_retry = False
            if (
                openai_capacity_coordinator is not None
                and capacity_failure
            ):
                last_capacity_exception = exc
                remaining_seconds = openai_capacity_coordinator.remaining_seconds
                try:
                    remaining_seconds_value = float(remaining_seconds)
                except (TypeError, ValueError):
                    remaining_seconds_value = None
                if (
                    remaining_seconds_value is not None
                    and remaining_seconds_value <= 0.0
                ):
                    terminal_exception = (
                        _mark_passthrough_capacity_exception_terminal(exc)
                    )
                    openai_capacity_coordinator.record_terminal(
                        "deadline_exhausted",
                        error_class=(
                            raw_http_classification[0]
                            if raw_http_classification is not None
                            else failure_class
                        ),
                        status_code=_extract_exception_status_code(terminal_exception),
                    )
                    _record_passthrough_hidden_retry_metadata(
                        kwargs,
                        attempt_number=attempt_number,
                        max_attempts=0,
                        status_code=status_code,
                        failure_class=failure_class,
                        wait_seconds=0.0,
                        final_outcome="failed_after_retry",
                        failure_classification=failure_classification,
                        request=request,
                        logical_provider_call_start=logical_provider_call_start,
                        immutable_openai_binding=immutable_openai_binding,
                        reservation_rejected=bool(
                            getattr(
                                terminal_exception,
                                "aawm_call_ledger_exhausted",
                                False,
                            )
                            or getattr(
                                terminal_exception,
                                "aawm_openai_wire_replay_blocked",
                                False,
                            )
                        ),
                    )
                    _mark_passthrough_hidden_retry_budget_exhausted(
                        kwargs,
                        budget_seconds=openai_capacity_coordinator.deadline_seconds,
                        elapsed_seconds=openai_capacity_coordinator.elapsed_seconds,
                    )
                    raise terminal_exception
                next_wait_seconds = openai_capacity_coordinator.next_wait_seconds()
                try:
                    next_wait_seconds = float(next_wait_seconds)
                except (TypeError, ValueError):
                    next_wait_seconds = RESPONSES_PRE_COMMIT_TRANSIENT_RETRY_WAIT_SECONDS
                if remaining_seconds_value is not None:
                    wait_seconds = min(next_wait_seconds, remaining_seconds_value)
                else:
                    wait_seconds = next_wait_seconds
                should_retry = True
            elif (
                openai_capacity_coordinator is not None
                and ordinary_stream_retry
            ):
                # Stream replacement sends use remaining ordinary ledger
                # admission. They do not receive a capacity grant or the
                # capacity delay schedule.
                stream_ledger = (
                    get_request_provider_call_ledger(request)
                    if request is not None
                    else None
                )
                remaining_ordinary_sends = None
                if stream_ledger is not None:
                    remaining_ordinary_sends = stream_ledger.snapshot().get(
                        "remaining_logical_provider_calls"
                    )
                if (
                    isinstance(remaining_ordinary_sends, int)
                    and not isinstance(remaining_ordinary_sends, bool)
                    and remaining_ordinary_sends > 0
                    and (
                        exc.error_class
                        != "openai_response_protection_unavailable"
                        or attempt_number
                        < RESPONSES_PRE_COMMIT_TRANSIENT_MAX_ATTEMPTS
                    )
                ):
                    should_retry = True
                    wait_seconds = float(exc.retry_after_seconds or 10.0)
                else:
                    should_retry = False
                    wait_seconds = 0.0
            elif openai_capacity_coordinator is not None:
                # The coordinator owns only OpenAI/Codex capacity retries. Do
                # not let generic retryable errors enter a zero-second loop.
                should_retry = False
                wait_seconds = 0.0
            else:
                wait_seconds = 0.0
            if (
                openai_capacity_coordinator is None
                and isinstance(exc, ResponsesStreamPreCommitFailure)
                and attempt_number >= RESPONSES_PRE_COMMIT_TRANSIENT_MAX_ATTEMPTS
            ):
                should_retry = False
                exc.pre_commit_retry_exhausted = True
                if exc.error_class == "openai_response_protection_unavailable":
                    exc.retry_after_seconds = 0.0
            if not should_retry or (
                openai_capacity_coordinator is None
                and attempt_number >= max_attempts
            ):
                if openai_capacity_coordinator is not None:
                    openai_capacity_coordinator.record_terminal(
                        "non_capacity_error",
                        error_class=failure_class,
                        status_code=status_code,
                    )
                _record_passthrough_hidden_retry_metadata(
                    kwargs,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    status_code=status_code,
                    failure_class=failure_class,
                    wait_seconds=0.0,
                    final_outcome=(
                        "failed_after_retry"
                        if attempt_number > 1
                        else "failed_without_retry"
                    ),
                    failure_classification=failure_classification,
                    request=request,
                    logical_provider_call_start=logical_provider_call_start,
                    immutable_openai_binding=immutable_openai_binding,
                    reservation_rejected=bool(
                        getattr(exc, "aawm_call_ledger_exhausted", False)
                        or getattr(
                            exc,
                            "aawm_openai_wire_replay_blocked",
                            False,
                        )
                    ),
                )
                raise

            if isinstance(exc, ResponsesStreamPreCommitFailure):
                if openai_capacity_coordinator is None:
                    wait_seconds = float(exc.retry_after_seconds or 10.0)
            else:
                if openai_capacity_coordinator is None:
                    wait_seconds = _get_passthrough_hidden_retry_wait_seconds(
                        attempt_number - 1
                    )
            elapsed_seconds = time.monotonic() - start_monotonic
            # Stop when wall-clock budget is already exhausted, or when the next
            # fixed backoff alone would push total elapsed past the ceiling.
            # budget_seconds <= 0 disables this bound (attempt-count still applies).
            budget_exhausted = bool(
                openai_capacity_coordinator is None
                and
                budget_seconds > 0
                and (
                    elapsed_seconds >= budget_seconds
                    or (elapsed_seconds + wait_seconds) > budget_seconds
                )
            )
            if budget_exhausted:
                _record_passthrough_hidden_retry_metadata(
                    kwargs,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    status_code=status_code,
                    failure_class=failure_class,
                    wait_seconds=0.0,
                    final_outcome=(
                        "failed_after_retry"
                        if attempt_number > 1
                        else "failed_without_retry"
                    ),
                    failure_classification=failure_classification,
                    request=request,
                    logical_provider_call_start=logical_provider_call_start,
                    immutable_openai_binding=immutable_openai_binding,
                    reservation_rejected=bool(
                        getattr(exc, "aawm_call_ledger_exhausted", False)
                        or getattr(
                            exc,
                            "aawm_openai_wire_replay_blocked",
                            False,
                        )
                    ),
                )
                _mark_passthrough_hidden_retry_budget_exhausted(
                    kwargs,
                    budget_seconds=budget_seconds,
                    elapsed_seconds=elapsed_seconds,
                )
                verbose_proxy_logger.info(
                    "Pass-through %s stopping hidden retries after attempt %s/%s: "
                    "wall-clock budget %.1fs exceeded (elapsed %.1fs, next_wait %.1fs)",
                    operation_name,
                    attempt_number,
                    max_attempts,
                    budget_seconds,
                    elapsed_seconds,
                    wait_seconds,
                )
                raise

            _record_passthrough_hidden_retry_metadata(
                kwargs,
                attempt_number=attempt_number,
                max_attempts=max_attempts,
                status_code=status_code,
                failure_class=failure_class,
                wait_seconds=wait_seconds,
                failure_classification=failure_classification,
                request=request,
                logical_provider_call_start=logical_provider_call_start,
                immutable_openai_binding=immutable_openai_binding,
            )
            verbose_proxy_logger.info(
                "Pass-through %s hidden retry attempt %s/%s after %s; sleeping %.1fs",
                operation_name,
                attempt_number,
                max_attempts,
                failure_class,
                wait_seconds,
            )
            if openai_capacity_coordinator is not None and capacity_failure:
                if request is not None:
                    try:
                        wakeup_reason = await _accumulate_measured_wait(
                            wait_seconds,
                            await_with_client_disconnect(
                                lambda: openai_capacity_coordinator.sleep_with_wakeup(
                                    wait_seconds,
                                    error_class=failure_class,
                                    status_code=status_code,
                                ),
                                request=request,
                            ),
                        )
                    except ClientDisconnectedCancellation:
                        openai_capacity_coordinator.record_terminal(
                            "client_disconnected",
                            error_class=failure_class,
                            status_code=status_code,
                        )
                        _record_passthrough_hidden_retry_metadata(
                            kwargs,
                            attempt_number=attempt_number,
                            max_attempts=max_attempts,
                            status_code=status_code,
                            failure_class=failure_class,
                            wait_seconds=0.0,
                            final_outcome="cancelled",
                            failure_classification=failure_classification,
                            request=request,
                            logical_provider_call_start=logical_provider_call_start,
                        )
                        raise
                    except asyncio.CancelledError:
                        openai_capacity_coordinator.record_terminal(
                            "cancelled",
                            error_class=failure_class,
                            status_code=status_code,
                        )
                        _record_passthrough_hidden_retry_metadata(
                            kwargs,
                            attempt_number=attempt_number,
                            max_attempts=max_attempts,
                            status_code=status_code,
                            failure_class=failure_class,
                            wait_seconds=0.0,
                            final_outcome="cancelled",
                            failure_classification=failure_classification,
                            request=request,
                            logical_provider_call_start=logical_provider_call_start,
                        )
                        raise
                else:
                    try:
                        wakeup_reason = await _accumulate_measured_wait(
                            wait_seconds,
                            openai_capacity_coordinator.sleep_with_wakeup(
                                wait_seconds,
                                error_class=failure_class,
                                status_code=status_code,
                            ),
                        )
                    except asyncio.CancelledError:
                        openai_capacity_coordinator.record_terminal(
                            "cancelled",
                            error_class=failure_class,
                            status_code=status_code,
                        )
                        _record_passthrough_hidden_retry_metadata(
                            kwargs,
                            attempt_number=attempt_number,
                            max_attempts=max_attempts,
                            status_code=status_code,
                            failure_class=failure_class,
                            wait_seconds=0.0,
                            final_outcome="cancelled",
                            failure_classification=failure_classification,
                            request=request,
                            logical_provider_call_start=logical_provider_call_start,
                        )
                        raise
                openai_capacity_coordinator.record_retry(
                    wakeup_reason,
                    error_class=failure_class,
                    status_code=status_code,
                )
            else:
                try:
                    await _accumulate_measured_wait(
                        wait_seconds,
                        _passthrough_hidden_retry_sleep(wait_seconds),
                    )
                except asyncio.CancelledError:
                    _record_passthrough_hidden_retry_metadata(
                        kwargs,
                        attempt_number=attempt_number,
                        max_attempts=max_attempts,
                        status_code=status_code,
                        failure_class=failure_class,
                        wait_seconds=0.0,
                        final_outcome="cancelled",
                        failure_classification=failure_classification,
                        request=request,
                        logical_provider_call_start=logical_provider_call_start,
                    )
                    raise


def _clean_passthrough_error_context_value(value: Any) -> Optional[str]:
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return None
    if not isinstance(value, (str, int, float)):
        return None

    cleaned = "".join(
        char if char.isprintable() and char not in "\r\n\t" else " "
        for char in str(value).strip()
    )
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None

    lower_cleaned = cleaned.lower()
    if lower_cleaned.startswith(("bearer ", "sk-", "pk-", "xai-", "ya29.")):
        return None

    if len(cleaned) > _AAWM_PASSTHROUGH_ERROR_LOG_MAX_FIELD_CHARS:
        cleaned = cleaned[: _AAWM_PASSTHROUGH_ERROR_LOG_MAX_FIELD_CHARS - 3] + "..."
    return cleaned


def _first_passthrough_error_context_value(
    metadata: Dict[str, Any],
    keys: Tuple[str, ...],
) -> Optional[str]:
    for key in keys:
        value = _clean_passthrough_error_context_value(metadata.get(key))
        if value:
            return value
    return None


def _passthrough_error_context_metadata_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    if isinstance(value, list):
        cleaned_list = []
        for item in value[:20]:
            cleaned = _passthrough_error_context_metadata_value(item)
            if cleaned is not None:
                cleaned_list.append(cleaned)
        return cleaned_list
    if isinstance(value, dict):
        cleaned_dict: Dict[str, Any] = {}
        for key, item in list(value.items())[:20]:
            cleaned_key = _clean_passthrough_error_context_value(key)
            cleaned_value = _passthrough_error_context_metadata_value(item)
            if cleaned_key is not None and cleaned_value is not None:
                cleaned_dict[cleaned_key] = cleaned_value
        return cleaned_dict
    return _clean_passthrough_error_context_value(value)


def _passthrough_error_context_timeout_metadata_value(
    value: Any,
) -> Optional[float]:
    timeout_value = _passthrough_error_context_metadata_value(value)

    if isinstance(timeout_value, bool):
        return None
    if isinstance(timeout_value, str):
        try:
            timeout_value = float(timeout_value.strip())
        except ValueError:
            return None
    if not isinstance(timeout_value, (int, float)):
        return None

    return float(timeout_value) if isfinite(timeout_value) else None


def _is_openai_passthrough_responses_error_context(
    error_log_context: Dict[str, Any],
) -> bool:
    endpoint = str(error_log_context.get("endpoint") or "").lower()
    if "/openai_passthrough/responses" in endpoint:
        return True

    upstream_url = str(error_log_context.get("upstream_url") or "").lower()
    parsed_upstream = urlparse(upstream_url)
    upstream_path = (parsed_upstream.path or "").rstrip("/")
    return upstream_path in {
        "/v1/responses",
        "/backend-api/codex/responses",
        "/responses",
    } or upstream_path.startswith(
        (
            "/v1/responses/",
            "/backend-api/codex/responses/",
            "/responses/",
        )
    )


def _is_openai_alpha_capacity_retry_target(
    *,
    request: Any,
    url: httpx.URL,
    endpoint_type: EndpointType,
) -> bool:
    """Identify eligible OpenAI Responses traffic for the long retry budget."""
    policy_value = os.getenv("AAWM_OPENAI_CAPACITY_RETRY_ENABLED")
    if policy_value is not None and policy_value.strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False
    if endpoint_type != EndpointType.OPENAI:
        return False
    incoming_path = str(getattr(getattr(request, "url", None), "path", "") or "")
    if "/openai_passthrough/" not in incoming_path:
        return False
    if not incoming_path.rstrip("/").endswith(("responses", "v1/responses")):
        return False
    parsed_url = urlparse(str(url))
    hostname = (parsed_url.hostname or "").lower()
    upstream_path = (parsed_url.path or "").rstrip("/")
    if hostname == "api.openai.com" and upstream_path.endswith("/v1/responses"):
        return True
    return hostname == "chatgpt.com" and upstream_path.endswith(
        "/backend-api/codex/responses"
    )


def _extract_passthrough_upstream_error_text(exc: Exception) -> str:
    detail: Any = getattr(exc, "detail", None)
    if detail is None and isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.text
        except Exception:
            detail = None
        if not detail:
            try:
                detail = exc.response.content
            except Exception:
                detail = None

    if isinstance(detail, bytes):
        detail_text = detail.decode("utf-8", errors="replace")
    elif isinstance(detail, dict):
        error_value = detail.get("error")
        if isinstance(error_value, dict):
            detail_text = str(error_value.get("message") or error_value)
        elif error_value is not None:
            detail_text = str(error_value)
        elif detail.get("detail") is not None:
            detail_text = str(detail.get("detail"))
        else:
            detail_text = str(detail)
    elif detail is not None:
        detail_text = str(detail)
    else:
        detail_text = str(exc)

    stripped_detail = detail_text.strip()
    if stripped_detail.startswith(("b'", 'b"')):
        try:
            literal_detail = ast.literal_eval(stripped_detail)
        except Exception:
            literal_detail = None
        if isinstance(literal_detail, bytes):
            detail_text = literal_detail.decode("utf-8", errors="replace")
        elif isinstance(literal_detail, str):
            detail_text = literal_detail

    upstream_payload = _coerce_upstream_error_payload(detail_text)
    if isinstance(upstream_payload, dict):
        error_value = upstream_payload.get("error")
        if isinstance(error_value, dict):
            return str(error_value.get("message") or error_value)
        if error_value is not None:
            return str(error_value)
        detail_value = upstream_payload.get("detail")
        if detail_value is not None:
            return str(detail_value)
    return detail_text


def _sanitize_passthrough_request_shape_error_preview(error_text: str) -> Optional[str]:
    """Bounded upstream deserialization error text without echoed request secrets."""
    normalized = " ".join(str(error_text).split())
    if not normalized:
        return None

    truncate_at = len(normalized)
    for pattern in _AAWM_PASSTHROUGH_REQUEST_SHAPE_ERROR_PREVIEW_TRUNCATE_PATTERNS:
        match = pattern.search(normalized)
        if match is not None:
            truncate_at = min(truncate_at, match.start())
    preview = normalized[:truncate_at].rstrip(" ;,{")
    if truncate_at < len(normalized) and preview and not preview.endswith("[REDACTED]"):
        preview = f"{preview} [REDACTED]"

    redacted = re.sub(
        r"(?i)\b(?:bearer\s+)?sk-[a-z0-9_-]+\b",
        "[REDACTED]",
        preview,
    )
    redacted = re.sub(
        r"(?i)\bbearer\s+[a-z0-9._-]+\b",
        "[REDACTED]",
        redacted,
    )
    redacted = re.sub(
        r"(?i)\b(?:prompt|input|messages|content|tools?|arguments|output|token|authorization|api[_-]?key|bearer)\s*=\s*[^;]+",
        "[REDACTED]",
        redacted,
    )
    redacted = re.sub(
        r'(?i)"(?:prompt|input|messages|content|tools?|arguments|output|authorization|api[_-]?key|token)"\s*:\s*[^,}\]]+',
        '"[REDACTED]"',
        redacted,
    )
    return _clean_passthrough_error_context_value(redacted)


def _get_passthrough_handled_http_error_summary(
    exc: Exception,
    *,
    status_code: Optional[int],
) -> str:
    error_text = _extract_passthrough_upstream_error_text(exc)
    summary = _sanitize_passthrough_request_shape_error_preview(error_text)
    if summary:
        return summary
    if status_code is not None:
        return f"HTTP {status_code} request rejected"
    return "Request rejected"


def _build_passthrough_request_shape_failure_request_payload(
    *,
    error_log_context: Dict[str, Any],
    kwargs: Optional[dict],
    custom_llm_provider: Optional[str],
) -> dict:
    """Minimal failure-hook payload for request-shape 422 without raw body or secrets."""
    request_payload: Dict[str, Any] = {
        "call_type": "pass_through_endpoint",
    }

    litellm_call_id = None
    passthrough_logging_payload = None
    if isinstance(kwargs, dict):
        litellm_call_id = kwargs.get("litellm_call_id")
        passthrough_logging_payload = kwargs.get("passthrough_logging_payload")
        if kwargs.get("call_type"):
            request_payload["call_type"] = kwargs.get("call_type")

    if litellm_call_id:
        request_payload["litellm_call_id"] = litellm_call_id
    elif error_log_context.get("litellm_call_id"):
        request_payload["litellm_call_id"] = error_log_context.get("litellm_call_id")

    model = _clean_passthrough_error_context_value(error_log_context.get("model"))
    if model:
        request_payload["model"] = model

    provider = _clean_passthrough_error_context_value(
        custom_llm_provider or error_log_context.get("provider")
    )
    if provider:
        request_payload["custom_llm_provider"] = provider

    metadata: Dict[str, Any] = {}
    for metadata_key, context_key in (
        ("route_family", "route_family"),
        ("model_alias", "model_alias"),
        ("provider", "provider"),
        ("endpoint", "endpoint"),
        ("upstream_url", "upstream_url"),
        ("status_code", "status_code"),
        ("failure_kind", "failure_kind"),
    ):
        value = _passthrough_error_context_metadata_value(
            error_log_context.get(context_key)
        )
        if value is not None:
            metadata[metadata_key] = value

    for field_name in _AAWM_PASSTHROUGH_ERROR_LOG_REQUEST_SHAPE_KEYS:
        value = _passthrough_error_context_metadata_value(
            error_log_context.get(field_name)
        )
        if value is not None:
            metadata[field_name] = value

    if metadata:
        request_payload["litellm_params"] = {"metadata": metadata}

    if error_log_context.get("failure_kind"):
        request_payload["failure_kind"] = error_log_context.get("failure_kind")

    for field_name in (
        "aawm_passthrough_request_shape_error_class",
        "aawm_passthrough_request_shape_error_message_class",
        "aawm_passthrough_request_shape_error_body_preview",
        "aawm_passthrough_request_shape_summary",
        "aawm_passthrough_request_shape_fingerprint",
        "aawm_passthrough_request_shape_error_fingerprint",
    ):
        value = _passthrough_error_context_metadata_value(
            error_log_context.get(field_name)
        )
        if value is not None:
            request_payload[field_name] = value

    if passthrough_logging_payload is not None:
        safe_logging_payload: Dict[str, Any] = {}
        if isinstance(passthrough_logging_payload, dict):
            for (
                key
            ) in _AAWM_PASSTHROUGH_REQUEST_SHAPE_FAILURE_LOGGING_PAYLOAD_ALLOWLIST:
                if key not in passthrough_logging_payload:
                    continue
                value = passthrough_logging_payload[key]
                cleaned_value = _passthrough_error_context_metadata_value(value)
                if cleaned_value is not None:
                    safe_logging_payload[key] = cleaned_value
        if safe_logging_payload:
            request_payload["passthrough_logging_payload"] = safe_logging_payload

    return request_payload


def _classify_passthrough_request_shape_deserialization_422(
    *,
    status_code: Optional[int],
    error_log_context: Dict[str, Any],
    exc: Exception,
) -> Optional[Dict[str, Any]]:
    if status_code != 422:
        return None
    if not _is_openai_passthrough_responses_error_context(error_log_context):
        return None

    error_text = _extract_passthrough_upstream_error_text(exc)
    normalized_error_text = " ".join(error_text.lower().split())
    if not any(
        marker in normalized_error_text
        for marker in _AAWM_PASSTHROUGH_REQUEST_SHAPE_DESERIALIZATION_MARKERS
    ):
        return None
    if not any(
        marker in normalized_error_text
        for marker in _AAWM_PASSTHROUGH_REQUEST_SHAPE_DESERIALIZATION_VARIANT_MARKERS
    ):
        return None

    if "modelinput" in normalized_error_text:
        message_class = "model_input_deserialization_failed"
    elif (
        "unknown variant" in normalized_error_text
        or "expected one of" in normalized_error_text
    ):
        message_class = "unsupported_variant_deserialization_failed"
    else:
        message_class = "generic_deserialization_failed"

    preview = _sanitize_passthrough_request_shape_error_preview(error_text)
    if preview is None:
        preview = _sanitize_passthrough_request_shape_error_preview(
            normalized_error_text[:_AAWM_PASSTHROUGH_ERROR_LOG_MAX_FIELD_CHARS]
        )

    return {
        "failure_kind": "request_shape_deserialization_failed",
        "aawm_passthrough_request_shape_error_class": (
            "request_shape_deserialization_failed"
        ),
        "aawm_passthrough_request_shape_error_message_class": message_class,
        "aawm_passthrough_request_shape_error_body_preview": preview,
    }


def _build_passthrough_request_shape_summary(
    error_log_context: Dict[str, Any],
) -> Dict[str, Any]:
    summary_fields = (
        "aawm_passthrough_body_container_type",
        "aawm_passthrough_body_top_level_keys",
        "aawm_passthrough_previous_response_id_state",
        "aawm_passthrough_input_container_type",
        "aawm_passthrough_input_item_count",
        "aawm_passthrough_input_item_type_counts",
        "aawm_passthrough_input_item_shape_samples",
        "aawm_passthrough_tool_count",
        "aawm_passthrough_tool_type_counts",
    )
    summary: Dict[str, Any] = {}
    for field_name in summary_fields:
        value = _passthrough_error_context_metadata_value(
            error_log_context.get(field_name)
        )
        if value is not None:
            summary[field_name.removeprefix("aawm_passthrough_")] = value
    return summary


def _build_passthrough_request_shape_fingerprint(
    error_log_context: Dict[str, Any],
) -> str:
    fingerprint_source = _build_passthrough_request_shape_summary(error_log_context)
    fingerprint_source.update(
        {
            "endpoint": error_log_context.get("endpoint"),
            "route_family": error_log_context.get("route_family"),
            "model": error_log_context.get("model"),
            "model_alias": error_log_context.get("model_alias"),
            "provider": error_log_context.get("provider"),
        }
    )
    return hashlib.sha256(
        json.dumps(
            fingerprint_source,
            default=str,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _build_passthrough_request_shape_error_fingerprint(
    *,
    message_class: str,
    preview: Optional[str],
    endpoint: Optional[str],
) -> str:
    fingerprint_source = {
        "endpoint": endpoint,
        "message_class": message_class,
        "preview": preview,
    }
    return hashlib.sha256(
        json.dumps(
            fingerprint_source,
            default=str,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _enrich_passthrough_error_log_context_for_request_shape_422(
    *,
    error_log_context: Dict[str, Any],
    exc: Exception,
) -> Dict[str, Any]:
    classification = _classify_passthrough_request_shape_deserialization_422(
        status_code=error_log_context.get("status_code"),
        error_log_context=error_log_context,
        exc=exc,
    )
    if classification is None:
        return error_log_context

    enriched_context = {
        **error_log_context,
        **classification,
    }
    summary = _build_passthrough_request_shape_summary(enriched_context)
    if summary:
        enriched_context["aawm_passthrough_request_shape_summary"] = summary
    enriched_context[
        "aawm_passthrough_request_shape_fingerprint"
    ] = _build_passthrough_request_shape_fingerprint(enriched_context)
    enriched_context[
        "aawm_passthrough_request_shape_error_fingerprint"
    ] = _build_passthrough_request_shape_error_fingerprint(
        message_class=str(
            classification.get("aawm_passthrough_request_shape_error_message_class")
            or ""
        ),
        preview=classification.get("aawm_passthrough_request_shape_error_body_preview"),
        endpoint=_clean_passthrough_error_context_value(
            enriched_context.get("endpoint")
        ),
    )
    return enriched_context


def _build_passthrough_error_log_request_shape_context(
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    context: Dict[str, Any] = {}
    for field_name in _AAWM_PASSTHROUGH_ERROR_LOG_REQUEST_SHAPE_KEYS:
        value = _passthrough_error_context_metadata_value(metadata.get(field_name))
        if value is not None:
            context[field_name] = value
    return context


def _build_passthrough_error_log_grok_side_channel_context(
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    context: Dict[str, Any] = {}
    for field_name in _AAWM_PASSTHROUGH_ERROR_LOG_GROK_SIDE_CHANNEL_FIELDS:
        value = _passthrough_error_context_metadata_value(metadata.get(field_name))
        if value is not None:
            context[field_name] = value
    return context


def _normalize_passthrough_header_mapping(headers: Optional[dict]) -> Dict[str, Any]:
    return {str(key).lower(): value for key, value in dict(headers or {}).items()}


def _build_passthrough_error_log_auth_context(
    *,
    request: Request,
    final_headers: Optional[dict],
    custom_headers: Optional[dict],
) -> Dict[str, Any]:
    request_headers = _normalize_passthrough_header_mapping(
        _safe_get_request_headers(request)
    )
    custom_header_map = _normalize_passthrough_header_mapping(custom_headers)
    final_header_map = _normalize_passthrough_header_mapping(final_headers)
    auth_header_names: list[str] = []
    auth_header_sources: list[str] = []

    for header_name in _AAWM_PASSTHROUGH_ERROR_LOG_AUTH_HEADER_NAMES:
        if header_name not in final_header_map:
            continue

        auth_header_names.append(header_name)
        pass_through_header_name = f"{PASS_THROUGH_HEADER_PREFIX}{header_name}"
        if pass_through_header_name in request_headers:
            source = f"incoming_pass_through_header:{header_name}"
        elif header_name in custom_header_map:
            source = f"route_custom_header:{header_name}"
        elif header_name in request_headers:
            source = f"incoming_request:{header_name}"
        else:
            source = f"derived_final_header:{header_name}"
        auth_header_sources.append(source)

    credential_sources = {
        source.split(":", 1)[0] for source in auth_header_sources if source
    }
    if not credential_sources:
        auth_credential_source = "none"
    elif len(credential_sources) == 1:
        auth_credential_source = next(iter(credential_sources))
    else:
        auth_credential_source = "mixed"

    return {
        "auth_header_names": auth_header_names,
        "auth_header_sources": auth_header_sources,
        "auth_credential_source": auth_credential_source,
    }


def _passthrough_container_type(value: Any) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if value is None:
        return "null"
    return type(value).__name__


def _count_passthrough_item_types(items: Any) -> Dict[str, int]:
    if not isinstance(items, list):
        return {}

    type_counts: Dict[str, int] = {}
    for item in items:
        if isinstance(item, dict):
            item_type = _clean_passthrough_error_context_value(item.get("type"))
            if not item_type:
                item_type = "object_without_type"
        else:
            item_type = _passthrough_container_type(item)
        type_counts[item_type] = type_counts.get(item_type, 0) + 1
    return dict(sorted(type_counts.items()))


def _build_passthrough_input_item_shape_samples(
    items: Any,
    *,
    max_samples: int = 20,
) -> list[Dict[str, Any]]:
    if not isinstance(items, list) or max_samples <= 0:
        return []

    item_count = len(items)
    if item_count <= max_samples:
        sample_indices = list(range(item_count))
    else:
        head_count = max_samples // 2
        tail_count = max_samples - head_count
        sample_indices = [
            *range(head_count),
            *range(item_count - tail_count, item_count),
        ]

    samples: list[Dict[str, Any]] = []
    for index in sample_indices:
        item = items[index]
        sample: Dict[str, Any] = {
            "index": index,
            "container_type": _passthrough_container_type(item),
        }
        if isinstance(item, dict):
            item_type = _clean_passthrough_error_context_value(item.get("type"))
            sample["type"] = item_type or "object_without_type"
            item_keys = [
                key
                for key in (
                    _clean_passthrough_error_context_value(key)
                    for key in sorted(item.keys(), key=str)
                )
                if key is not None and key != "litellm_logging_obj"
            ]
            sample["keys"] = item_keys[:40]
        samples.append(sample)
    return samples


def _merge_passthrough_request_shape_metadata(
    metadata: Dict[str, Any],
    *,
    request: Request,
    parsed_body: Optional[dict],
    provider_bound_body: Optional[dict],
    json_egress_content_type_removed: Optional[str] = None,
) -> None:
    inbound_content_type = _clean_passthrough_error_context_value(
        request.headers.get("content-type")
    )
    if inbound_content_type:
        metadata.setdefault(
            "aawm_passthrough_inbound_content_type",
            inbound_content_type,
        )

    if json_egress_content_type_removed:
        metadata["aawm_passthrough_json_egress_content_type_removed"] = True
        metadata[
            "aawm_passthrough_json_egress_content_type_removed_value"
        ] = _clean_passthrough_error_context_value(json_egress_content_type_removed)
    else:
        metadata.pop("aawm_passthrough_json_egress_content_type_removed", None)
        metadata.pop("aawm_passthrough_json_egress_content_type_removed_value", None)

    body = provider_bound_body if isinstance(provider_bound_body, dict) else parsed_body
    metadata["aawm_passthrough_body_container_type"] = _passthrough_container_type(body)
    if not isinstance(body, dict):
        return

    top_level_keys = [
        key
        for key in (
            _clean_passthrough_error_context_value(key)
            for key in sorted(body.keys(), key=str)
        )
        if key is not None and key != "litellm_logging_obj"
    ]
    metadata["aawm_passthrough_body_top_level_keys"] = top_level_keys[:40]

    if "previous_response_id" not in body:
        previous_response_id_state = "missing"
    else:
        previous_response_id = body.get("previous_response_id")
        if previous_response_id is None:
            previous_response_id_state = "null"
        elif isinstance(previous_response_id, str) and not previous_response_id:
            previous_response_id_state = "empty"
        else:
            previous_response_id_state = "nonempty"
    metadata["aawm_passthrough_previous_response_id_state"] = (
        previous_response_id_state
    )

    input_value = body.get("input")
    metadata["aawm_passthrough_input_container_type"] = _passthrough_container_type(
        input_value
    )
    if isinstance(input_value, list):
        metadata["aawm_passthrough_input_item_count"] = len(input_value)
        metadata[
            "aawm_passthrough_input_item_type_counts"
        ] = _count_passthrough_item_types(input_value)
        metadata[
            "aawm_passthrough_input_item_shape_samples"
        ] = _build_passthrough_input_item_shape_samples(input_value)

    tools = body.get("tools")
    if isinstance(tools, list):
        metadata["aawm_passthrough_tool_count"] = len(tools)
        metadata["aawm_passthrough_tool_type_counts"] = _count_passthrough_item_types(
            tools
        )
        function_tool_names: list[str] = []
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                continue
            tool_name = _clean_passthrough_error_context_value(tool.get("name"))
            if tool_name:
                function_tool_names.append(tool_name)
        if function_tool_names:
            metadata[
                "aawm_passthrough_provider_bound_function_tool_names"
            ] = function_tool_names[:40]


def _headers_for_json_passthrough_egress(
    headers: Dict[str, Any],
) -> tuple[Dict[str, Any], Optional[str]]:
    json_headers = dict(headers)
    removed_content_type: Optional[str] = None
    has_json_content_type = False
    for header_name in list(json_headers.keys()):
        if str(header_name).lower() in {"content-encoding", "content-length"}:
            # httpx serializes parsed JSON again; inbound framing describes
            # different bytes (including compressed Grok Build requests).
            json_headers.pop(header_name)
            continue
        if str(header_name).lower() == "content-type":
            content_type = _clean_passthrough_error_context_value(
                json_headers[header_name]
            )
            media_type = cast(str, content_type).split(";", 1)[0].strip().lower()
            if media_type == "application/json" or media_type.endswith("+json"):
                has_json_content_type = True
                continue
            removed_content_type = content_type
            json_headers.pop(header_name)
    if not has_json_content_type:
        json_headers["content-type"] = "application/json"
    return json_headers, removed_content_type


def _is_json_passthrough_egress(
    *,
    request: Request,
    raw_body: Optional[bytes],
    provider_bound_body: Optional[dict],
) -> bool:
    if request.method == "GET" or raw_body is not None:
        return False
    return not (
        HttpPassThroughEndpointHelpers.is_multipart(request) is True
        and provider_bound_body is None
    )


def _build_passthrough_error_log_endpoint(
    request: Request,
    *,
    grok_side_channel_endpoint_path_template: Optional[str] = None,
) -> Optional[str]:
    request_url = getattr(request, "url", None)
    parsed_url = urlparse(str(request_url or ""))
    path = parsed_url.path

    if not path:
        direct_path = _clean_passthrough_error_context_value(
            getattr(request_url, "path", None)
        )
        path = direct_path or "/"

    if grok_side_channel_endpoint_path_template:
        if path.startswith("/grok/v1/"):
            path = f"/grok/v1{grok_side_channel_endpoint_path_template}"
        elif path.startswith("/v1/"):
            path = f"/v1{grok_side_channel_endpoint_path_template}"
        else:
            path = grok_side_channel_endpoint_path_template

    safe_query_pairs: list[tuple[str, str]] = []
    for key, value in dict(getattr(request, "query_params", {}) or {}).items():
        normalized_key = str(key).lower()
        if normalized_key not in _AAWM_PASSTHROUGH_ERROR_LOG_SAFE_QUERY_KEYS:
            continue
        safe_key = _clean_passthrough_error_context_value(key)
        safe_value = _clean_passthrough_error_context_value(value)
        if safe_key and safe_value is not None:
            safe_query_pairs.append((safe_key, safe_value))

    if not safe_query_pairs:
        return path
    return f"{path}?{urlencode(safe_query_pairs)}"


def _build_passthrough_error_log_upstream_url(
    url: Optional[httpx.URL],
    *,
    grok_side_channel_endpoint_path_template: Optional[str] = None,
) -> Optional[str]:
    if url is None:
        return None

    parsed_url = urlparse(str(url))
    if parsed_url.scheme and parsed_url.hostname:
        host = parsed_url.hostname
        if parsed_url.port is not None:
            host = f"{host}:{parsed_url.port}"
        path = parsed_url.path or "/"
        if grok_side_channel_endpoint_path_template:
            if path.startswith("/v1/"):
                path = f"/v1{grok_side_channel_endpoint_path_template}"
            else:
                path = grok_side_channel_endpoint_path_template
        return f"{parsed_url.scheme}://{host}{path}"
    return _clean_passthrough_error_context_value(str(url))


def _build_passthrough_error_log_context(
    *,
    request: Request,
    url: Optional[httpx.URL],
    parsed_body: Optional[dict],
    kwargs: Optional[dict],
    passthrough_logging_metadata: Optional[dict],
    custom_llm_provider: Optional[str],
    status_code: Optional[int],
    litellm_call_id: Optional[str],
    final_headers: Optional[dict] = None,
    custom_headers: Optional[dict] = None,
) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}
    if isinstance(parsed_body, dict):
        for metadata_key in ("litellm_metadata", "metadata"):
            metadata_value = parsed_body.get(metadata_key)
            if isinstance(metadata_value, dict):
                metadata.update(metadata_value)

    if isinstance(kwargs, dict):
        litellm_params = kwargs.get("litellm_params")
        if isinstance(litellm_params, dict):
            kwargs_metadata = litellm_params.get("metadata")
            if isinstance(kwargs_metadata, dict):
                metadata.update(kwargs_metadata)

    model = None
    if isinstance(parsed_body, dict):
        model = _clean_passthrough_error_context_value(parsed_body.get("model"))
    model = model or _first_passthrough_error_context_value(
        metadata,
        _AAWM_PASSTHROUGH_ERROR_LOG_MODEL_METADATA_KEYS,
    )

    provider = _clean_passthrough_error_context_value(
        custom_llm_provider
    ) or _first_passthrough_error_context_value(
        metadata,
        _AAWM_PASSTHROUGH_ERROR_LOG_PROVIDER_METADATA_KEYS,
    )

    grok_side_channel_context: Dict[str, Any] = {}
    if isinstance(passthrough_logging_metadata, dict):
        grok_side_channel_context = (
            _build_passthrough_error_log_grok_side_channel_context(
                passthrough_logging_metadata
            )
        )
    grok_side_channel_endpoint_path_template = _clean_passthrough_error_context_value(
        grok_side_channel_context.get("grok_side_channel_endpoint_path_template")
    )

    context = {
        "source": "pass_through_endpoint",
        "container": _clean_passthrough_error_context_value(os.getenv("HOSTNAME")),
        "endpoint": _build_passthrough_error_log_endpoint(
            request,
            grok_side_channel_endpoint_path_template=grok_side_channel_endpoint_path_template,
        ),
        "upstream_url": _build_passthrough_error_log_upstream_url(
            url,
            grok_side_channel_endpoint_path_template=grok_side_channel_endpoint_path_template,
        ),
        "provider": provider,
        "model": model,
        "model_alias": _first_passthrough_error_context_value(
            metadata,
            _AAWM_PASSTHROUGH_ERROR_LOG_MODEL_ALIAS_METADATA_KEYS,
        ),
        "route_family": _first_passthrough_error_context_value(
            metadata,
            _AAWM_PASSTHROUGH_ERROR_LOG_ROUTE_FAMILY_METADATA_KEYS,
        ),
        "status_code": status_code,
        "trace_id": _first_passthrough_error_context_value(
            metadata,
            _AAWM_PASSTHROUGH_ERROR_LOG_TRACE_METADATA_KEYS,
        ),
        "litellm_call_id": _clean_passthrough_error_context_value(litellm_call_id),
        "repository": _first_passthrough_error_context_value(
            metadata,
            ("repository", "repo", "repo_name", "repository_name"),
        ),
        "tenant_id": _first_passthrough_error_context_value(
            metadata,
            ("tenant_id", "repository", "repo", "repo_name"),
        ),
        "agent_name": _first_passthrough_error_context_value(
            metadata,
            ("agent_name", "aawm_agent_name", "codex_agent_name"),
        ),
        "agent_id": _first_passthrough_error_context_value(
            metadata,
            (
                "agent_id",
                "aawm_agent_id",
                "codex_agent_id",
                "claude_agent_id",
                "subagent_id",
                "source_agent_id",
            ),
        ),
        "agent_role": _first_passthrough_error_context_value(
            metadata,
            ("agent_role", "aawm_agent_role", "codex_agent_role"),
        ),
        "agent_profile": _first_passthrough_error_context_value(
            metadata,
            ("agent_profile", "aawm_agent_profile", "codex_agent_profile"),
        ),
        "thread_source": _first_passthrough_error_context_value(
            metadata,
            ("thread_source", "aawm_thread_source", "codex_thread_source"),
        ),
        "session_id": _first_passthrough_error_context_value(
            metadata,
            (
                "session_id",
                "aawm_session_id",
                "codex_session_id",
                "claude_session_id",
            ),
        ),
        "thread_id": _first_passthrough_error_context_value(
            metadata,
            ("thread_id", "aawm_thread_id", "codex_thread_id"),
        ),
        "dispatch_id": _first_passthrough_error_context_value(
            metadata,
            (
                "dispatch_id",
                "agent_dispatch_id",
                "aawm_dispatch_id",
                "codex_dispatch_id",
            ),
        ),
        "redispatch_ordinal": _first_passthrough_error_context_value(
            metadata,
            (
                "redispatch_ordinal",
                "agent_redispatch_ordinal",
                "dispatch_ordinal",
                "aawm_redispatch_ordinal",
            ),
        ),
    }
    context.update(_build_passthrough_error_log_request_shape_context(metadata))
    context.update(grok_side_channel_context)
    context["aawm_passthrough_stream_read_timeout_seconds"] = _passthrough_error_context_timeout_metadata_value(
        metadata.get("aawm_passthrough_stream_read_timeout_seconds")
    )
    context["aawm_passthrough_stream_read_timeout_source"] = _first_passthrough_error_context_value(
        metadata,
        ("aawm_passthrough_stream_read_timeout_source",),
    )
    context["aawm_passthrough_connect_timeout_seconds"] = _passthrough_error_context_timeout_metadata_value(
        metadata.get("aawm_passthrough_connect_timeout_seconds")
    )
    context["aawm_passthrough_write_timeout_seconds"] = _passthrough_error_context_timeout_metadata_value(
        metadata.get("aawm_passthrough_write_timeout_seconds")
    )
    context["aawm_passthrough_pool_timeout_seconds"] = _passthrough_error_context_timeout_metadata_value(
        metadata.get("aawm_passthrough_pool_timeout_seconds")
    )
    context.update(
        _build_passthrough_error_log_auth_context(
            request=request,
            final_headers=final_headers,
            custom_headers=custom_headers,
        )
    )
    return context


def _format_passthrough_span_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat().replace("+00:00", "Z")


def _append_passthrough_lifecycle_span(
    kwargs: Optional[dict],
    *,
    name: str,
    start_time: datetime,
    end_time: datetime,
    span_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    metadata = _ensure_passthrough_metadata(kwargs)
    if not metadata:
        return

    langfuse_spans = metadata.get("langfuse_spans")
    if not isinstance(langfuse_spans, list):
        langfuse_spans = []
        metadata["langfuse_spans"] = langfuse_spans

    descriptor: Dict[str, Any] = {
        "name": name,
        "start_time": _format_passthrough_span_timestamp(start_time),
        "end_time": _format_passthrough_span_timestamp(end_time),
    }
    if span_metadata:
        descriptor["metadata"] = span_metadata
    langfuse_spans.append(descriptor)


def _record_passthrough_duration(
    kwargs: Optional[dict],
    *,
    metric_key: str,
    span_name: str,
    start_time: datetime,
    end_time: datetime,
    span_metadata: Optional[Dict[str, Any]] = None,
) -> float:
    duration_ms = max(0.0, (end_time - start_time).total_seconds() * 1000.0)
    metadata = _ensure_passthrough_metadata(kwargs)
    if metadata:
        metadata[metric_key] = round(duration_ms, 3)
    _append_passthrough_lifecycle_span(
        kwargs,
        name=span_name,
        start_time=start_time,
        end_time=end_time,
        span_metadata={
            "duration_ms": round(duration_ms, 3),
            **(span_metadata or {}),
        },
    )
    return duration_ms


async def set_env_variables_in_header(custom_headers: Optional[dict]) -> Optional[dict]:
    """
    checks if any headers on config.yaml are defined as os.environ/COHERE_API_KEY etc

    only runs for headers defined on config.yaml

    example header can be

    {"Authorization": "Bearer os.environ/COHERE_API_KEY"}
    """
    if custom_headers is None:
        return None
    headers = {}
    for key, value in custom_headers.items():
        # langfuse Api requires base64 encoded headers - it's simpleer to just ask litellm users to set their langfuse public and secret keys
        # we can then get the b64 encoded keys here
        if key == "LANGFUSE_PUBLIC_KEY" or key == "LANGFUSE_SECRET_KEY":
            # langfuse requires b64 encoded headers - we construct that here
            _langfuse_public_key = custom_headers["LANGFUSE_PUBLIC_KEY"]
            _langfuse_secret_key = custom_headers["LANGFUSE_SECRET_KEY"]
            if isinstance(
                _langfuse_public_key, str
            ) and _langfuse_public_key.startswith("os.environ/"):
                _langfuse_public_key = get_secret_str(_langfuse_public_key)
            if isinstance(
                _langfuse_secret_key, str
            ) and _langfuse_secret_key.startswith("os.environ/"):
                _langfuse_secret_key = get_secret_str(_langfuse_secret_key)
            headers["Authorization"] = "Basic " + b64encode(
                f"{_langfuse_public_key}:{_langfuse_secret_key}".encode("utf-8")
            ).decode("ascii")
        else:
            # for all other headers
            headers[key] = value
            if isinstance(value, str) and "os.environ/" in value:
                verbose_proxy_logger.debug(
                    "pass through endpoint - looking up 'os.environ/' variable"
                )
                # get string section that is os.environ/
                start_index = value.find("os.environ/")
                _variable_name = value[start_index:]

                verbose_proxy_logger.debug(
                    "pass through endpoint - getting secret for variable name: %s",
                    _variable_name,
                )
                _secret_value = get_secret_str(_variable_name)
                if _secret_value is not None:
                    new_value = value.replace(_variable_name, _secret_value)
                    headers[key] = new_value
    return headers


async def chat_completion_pass_through_endpoint(  # noqa: PLR0915
    fastapi_response: Response,
    request: Request,
    adapter_id: str,
    user_api_key_dict: UserAPIKeyAuth,
):
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data = {}
    try:
        body = await request.body()
        body_str = body.decode()
        # Prefer JSON directly. ast.literal_eval fails for normal JSON (true/false/null)
        # and was only ever a dead-weight first attempt (RR-056 #11).
        data = json.loads(body_str)

        data["adapter_id"] = adapter_id

        verbose_proxy_logger.debug(
            "Request received by LiteLLM:\n{}".format(json.dumps(data, indent=4)),
        )
        data["model"] = (
            general_settings.get("completion_model", None)  # server default
            or user_model  # model name passed via cli args
            or data.get("model", None)  # default passed in http request
        )
        if user_model:
            data["model"] = user_model

        data = await add_litellm_data_to_request(
            data=data,  # type: ignore
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        # override with user settings, these are params passed via cli
        if user_temperature:
            data["temperature"] = user_temperature
        if user_request_timeout:
            data["request_timeout"] = user_request_timeout
        if user_max_tokens:
            data["max_tokens"] = user_max_tokens
        if user_api_base:
            data["api_base"] = user_api_base

        ### MODEL ALIAS MAPPING ###
        # check if model name in model alias map
        # get the actual model name
        if data["model"] in litellm.model_alias_map:
            data["model"] = litellm.model_alias_map[data["model"]]

        # Check key-specific aliases
        if (
            isinstance(data["model"], str)
            and user_api_key_dict.aliases
            and isinstance(user_api_key_dict.aliases, dict)
            and data["model"] in user_api_key_dict.aliases
        ):
            data["model"] = user_api_key_dict.aliases[data["model"]]

        ### CALL HOOKS ### - modify incoming data before calling the model
        data = await wait_for(
            "request_hooks",
            proxy_logging_obj.pre_call_hook(  # type: ignore
                user_api_key_dict=user_api_key_dict,
                data=data,
                call_type="text_completion",
            ),
        )

        ### ROUTE THE REQUESTs ###
        router_model_names = llm_router.model_names if llm_router is not None else []
        # skip router if user passed their key
        if "api_key" in data:
            llm_response = asyncio.create_task(litellm.aadapter_completion(**data))
        elif (
            llm_router is not None and data["model"] in router_model_names
        ):  # model in router model list
            llm_response = asyncio.create_task(llm_router.aadapter_completion(**data))
        elif (
            llm_router is not None
            and llm_router.model_group_alias is not None
            and data["model"] in llm_router.model_group_alias
        ):  # model set in model_group_alias
            llm_response = asyncio.create_task(llm_router.aadapter_completion(**data))
        elif llm_router is not None and llm_router.has_model_id(
            data["model"]
        ):  # model in router model list
            llm_response = asyncio.create_task(llm_router.aadapter_completion(**data))
        elif (
            llm_router is not None
            and data["model"] not in router_model_names
            and (
                llm_router.default_deployment is not None
                or len(llm_router.pattern_router.patterns) > 0
            )
        ):  # check for wildcard routes or default deployment before checking deployment_names
            llm_response = asyncio.create_task(llm_router.aadapter_completion(**data))
        elif (
            llm_router is not None and data["model"] in llm_router.deployment_names
        ):  # model in router deployments, calling a specific deployment on the router (lowest priority)
            llm_response = asyncio.create_task(
                llm_router.aadapter_completion(**data, specific_deployment=True)
            )
        elif user_model is not None:  # `litellm --model <your-model-name>`
            llm_response = asyncio.create_task(litellm.aadapter_completion(**data))
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "completion: Invalid model name passed in model="
                    + data.get("model", "")
                },
            )

        # Await the llm_response task
        response = await llm_response

        hidden_params = getattr(response, "_hidden_params", {}) or {}
        model_id = hidden_params.get("model_id", None) or ""
        cache_key = hidden_params.get("cache_key", None) or ""
        api_base = hidden_params.get("api_base", None) or ""
        response_cost = hidden_params.get("response_cost", None) or ""

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(
                litellm_call_id=data.get("litellm_call_id", ""), status="success"
            )
        )

        verbose_proxy_logger.debug("final response: %s", response)

        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                model_id=model_id,
                cache_key=cache_key,
                api_base=api_base,
                version=version,
                response_cost=response_cost,
            )
        )

        verbose_proxy_logger.debug("\nResponse from Litellm:\n{}".format(response))
        return response
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict, original_exception=e, request_data=data
        )
        verbose_proxy_logger.exception(
            "litellm.proxy.proxy_server.completion(): Exception occured - {}".format(
                str(e)
            )
        )
        error_msg = f"{str(e)}"
        raise ProxyException(
            message=getattr(e, "message", error_msg),
            type=getattr(e, "type", "None"),
            param=getattr(e, "param", "None"),
            code=getattr(e, "status_code", 500),
        )


class HttpPassThroughEndpointHelpers(BasePassthroughUtils):
    @staticmethod
    def _is_managed_xai_oauth_egress(
        credential_family: Optional[str],
    ) -> bool:
        return (
            str(credential_family or "").strip().casefold()
            == XAI_OAUTH_CREDENTIAL_FAMILY
        )

    @staticmethod
    def _is_exact_xai_egress_credential_family(
        credential_family: Optional[str],
    ) -> bool:
        return str(credential_family or "").strip().casefold() in {
            XAI_OAUTH_CREDENTIAL_FAMILY,
            GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
        }

    @staticmethod
    def _is_openai_bound_egress(
        *,
        custom_llm_provider: Optional[str],
        egress_credential_family: Optional[str],
        expected_target_family: Optional[str],
        url: Union[str, httpx.URL],
    ) -> bool:
        provider = str(custom_llm_provider or "").strip().casefold()
        credential_family = str(
            egress_credential_family or ""
        ).strip().casefold()
        target_family = HttpPassThroughEndpointHelpers.get_target_provider_family(url)
        return (
            provider == "openai"
            or credential_family in {"openai", "codex_oauth"}
            or expected_target_family in {"openai", "codex_oauth"}
            or target_family in {"openai", "codex_oauth"}
        )

    @staticmethod
    def validate_openai_header_duplicates(
        items: Iterable[tuple[str, str]],
        *,
        reject_prefixed: bool = False,
        allow_prefixed_client_credentials: bool = False,
        allowed_prefixed_names: Optional[Iterable[str]] = None,
    ) -> None:
        seen: set[str] = set()
        seen_unprefixed: set[str] = set()
        seen_prefixed: set[str] = set()
        allowed_prefixed = (
            {str(name).casefold() for name in allowed_prefixed_names}
            if allowed_prefixed_names is not None
            else None
        )
        for name, _value in items:
            normalized = str(name).casefold()
            prefixed = normalized.startswith(PASS_THROUGH_HEADER_PREFIX)
            protected_name = (
                normalized[len(PASS_THROUGH_HEADER_PREFIX) :]
                if prefixed
                else normalized
            )
            if protected_name not in _OPENAI_PROTECTED_PASSTHROUGH_HEADERS:
                continue
            if prefixed and (
                reject_prefixed
                or (
                    allowed_prefixed is not None
                    and protected_name not in allowed_prefixed
                )
            ):
                raise HTTPException(
                    status_code=500,
                    detail="Blocked OpenAI egress: ambiguous or forwarded protected headers.",
                )
            if allow_prefixed_client_credentials:
                # Client-owned x-pass-* is a distinct credential class from
                # unprefixed inbound names, which may be another provider's
                # auth on the same request.
                seen_names = seen_prefixed if prefixed else seen_unprefixed
            else:
                seen_names = seen
            if protected_name in seen_names:
                raise HTTPException(
                    status_code=500,
                    detail="Blocked OpenAI egress: ambiguous or forwarded protected headers.",
                )
            seen_names.add(protected_name)
        if allow_prefixed_client_credentials:
            # Inbound Authorization on explicit client-owned Anthropic adapter
            # routes is another provider's auth. Other direct+prefixed pairs
            # of the same protected OpenAI name stay fail-closed.
            for protected_name in seen_prefixed.intersection(seen_unprefixed):
                if protected_name == "authorization":
                    continue
                raise HTTPException(
                    status_code=500,
                    detail="Blocked OpenAI egress: ambiguous or forwarded protected headers.",
                )

    @staticmethod
    def install_client_owned_openai_xpass_headers(
        request_headers: Mapping[str, str],
        binding_headers: dict[str, str],
        *,
        allowed_pass_through_prefixed_headers: Optional[Iterable[str]],
    ) -> None:
        """Install allowlisted client-owned x-pass-* credentials into the binding.

        Strips the prefix and never overwrites an already-selected protected name.
        """

        allowed_names = (
            {str(name).casefold() for name in allowed_pass_through_prefixed_headers}
            if allowed_pass_through_prefixed_headers is not None
            else None
        )
        for name, value in request_headers.items():
            normalized = str(name).casefold()
            if not normalized.startswith(PASS_THROUGH_HEADER_PREFIX):
                continue
            protected_name = normalized[len(PASS_THROUGH_HEADER_PREFIX) :]
            if protected_name not in _OPENAI_PROTECTED_PASSTHROUGH_HEADERS:
                continue
            if (
                allowed_names is not None
                and protected_name not in allowed_names
            ):
                continue
            if protected_name in binding_headers:
                continue
            binding_headers[protected_name] = str(value)

    @staticmethod
    def canonicalize_openai_protected_headers(
        headers: Union[Mapping[str, str], httpx.Headers],
        *,
        protected_headers: Mapping[str, str],
    ) -> httpx.Headers:
        """Install server-owned protected headers last on one canonical map."""

        incoming_items = (
            headers.multi_items() if isinstance(headers, httpx.Headers)
            else list(headers.items())
        )
        HttpPassThroughEndpointHelpers.validate_openai_header_duplicates(
            incoming_items
        )
        protected_items: list[tuple[str, str]] = [
            (str(name), str(value))
            for name, value in dict(protected_headers).items()
        ]
        HttpPassThroughEndpointHelpers.validate_openai_header_duplicates(
            protected_items
        )
        selected_names = {name.casefold() for name, _value in protected_items}
        protected_names = set(_OPENAI_PROTECTED_PASSTHROUGH_HEADERS)
        protected_names.update(selected_names)

        retained: list[tuple[str, str]] = []
        for name, value in incoming_items:
            normal_name = str(name).casefold()
            prefixed = normal_name.startswith(PASS_THROUGH_HEADER_PREFIX)
            protected_name = (
                normal_name[len(PASS_THROUGH_HEADER_PREFIX) :]
                if prefixed
                else normal_name
            )
            if protected_name not in protected_names:
                retained.append((name, value))
            elif normal_name in selected_names:
                selected_names.discard(normal_name)

        canonical = httpx.Headers(retained)
        for name, value in protected_items:
            canonical[name] = value
        return canonical

    @staticmethod
    def _sanitize_egress_guard_target(url: Union[str, httpx.URL]) -> str:
        try:
            parsed_url = urlparse(str(url))
            hostname = parsed_url.hostname
            path = parsed_url.path or "/"
        except (TypeError, ValueError):
            return "unknown-target"
        if not hostname:
            return "unknown-target"
        return f"{hostname}{path}"

    @staticmethod
    def _sanitize_egress_guard_detail(
        detail: str,
        *,
        url: Union[str, httpx.URL],
        safe_target: str,
    ) -> str:
        raw_target = str(url)
        if raw_target and raw_target in detail:
            return detail.replace(raw_target, safe_target)
        return detail

    @staticmethod
    def _raise_egress_guard_block(
        *,
        detail: str,
        url: Union[str, httpx.URL],
        credential_family: Optional[str],
        target_family: Optional[str],
        marker_families: Optional[set[str]] = None,
    ) -> None:
        safe_target = HttpPassThroughEndpointHelpers._sanitize_egress_guard_target(
            url
        )
        safe_detail = HttpPassThroughEndpointHelpers._sanitize_egress_guard_detail(
            detail,
            url=url,
            safe_target=safe_target,
        )
        alert_state = trigger_egress_guard_alert(
            reason=safe_detail,
            target=safe_target,
            credential_family=credential_family,
            target_family=target_family,
        )
        verbose_proxy_logger.critical(
            "Egress guard blocked passthrough request: detail=%s target=%s credential_family=%s target_family=%s marker_families=%s trigger_count=%s",
            safe_detail,
            safe_target,
            credential_family,
            target_family,
            sorted(marker_families) if marker_families else [],
            alert_state.get("trigger_count"),
        )
        raise HTTPException(status_code=500, detail=safe_detail)

    @staticmethod
    def get_opencode_target_route_family(
        url: Union[str, httpx.URL],
    ) -> Optional[str]:
        """OC-010: resolve only canonical OpenCode Zen/Go targets.

        Returns the Zen-distinct ``opencode_zen`` family for the Zen API
        host path, the ``opencode_go`` family for the Go path, or ``None``
        for any configured proxy or unknown host so ordinary family checks
        stay generic-aware.
        """
        parsed_url = urlparse(str(url))
        hostname = (parsed_url.hostname or "").strip().casefold()
        if hostname != "opencode.ai" and not hostname.endswith(".opencode.ai"):
            return None
        normalized_path = "/" + (parsed_url.path or "").lstrip("/")
        if normalized_path.startswith("/zen/go/"):
            return _OPENCODE_GO_TARGET_FAMILY
        if normalized_path.startswith("/zen/"):
            return _OPENCODE_ZEN_TARGET_FAMILY
        return None

    @staticmethod
    def _is_exact_opencode_egress_family(family: Optional[str]) -> bool:
        return str(family or "").strip().casefold() in {
            _OPENCODE_ZEN_CREDENTIAL_FAMILY,
            _OPENCODE_ZEN_TARGET_FAMILY,
            _OPENCODE_GO_CREDENTIAL_FAMILY,
            _OPENCODE_GO_TARGET_FAMILY,
        }

    @staticmethod
    def _provider_family_for_egress_family(
        family: Optional[str],
    ) -> Optional[str]:
        normalized = str(family or "").strip().casefold()
        if not normalized or normalized == "generic":
            return None
        if normalized == "codex_oauth":
            return "openai"
        if normalized in {
            XAI_OAUTH_CREDENTIAL_FAMILY,
            GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
            XAI_OAUTH_ROUTE_FAMILY,
            GROK_NATIVE_OAUTH_ROUTE_FAMILY,
        }:
            return "xai"
        if normalized in {
            _OPENCODE_ZEN_CREDENTIAL_FAMILY,
            _OPENCODE_ZEN_TARGET_FAMILY,
            _OPENCODE_GO_CREDENTIAL_FAMILY,
            _OPENCODE_GO_TARGET_FAMILY,
        }:
            return "opencode"
        return normalized

    @staticmethod
    def _validate_generic_target_egress(
        *,
        url: Union[str, httpx.URL],
        credential_family: Optional[str],
        expected_target_family: Optional[str],
        marker_families: set[str],
    ) -> None:
        normalized_credential_family = str(
            credential_family or ""
        ).strip().casefold()
        normalized_expected_family = str(
            expected_target_family or ""
        ).strip().casefold()
        expected_provider_family = (
            HttpPassThroughEndpointHelpers._provider_family_for_egress_family(
                normalized_expected_family
            )
        )
        credential_provider_family = (
            HttpPassThroughEndpointHelpers._provider_family_for_egress_family(
                normalized_credential_family
            )
        )
        provider_scoped_egress = bool(
            normalized_credential_family
            or normalized_expected_family
            or marker_families
        )
        openai_bound_egress = HttpPassThroughEndpointHelpers._is_openai_bound_egress(
            custom_llm_provider=None,
            egress_credential_family=credential_family,
            expected_target_family=expected_target_family,
            url=url,
        )
        detail: Optional[str] = None
        if normalized_expected_family and expected_provider_family is None:
            detail = (
                "Blocked passthrough egress: the expected family is not a "
                "recognized provider family for an unknown target."
            )
        elif (
            credential_provider_family is not None
            and expected_provider_family is not None
            and credential_provider_family != expected_provider_family
        ):
            detail = (
                "Blocked passthrough egress: the expected provider family "
                "does not match the credential family for an unknown target."
            )
        exact_credential_route_families = {
            XAI_OAUTH_CREDENTIAL_FAMILY: XAI_OAUTH_ROUTE_FAMILY,
            GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY: GROK_NATIVE_OAUTH_ROUTE_FAMILY,
            _OPENCODE_ZEN_CREDENTIAL_FAMILY: _OPENCODE_ZEN_TARGET_FAMILY,
            _OPENCODE_GO_CREDENTIAL_FAMILY: _OPENCODE_GO_TARGET_FAMILY,
        }
        required_route_family = exact_credential_route_families.get(
            normalized_credential_family
        )
        if (
            detail is None
            and required_route_family is not None
            and normalized_expected_family != required_route_family
        ):
            detail = (
                "Blocked passthrough egress: the expected route family does "
                "not match the credential family for an unknown target."
            )
        marker_provider_family = expected_provider_family or credential_provider_family
        if detail is None and marker_provider_family is not None:
            cross_provider_markers = {
                marker for marker in marker_families if marker != marker_provider_family
            }
            if cross_provider_markers:
                detail = (
                    "Blocked passthrough egress due to cross-provider "
                    "credential/header markers: target=generic, "
                    f"expected={marker_provider_family}, "
                    f"markers={sorted(cross_provider_markers)}."
                )
        if detail is None and provider_scoped_egress and not openai_bound_egress:
            detail = (
                "Blocked passthrough egress: provider-scoped credentials or "
                "markers cannot be sent to an unknown target without "
                "independent provider proof."
            )
        if detail is not None:
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=detail,
                url=url,
                credential_family=credential_family,
                target_family="generic",
                marker_families=marker_families,
            )

    @staticmethod
    def _expected_opencode_route_family(
        *,
        credential_family: Optional[str],
        expected_target_family: Optional[str],
    ) -> Optional[str]:
        expected = str(expected_target_family or "").strip().casefold()
        credential = str(credential_family or "").strip().casefold()
        if (
            expected == _OPENCODE_ZEN_TARGET_FAMILY
            or credential == _OPENCODE_ZEN_CREDENTIAL_FAMILY
        ):
            return _OPENCODE_ZEN_TARGET_FAMILY
        if (
            expected == _OPENCODE_GO_TARGET_FAMILY
            or credential == _OPENCODE_GO_CREDENTIAL_FAMILY
        ):
            return _OPENCODE_GO_TARGET_FAMILY
        return None

    @staticmethod
    def _explicit_opencode_expected_family(
        expected_target_family: Optional[str],
    ) -> Optional[str]:
        expected = str(expected_target_family or "").strip().casefold()
        if expected == _OPENCODE_ZEN_TARGET_FAMILY:
            return _OPENCODE_ZEN_TARGET_FAMILY
        if expected == _OPENCODE_GO_TARGET_FAMILY:
            return _OPENCODE_GO_TARGET_FAMILY
        return None

    @staticmethod
    def get_target_provider_family(url: Union[str, httpx.URL]) -> str:
        parsed_url = urlparse(str(url))
        hostname = (parsed_url.hostname or "").lower()

        if hostname == "api.anthropic.com" or hostname.endswith(".anthropic.com"):
            return "anthropic"
        if (
            hostname == "api.openai.com"
            or hostname.endswith(".openai.com")
            or hostname == "chatgpt.com"
            or hostname.endswith(".chatgpt.com")
        ):
            return "openai"
        if hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai"):
            return "openrouter"
        if hostname == "opencode.ai" or hostname.endswith(".opencode.ai"):
            path = (parsed_url.path or "").lower()
            normalized_path = path if path.endswith("/") else f"{path}/"
            if "/zen/go/" in normalized_path:
                return "opencode_go"
            return "opencode"
        if (
            hostname == "api.x.ai"
            or hostname.endswith(".x.ai")
            or hostname == "cli-chat-proxy.grok.com"
            or hostname.endswith(".grok.com")
        ):
            return "xai"
        if hostname in {"integrate.api.nvidia.com", "ai.api.nvidia.com"}:
            return "nvidia"
        # These canonical adapter targets have source-defined host contracts;
        # custom proxy domains remain generic and require independent proof.
        if hostname in {"api.cohere.com", "api.cohere.ai"}:
            return "cohere"
        if hostname == "api.kimi.com":
            return "kimi_code"
        if hostname == "token-plan.ap-southeast-1.maas.aliyuncs.com":
            return "alibaba_token_plan"
        target_path = (parsed_url.path or "").rstrip("/")
        if hostname == "api.z.ai" and (
            target_path == "/api/coding/paas/v4"
            or target_path.startswith("/api/coding/paas/v4/")
        ):
            return "zai_coding_plan"
        if hostname == "inference-api.nousresearch.com":
            return "nous"
        if (
            hostname == "agentn.global.api5.cursor.sh"
            and target_path == "/agent.v1.AgentService/Run"
        ):
            return "cursor_agent"
        if (
            hostname == "generativelanguage.googleapis.com"
            or hostname.endswith(".googleapis.com")
            or hostname.endswith(".google.com")
            or hostname.endswith(".googleusercontent.com")
        ):
            return "google"
        return "generic"

    @staticmethod
    def get_openai_target_family(url: Union[str, httpx.URL]) -> str:
        hostname = httpx.URL(url).host.casefold()
        if hostname == "chatgpt.com" or hostname.endswith(".chatgpt.com"):
            return "codex_oauth"
        return HttpPassThroughEndpointHelpers.get_target_provider_family(url)

    @staticmethod
    def get_credential_marker_families(
        headers: Optional[dict], url: Optional[Union[str, httpx.URL]] = None
    ) -> set[str]:
        normalized_headers = {
            str(key).lower(): value for key, value in dict(headers or {}).items()
        }
        marker_families: set[str] = set()

        if (
            "x-api-key" in normalized_headers
            or "anthropic-version" in normalized_headers
            or "anthropic-beta" in normalized_headers
            or "anthropic-dangerous-direct-browser-access" in normalized_headers
        ):
            marker_families.add("anthropic")

        originator = normalized_headers.get("originator")
        user_agent = normalized_headers.get("user-agent")
        if (
            "chatgpt-account-id" in normalized_headers
            or "session_id" in normalized_headers
            or "session-id" in normalized_headers
            or (
                isinstance(originator, str)
                and ("codex" in originator.lower() or "openai" in originator.lower())
            )
            or (
                isinstance(user_agent, str)
                and ("codex" in user_agent.lower() or "openai" in user_agent.lower())
            )
        ):
            marker_families.add("openai")

        if (
            "x-goog-api-key" in normalized_headers
            or "x-goog-api-client" in normalized_headers
            or "goog-api-client" in normalized_headers
        ):
            marker_families.add("google")

        if "x-xai-token-auth" in normalized_headers or any(
            header_name.startswith("x-grok-") for header_name in normalized_headers
        ):
            marker_families.add("xai")

        if url is not None:
            parsed_url = urlparse(str(url))
            query_params = httpx.QueryParams(parsed_url.query)
            if query_params.get("key"):
                marker_families.add("google")

        return marker_families

    @staticmethod
    def validate_outgoing_egress(
        *,
        url: Union[str, httpx.URL],
        headers: Optional[dict],
        credential_family: Optional[str] = None,
        expected_target_family: Optional[str] = None,
    ) -> None:
        normalized_credential_family = str(
            credential_family or ""
        ).strip().casefold()
        # The shared guard uses provider families; the OpenAI final-send
        # binding separately enforces native API-key versus managed OAuth.
        provider_expected_family = (
            "openai" if expected_target_family == "codex_oauth"
            else expected_target_family
        )
        xai_target_route_family = get_xai_target_route_family(url)
        opencode_target_route_family = (
            HttpPassThroughEndpointHelpers.get_opencode_target_route_family(url)
        )
        managed_xai_oauth_egress = (
            HttpPassThroughEndpointHelpers._is_managed_xai_oauth_egress(
                credential_family
            )
        )
        if managed_xai_oauth_egress:
            try:
                validate_xai_oauth_api_target(url)
            except ValueError as exc:
                HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                    detail=f"Blocked managed xAI OAuth egress: {exc}",
                    url=url,
                    credential_family=credential_family,
                    target_family=(
                        xai_target_route_family
                        or HttpPassThroughEndpointHelpers.get_target_provider_family(
                            url
                        )
                    ),
                )

        target_family = HttpPassThroughEndpointHelpers.get_target_provider_family(url)
        telemetry_target_family = (
            xai_target_route_family
            or opencode_target_route_family
            or target_family
        )
        exact_xai_expected_family = expected_target_family in {
            XAI_OAUTH_ROUTE_FAMILY,
            GROK_NATIVE_OAUTH_ROUTE_FAMILY,
        }
        exact_xai_credential_family = (
            HttpPassThroughEndpointHelpers._is_exact_xai_egress_credential_family(
                credential_family
            )
        )
        explicit_opencode_expected_family = (
            HttpPassThroughEndpointHelpers._explicit_opencode_expected_family(
                expected_target_family
            )
        )
        expected_opencode_route_family = (
            explicit_opencode_expected_family
            or HttpPassThroughEndpointHelpers._expected_opencode_route_family(
                credential_family=credential_family,
                expected_target_family=None,
            )
        )
        exact_opencode_expected_family = explicit_opencode_expected_family is not None
        exact_opencode_credential_family = (
            HttpPassThroughEndpointHelpers._is_exact_opencode_egress_family(
                credential_family
            )
        )
        if exact_xai_expected_family or exact_xai_credential_family:
            try:
                url_scheme = urlparse(str(url)).scheme.casefold()
            except ValueError:
                url_scheme = ""
            if url_scheme != "https":
                HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                    detail="Blocked exact xAI egress: HTTPS is required.",
                    url=url,
                    credential_family=credential_family,
                    target_family=telemetry_target_family,
                )
        if (
            expected_target_family is not None
            and (
                (
                    exact_xai_expected_family
                    and (
                        (
                            xai_target_route_family is not None
                            and xai_target_route_family != expected_target_family
                        )
                        or (
                            xai_target_route_family is None
                            and target_family != "generic"
                        )
                    )
                )
                or (
                    not exact_xai_expected_family
                    and not exact_opencode_expected_family
                    and target_family != "generic"
                    and target_family != provider_expected_family
                )
            )
        ):
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    f"Blocked passthrough egress: expected target family "
                    f"{expected_target_family}, got {telemetry_target_family}."
                ),
                url=url,
                credential_family=credential_family,
                target_family=telemetry_target_family,
            )

        # OC-010: Zen/Go egress must bind the exact Zen/Go route family, so
        # a Zen credential cannot reach a Go target. xAI resolution is
        # checked first and keeps its existing exact semantics. Unknown proxy
        # hosts remain generic here and are subject to the proof guard below.
        if expected_opencode_route_family is not None and (
            (
                opencode_target_route_family is not None
                and opencode_target_route_family != expected_opencode_route_family
            )
            or (
                opencode_target_route_family is None
                and target_family != "generic"
            )
        ):
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    "Blocked passthrough egress: OpenCode Zen and OpenCode Go "
                    "credentials and targets are distinct; expected "
                    f"{expected_target_family or credential_family}, "
                    f"got {opencode_target_route_family or target_family}."
                ),
                url=url,
                credential_family=credential_family,
                target_family=(
                    opencode_target_route_family
                    or HttpPassThroughEndpointHelpers.get_target_provider_family(url)
                ),
            )

        if normalized_credential_family == GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY and (
            xai_target_route_family == XAI_OAUTH_ROUTE_FAMILY
        ):
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    "Blocked native Grok OIDC egress: managed xAI OAuth "
                    "API target is not an allowed native target."
                ),
                url=url,
                credential_family=credential_family,
                target_family=telemetry_target_family,
            )

        credential_target_family = (
            "xai"
            if _is_xai_egress_credential_family(credential_family)
            else (
                "openai"
                if credential_family == "codex_oauth"
                else credential_family
            )
        )
        if (
            credential_target_family is not None
            and not exact_xai_credential_family
            and not exact_opencode_credential_family
            and target_family != "generic"
            and target_family != credential_target_family
        ):
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    f"Blocked passthrough egress: credential family "
                    f"{credential_family} cannot be sent to {target_family}."
                ),
                url=url,
                credential_family=credential_family,
                target_family=target_family,
            )

        marker_families = HttpPassThroughEndpointHelpers.get_credential_marker_families(
            headers=headers,
            url=url,
        )
        if target_family == "generic":
            # This returns only after generic proof and marker checks;
            # OpenAI-bound egress remains separately bound at final send.
            HttpPassThroughEndpointHelpers._validate_generic_target_egress(
                url=url,
                credential_family=credential_family,
                expected_target_family=expected_target_family,
                marker_families=marker_families,
            )
            return
        cross_provider_markers = {
            marker
            for marker in marker_families
            if marker != target_family
        }
        if cross_provider_markers:
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    "Blocked passthrough egress due to cross-provider credential/header "
                    f"markers: target={target_family}, "
                    f"markers={sorted(cross_provider_markers)}."
                ),
                url=url,
                credential_family=credential_family,
                target_family=target_family,
                marker_families=cross_provider_markers,
            )

    @staticmethod
    def validate_prepared_request_egress(
        *,
        prepared_request: httpx.Request,
        credential_family: Optional[str],
        expected_target_family: Optional[str],
    ) -> None:
        """Validate the exact URL and headers that httpx is about to send."""

        HttpPassThroughEndpointHelpers.validate_outgoing_egress(
            url=prepared_request.url,
            headers=prepared_request.headers,
            credential_family=credential_family,
            expected_target_family=expected_target_family,
        )

    @staticmethod
    def validate_openai_final_send_binding(
        *,
        prepared_request: httpx.Request,
        expected_url: Union[str, httpx.URL],
        custom_llm_provider: Optional[str],
        egress_credential_family: Optional[str],
        expected_target_family: Optional[str],
        expected_account_hash: Optional[str] = None,
        expected_lane_key: Optional[str] = None,
        selected_account_context: Optional[Mapping[str, Any]] = None,
        expected_model: Optional[str] = None,
        selected_openai_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Validate the immutable native/Codex OpenAI send contract."""

        if not HttpPassThroughEndpointHelpers._is_openai_bound_egress(
            custom_llm_provider=custom_llm_provider,
            egress_credential_family=egress_credential_family,
            expected_target_family=expected_target_family,
            url=expected_url,
        ):
            return

        expected_openai_url = httpx.URL(str(expected_url))
        if (
            prepared_request.url.scheme != expected_openai_url.scheme
            or prepared_request.url.host != expected_openai_url.host
            or prepared_request.url.port != expected_openai_url.port
            or prepared_request.url.raw_path != expected_openai_url.raw_path
            or prepared_request.url.query != expected_openai_url.query
            or prepared_request.url.fragment != expected_openai_url.fragment
        ):
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    "Blocked OpenAI egress: final-send target differs from "
                    "the server-selected target."
                ),
                url=prepared_request.url,
                credential_family=egress_credential_family,
                target_family=(
                    expected_target_family
                    or HttpPassThroughEndpointHelpers.get_target_provider_family(
                        expected_openai_url
                    )
                ),
            )

        actual_family = HttpPassThroughEndpointHelpers.get_openai_target_family(
            prepared_request.url
        )
        expected_family = str(expected_target_family or "").strip().casefold()
        credential_family = str(egress_credential_family or "").strip().casefold()
        provider = str(custom_llm_provider or "").strip().casefold()
        if provider == "" and credential_family == "openai":
            provider = "openai"
        compatible_family = (
            expected_family in {"openai", "codex_oauth"}
            and credential_family == expected_family
            and (
                actual_family == expected_family
                or (
                    actual_family == "generic"
                    and expected_family == "openai"
                    and provider == "openai"
                )
            )
        )
        if (
            not compatible_family
            or (
                actual_family in {"openai", "codex_oauth"}
                and prepared_request.url.scheme != "https"
            )
        ):
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail="Blocked OpenAI egress: target and credential families differ from the binding.",
                url=prepared_request.url,
                credential_family=egress_credential_family,
                target_family=actual_family,
            )

        selected_hash = None
        selected_lane = None
        if isinstance(selected_account_context, Mapping):
            raw_hash = selected_account_context.get("account_hash")
            raw_lane = selected_account_context.get("lane_key")
            selected_hash = str(raw_hash) if raw_hash not in (None, "") else None
            selected_lane = str(raw_lane) if raw_lane not in (None, "") else None
        if (
            expected_account_hash is not None
            and selected_hash != expected_account_hash
        ) or (
            expected_lane_key is not None and selected_lane != expected_lane_key
        ):
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    "Blocked OpenAI egress: selected account differs from "
                    "the server-selected account."
                ),
                url=expected_openai_url,
                credential_family=egress_credential_family,
                target_family=(
                    expected_target_family
                    or HttpPassThroughEndpointHelpers.get_target_provider_family(
                        expected_openai_url
                    )
                ),
            )

        if expected_model is not None:
            serialized_model = (
                HttpPassThroughEndpointHelpers._get_prepared_openai_model(
                    prepared_request
                )
            )
            if serialized_model != expected_model:
                HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                    detail=(
                        "Blocked OpenAI egress: serialized model differs from "
                        "the server-selected model."
                    ),
                    url=expected_openai_url,
                    credential_family=egress_credential_family,
                    target_family=(
                        expected_target_family
                        or HttpPassThroughEndpointHelpers.get_target_provider_family(
                            expected_openai_url
                        )
                    ),
                )

        HttpPassThroughEndpointHelpers.validate_openai_header_duplicates(
            prepared_request.headers.multi_items(), reject_prefixed=True
        )
        if selected_openai_headers is not None:
            prepared_headers = {
                str(name).casefold(): str(value)
                for name, value in prepared_request.headers.multi_items()
            }
            protected_names = set(_OPENAI_PROTECTED_PASSTHROUGH_HEADERS)
            protected_names.update(str(name).casefold() for name in selected_openai_headers)
            expected_headers = {
                str(name).casefold(): str(value)
                for name, value in selected_openai_headers.items()
            }
            for name in protected_names:
                if prepared_headers.get(name) != expected_headers.get(name):
                    HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                        detail=(
                            "Blocked OpenAI egress: final authentication "
                            "headers differ from the server-loaded binding."
                        ),
                        url=expected_openai_url,
                        credential_family=egress_credential_family,
                        target_family=(
                            expected_target_family
                            or HttpPassThroughEndpointHelpers.get_target_provider_family(
                                expected_openai_url
                            )
                        ),
                    )
            if egress_credential_family == "codex_oauth":
                valid_auth = (
                    prepared_headers.get("authorization", "").startswith("Bearer ")
                    and bool(prepared_headers.get("chatgpt-account-id"))
                    and not any(
                        prepared_headers.get(name)
                        for name in _OPENAI_MANAGED_FORBIDDEN_HEADERS
                    )
                )
            else:
                valid_auth = not any(
                    prepared_headers.get(name)
                    for name in _OPENAI_NATIVE_FORBIDDEN_HEADERS
                )
                if "authorization" in prepared_headers:
                    valid_auth = valid_auth and prepared_headers[
                        "authorization"
                    ].startswith("Bearer ")
            if not valid_auth:
                HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                    detail="Blocked OpenAI egress: credential header form differs from the binding.",
                    url=expected_openai_url,
                    credential_family=egress_credential_family,
                    target_family=expected_target_family,
                )

        validate_credential_family = egress_credential_family
        if validate_credential_family is None:
            validate_credential_family = (
                "codex_oauth" if selected_hash is not None else "openai"
            )
        HttpPassThroughEndpointHelpers.validate_prepared_request_egress(
            prepared_request=prepared_request,
            credential_family=validate_credential_family,
            expected_target_family=expected_target_family,
        )

    @staticmethod
    def _get_prepared_openai_model(
        prepared_request: httpx.Request,
    ) -> Optional[str]:
        """Read the concrete model from the exact serialized JSON body."""

        try:
            body = json.loads(prepared_request.content)
        except (TypeError, ValueError, UnicodeDecodeError):
            return None
        if not isinstance(body, Mapping):
            return None
        model = body.get("model")
        if not isinstance(model, str) or not model.strip():
            return None
        return model.strip()

    @staticmethod
    async def reject_managed_xai_redirect_response(
        *,
        response: httpx.Response,
        url: Union[str, httpx.URL],
        credential_family: Optional[str],
        expected_target_family: Optional[str],
        custom_llm_provider: Optional[str] = None,
    ) -> None:
        """Reject 3xx responses before any credential-bearing follow-up."""
        is_managed_xai = HttpPassThroughEndpointHelpers._is_managed_xai_oauth_egress(
            credential_family
        )
        is_openai_redirect = (
            not is_managed_xai
            and HttpPassThroughEndpointHelpers._is_openai_bound_egress(
                custom_llm_provider=custom_llm_provider,
                egress_credential_family=credential_family,
                expected_target_family=expected_target_family,
                url=url,
            )
            and 300 <= response.status_code < 400
            and response.status_code
            not in _OPENAI_ALLOWED_REDIRECT_STATUS_CODES
        )
        if not (
            is_managed_xai
            and 300 <= response.status_code < 400
        ):
            if not is_openai_redirect:
                return
            HttpPassThroughEndpointHelpers._raise_egress_guard_block(
                detail=(
                    "Blocked OpenAI redirect response before any follow-up "
                    "request."
                ),
                url=url,
                credential_family=credential_family,
                target_family=(
                    expected_target_family
                    or HttpPassThroughEndpointHelpers.get_target_provider_family(url)
                ),
            )
            return
        try:
            await wait_for("resource_cleanup", response.aclose())
        except Exception:  # noqa: BLE001
            verbose_proxy_logger.debug(
                "Failed to close rejected managed xAI redirect response",
                exc_info=True,
            )
        HttpPassThroughEndpointHelpers._raise_egress_guard_block(
            detail=(
                "Blocked managed xAI OAuth redirect response before "
                "follow-up request."
            ),
            url=url,
            credential_family=credential_family,
            target_family=(
                expected_target_family
                or HttpPassThroughEndpointHelpers.get_target_provider_family(url)
            ),
        )

    @staticmethod
    def get_masked_passthrough_headers(headers: Optional[dict]) -> dict:
        masked_headers = dict(headers or {})
        sensitive_header_names = {
            "authorization",
            "api-key",
            "x-api-key",
            "proxy-authorization",
            "x-goog-api-key",
            "cookie",
            "x-xai-token-auth",
            "x-litellm-api-key",
            "x-codex-turn-state",
            "x-pass-x-codex-turn-state",
        }
        for header_name, header_value in list(masked_headers.items()):
            if header_name.lower() not in sensitive_header_names:
                continue
            if isinstance(header_value, str) and header_value.lower().startswith(
                "bearer "
            ):
                masked_headers[header_name] = "Bearer ***"
            else:
                masked_headers[header_name] = "***"
        return masked_headers

    @staticmethod
    def _get_passthrough_request_url_path(request: Request) -> str:
        request_url = getattr(request, "url", "")
        return urlparse(str(request_url)).path

    @staticmethod
    def _is_openai_responses_client_auth_passthrough_request(
        request: Request,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
    ) -> bool:
        request_path = HttpPassThroughEndpointHelpers._get_passthrough_request_url_path(
            request
        )
        if (
            "/openai_passthrough/" not in request_path
            and "/openai/" not in request_path
        ):
            return False

        target_url = passthrough_logging_payload.get("url") or ""
        parsed_target = urlparse(str(target_url))
        target_path = parsed_target.path.rstrip("/")
        is_openai_target = bool(
            parsed_target.hostname
            and (
                "api.openai.com" in parsed_target.hostname
                or "openai.azure.com" in parsed_target.hostname
                or "chatgpt.com" in parsed_target.hostname
            )
        )
        if not is_openai_target:
            return False

        is_responses_route = (
            target_path == "/v1/responses"
            or target_path.startswith("/v1/responses/")
            or target_path == "/backend-api/codex/responses"
            or target_path.startswith("/backend-api/codex/responses/")
            or target_path == "/responses"
            or target_path.startswith("/responses/")
        )
        if not is_responses_route:
            return False

        headers = _safe_get_request_headers(request)
        return bool(
            headers.get("authorization")
            or headers.get("Authorization")
            or headers.get("api-key")
            or headers.get("Api-Key")
        )

    @staticmethod
    def _get_safe_passthrough_user_api_key_hash(
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
    ) -> Optional[str]:
        if HttpPassThroughEndpointHelpers._is_openai_responses_client_auth_passthrough_request(
            request=request,
            passthrough_logging_payload=passthrough_logging_payload,
        ):
            headers = _safe_get_request_headers(request)
            auth_header = headers.get("authorization") or headers.get("Authorization")
            if isinstance(auth_header, str) and auth_header.lower().startswith(
                "bearer "
            ):
                return hash_token(auth_header[len("Bearer ") :])

            api_key_header = headers.get("api-key") or headers.get("Api-Key")
            if isinstance(api_key_header, str) and api_key_header:
                return hash_token(api_key_header)

        return user_api_key_dict.api_key

    @staticmethod
    def _prompt_cache_auth_unverified(request: Request) -> bool:
        state = getattr(request, "state", None)
        return getattr(state, "aawm_prompt_cache_auth_unverified", False) is True

    @staticmethod
    def _verified_passthrough_principal(
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> Optional[dict]:
        """Hash ``check_api_key`` produced for an ``sk-`` key or a JWT.

        A 64-hex shape is not that provenance. The unverified pass-through
        flag omits the projection even when the bearer hashes. Callback
        kwargs keep this projection instead of the auth object.
        ``_authenticated_principal`` reads ``token`` here and ignores metadata.
        """

        if HttpPassThroughEndpointHelpers._prompt_cache_auth_unverified(request):
            return None
        server_hashed = getattr(
            user_api_key_dict, "_aawm_server_hashed_credential", False
        )
        if server_hashed is not True:
            return None
        token = getattr(user_api_key_dict, "token", None)
        api_key = getattr(user_api_key_dict, "api_key", None)
        if not isinstance(token, str) or token == "" or token != api_key:
            return None
        if token.startswith("sk-") or token.lower().startswith("bearer "):
            return None
        if token.startswith("hashed-jwt-"):
            digest = token[len("hashed-jwt-") :]
        else:
            digest = token
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            return None
        return {
            "token": token,
            "api_key": token,
            "api_key_hash": token,
            "user_api_key_hash": token,
        }

    @staticmethod
    def get_response_headers(
        headers: httpx.Headers,
        litellm_call_id: Optional[str] = None,
        custom_headers: Optional[dict] = None,
    ) -> dict:
        excluded_headers = {"transfer-encoding", "content-encoding"}

        return_headers = {
            key: value
            for key, value in headers.items()
            if key.lower() not in excluded_headers
        }
        if litellm_call_id:
            return_headers["x-litellm-call-id"] = litellm_call_id
        if custom_headers:
            return_headers.update(custom_headers)

        return return_headers

    @staticmethod
    def merge_response_headers(
        response_headers: dict,
        overrides: Mapping[str, str],
    ) -> dict:
        merged_headers = dict(response_headers)
        for name, value in overrides.items():
            normalized_name = name.casefold()
            for existing_name in list(merged_headers):
                if existing_name.casefold() == normalized_name:
                    del merged_headers[existing_name]
            merged_headers[name] = value
        return merged_headers

    @staticmethod
    def get_endpoint_type(url: str) -> EndpointType:
        parsed_url = urlparse(url)
        hostname = parsed_url.hostname or ""
        path = parsed_url.path or ""
        if (hostname == "opencode.ai" or hostname.endswith(".opencode.ai")) and (
            path.endswith("/messages") or "/messages/" in path
        ):
            return EndpointType.ANTHROPIC
        if (
            ("generateContent") in url
            or ("streamGenerateContent") in url
            or ("rawPredict") in url
            or ("streamRawPredict") in url
        ):
            return EndpointType.VERTEX_AI
        elif parsed_url.hostname == "api.anthropic.com":
            return EndpointType.ANTHROPIC
        elif (
            parsed_url.hostname == "api.openai.com"
            or parsed_url.hostname == "openai.azure.com"
            or parsed_url.hostname == "chatgpt.com"
            or parsed_url.hostname == "openrouter.ai"
            or (parsed_url.hostname and parsed_url.hostname.endswith(".openrouter.ai"))
            or hostname == "opencode.ai"
            or hostname.endswith(".opencode.ai")
            or parsed_url.hostname == "api.x.ai"
            or parsed_url.hostname == "cli-chat-proxy.grok.com"
            or (parsed_url.hostname and "openai.com" in parsed_url.hostname)
        ):
            return EndpointType.OPENAI
        return EndpointType.GENERIC

    @staticmethod
    async def _make_non_streaming_http_request(
        request: Request,
        async_client: httpx.AsyncClient,
        url: str,
        headers: dict,
        requested_query_params: Optional[dict] = None,
        custom_body: Optional[dict] = None,
        follow_redirects: Optional[bool] = None,
        validate_request_fn: Optional[Callable[[httpx.Request], None]] = None,
        send_request_fn: Optional[
            Callable[[httpx.Request, bool], Awaitable[httpx.Response]]
        ] = None,
    ) -> httpx.Response:
        """
        Make a non-streaming HTTP request

        If request is GET, don't include a JSON body
        """
        if request.method == "GET":
            if send_request_fn is not None:
                req = async_client.build_request(
                    method=request.method,
                    url=url,
                    headers=headers,
                    params=requested_query_params,
                )
                response = await send_request_fn(req, False)
            else:
                if validate_request_fn is not None:
                    req = async_client.build_request(
                        method=request.method,
                        url=url,
                        headers=headers,
                        params=requested_query_params,
                    )
                    validate_request_fn(req)
                    send_kwargs: dict[str, Any] = {"stream": False}
                    if follow_redirects is not None:
                        send_kwargs["follow_redirects"] = follow_redirects
                    response = await wait_for(
                        "upstream_response", async_client.send(req, **send_kwargs)
                    )
                else:
                    request_kwargs: dict[str, Any] = {
                        "method": request.method,
                        "url": url,
                        "headers": headers,
                        "params": requested_query_params,
                    }
                    if follow_redirects is not None:
                        request_kwargs["follow_redirects"] = follow_redirects
                    response = await wait_for(
                        "upstream_response", async_client.request(**request_kwargs)
                    )
        else:
            json_headers, _removed_content_type = _headers_for_json_passthrough_egress(
                headers
            )
            if send_request_fn is not None:
                req = async_client.build_request(
                    method=request.method,
                    url=url,
                    headers=json_headers,
                    params=requested_query_params,
                    json=custom_body,
                )
                response = await send_request_fn(req, False)
            else:
                if validate_request_fn is not None:
                    req = async_client.build_request(
                        method=request.method,
                        url=url,
                        headers=json_headers,
                        params=requested_query_params,
                        json=custom_body,
                    )
                    validate_request_fn(req)
                    send_kwargs = {"stream": False}
                    if follow_redirects is not None:
                        send_kwargs["follow_redirects"] = follow_redirects
                    response = await wait_for(
                        "upstream_response", async_client.send(req, **send_kwargs)
                    )
                else:
                    request_kwargs = {
                        "method": request.method,
                        "url": url,
                        "headers": json_headers,
                        "params": requested_query_params,
                        "json": custom_body,
                    }
                    if follow_redirects is not None:
                        request_kwargs["follow_redirects"] = follow_redirects
                    response = await wait_for(
                        "upstream_response", async_client.request(**request_kwargs)
                    )
        return response

    @staticmethod
    def _note_pc16_provider_send(logging_obj: Any, prepared_request: Any) -> None:
        """Stamp bounded send evidence. Never changes the logging envelope."""

        try:
            from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
                note_pc16_provider_send,
            )

            note_pc16_provider_send(logging_obj, prepared_request)
        except Exception:  # noqa: BLE001 - send evidence must not break the provider call
            return

    @staticmethod
    async def non_streaming_http_request_handler(  # noqa: PLR0915
        request: Request,
        async_client: httpx.AsyncClient,
        url: httpx.URL,
        headers: dict,
        requested_query_params: Optional[dict] = None,
        _parsed_body: Optional[dict] = None,
        raw_body: Optional[bytes] = None,
        prefer_stream_for_unknown_content: bool = False,
        follow_redirects: Optional[bool] = None,
        validate_request_fn: Optional[Callable[[httpx.Request], None]] = None,
        send_request_fn: Optional[
            Callable[[httpx.Request, bool], Awaitable[httpx.Response]]
        ] = None,
        logging_obj: Any = None,
    ) -> httpx.Response:
        """
        Handle non-streaming HTTP requests

        Handles special cases when GET requests, multipart/form-data requests, and generic httpx requests.

        When prefer_stream_for_unknown_content is True (RR-056 #6), non-GET requests
        are issued with stream=True so the caller can inspect content-type before
        buffering the body (enables SSE handoff without full-body buffer).
        """
        request_kwargs = await _build_passthrough_transport_kwargs(
            request=request,
            headers=headers,
            raw_body=raw_body,
            json_egress_body=_parsed_body,
        )
        request_kwargs.update(url=url, params=requested_query_params)
        send_stream = request.method != "GET" and prefer_stream_for_unknown_content
        if (
            send_request_fn is not None
            or validate_request_fn is not None
            or send_stream
        ):
            req = async_client.build_request(**request_kwargs)
            if validate_request_fn is not None:
                validate_request_fn(req)
            if send_request_fn is not None:
                HttpPassThroughEndpointHelpers._note_pc16_provider_send(
                    logging_obj, req
                )
                return await send_request_fn(req, send_stream)
            send_kwargs: dict[str, Any] = {"stream": send_stream}
            if follow_redirects is not None:
                send_kwargs["follow_redirects"] = follow_redirects
            HttpPassThroughEndpointHelpers._note_pc16_provider_send(
                logging_obj, req
            )
            return await wait_for(
                "upstream_response", async_client.send(req, **send_kwargs)
            )
        if follow_redirects is not None:
            request_kwargs["follow_redirects"] = follow_redirects
        return await wait_for(
            "upstream_response", async_client.request(**request_kwargs)
        )

    @staticmethod
    def is_multipart(request: Request) -> bool:
        """Check if the request is a multipart/form-data request"""
        return "multipart/form-data" in request.headers.get("content-type", "")

    @staticmethod
    async def _build_multipart_transport_kwargs(
        request: Request,
    ) -> Dict[str, Any]:
        """Build HTTPX arguments for an actual multipart/form-data request."""
        form_data = await request.form()
        files = {}
        form_data_dict = {}
        for field_name, field_value in form_data.items():
            if isinstance(field_value, (StarletteUploadFile, UploadFile)):
                files[field_name] = (
                    await HttpPassThroughEndpointHelpers._build_request_files_from_upload_file(
                        upload_file=field_value
                    )
                )
            else:
                form_data_dict[field_name] = field_value
        return {"files": files, "data": form_data_dict}

    @staticmethod
    async def _build_request_files_from_upload_file(
        upload_file: Union[UploadFile, StarletteUploadFile],
    ) -> Tuple[Optional[str], bytes, Optional[str]]:
        """Build a request files dict from an UploadFile object"""
        file_content = await upload_file.read()
        return (upload_file.filename, file_content, upload_file.content_type)

    @staticmethod
    async def make_multipart_http_request(
        request: Request,
        async_client: httpx.AsyncClient,
        url: httpx.URL,
        headers: dict,
        requested_query_params: Optional[dict] = None,
        prefer_stream_for_unknown_content: bool = False,
        follow_redirects: Optional[bool] = None,
        validate_request_fn: Optional[Callable[[httpx.Request], None]] = None,
        send_request_fn: Optional[
            Callable[[httpx.Request, bool], Awaitable[httpx.Response]]
        ] = None,
    ) -> httpx.Response:
        """Process multipart/form-data requests, handling both files and form fields.

        When prefer_stream_for_unknown_content is True (RR-056 #6), the upstream
        request uses stream=True so callers can inspect content-type before full
        body buffering (same contract as the JSON non-stream path).
        """
        transport_kwargs = (
            await HttpPassThroughEndpointHelpers._build_multipart_transport_kwargs(request)
        )
        files = transport_kwargs["files"]
        form_data_dict = transport_kwargs["data"]
        headers_copy = _headers_for_multipart_passthrough_egress(headers)

        if send_request_fn is not None:
            req = async_client.build_request(
                method=request.method,
                url=url,
                headers=headers_copy,
                params=requested_query_params,
                files=files,
                data=form_data_dict,
            )
            if validate_request_fn is not None:
                validate_request_fn(req)
            return await send_request_fn(
                req,
                prefer_stream_for_unknown_content,
            )
        if prefer_stream_for_unknown_content:
            req = async_client.build_request(
                method=request.method,
                url=url,
                headers=headers_copy,
                params=requested_query_params,
                files=files,
                data=form_data_dict,
            )
            if validate_request_fn is not None:
                validate_request_fn(req)
            send_kwargs: dict[str, Any] = {"stream": True}
            if follow_redirects is not None:
                send_kwargs["follow_redirects"] = follow_redirects
            return await wait_for(
                "upstream_response", async_client.send(req, **send_kwargs)
            )

        if validate_request_fn is not None:
            req = async_client.build_request(
                method=request.method,
                url=url,
                headers=headers_copy,
                params=requested_query_params,
                files=files,
                data=form_data_dict,
            )
            validate_request_fn(req)
            send_kwargs = {"stream": False}
            if follow_redirects is not None:
                send_kwargs["follow_redirects"] = follow_redirects
            response = await wait_for(
                "upstream_response", async_client.send(req, **send_kwargs)
            )
        else:
            request_kwargs: dict[str, Any] = {
                "method": request.method,
                "url": url,
                "headers": headers_copy,
                "params": requested_query_params,
                "files": files,
                "data": form_data_dict,
            }
            if follow_redirects is not None:
                request_kwargs["follow_redirects"] = follow_redirects
            response = await wait_for(
                "upstream_response", async_client.request(**request_kwargs)
            )
        return response

    @staticmethod
    def _init_kwargs_for_pass_through_endpoint(
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
        logging_obj: LiteLLMLoggingObj,
        _parsed_body: Optional[dict] = None,
        transport_body_absent: bool = False,
        litellm_call_id: Optional[str] = None,
        compiled_wire_body: Any = None,
    ) -> dict:
        """
        Filter out litellm params from the request body
        """
        has_transport_body = (
            isinstance(_parsed_body, dict) and not transport_body_absent
        )
        _parsed_body = _parsed_body if _parsed_body is not None else {}
        compiled_wire_body = compiled_wire_body or get_bound_openai_responses_wire_body(
            request,
            _parsed_body,
        )
        compiled_provider_body = getattr(compiled_wire_body, "body", None)
        if not isinstance(compiled_provider_body, dict):
            compiled_provider_body = None
        # all_litellm_params / get_end_user_id_from_request_body: module-scope (RR-056 #8).
        working_body, _provider_body = _detach_passthrough_body_for_kwargs(_parsed_body)

        request_headers = HttpPassThroughEndpointHelpers.get_masked_passthrough_headers(
            dict(request.headers) if request.headers is not None else None
        )
        resolved_end_user_id = (
            get_end_user_id_from_request_body(
                request_body=dict(_parsed_body),
                request_headers=request_headers,
            )
            or user_api_key_dict.end_user_id
        )
        safe_user_api_key_hash = (
            HttpPassThroughEndpointHelpers._get_safe_passthrough_user_api_key_hash(
                request=request,
                user_api_key_dict=user_api_key_dict,
                passthrough_logging_payload=passthrough_logging_payload,
            )
        )

        litellm_params_in_body = {}
        for k in all_litellm_params:
            if k in working_body:
                if k == "litellm_logging_obj":
                    # Logging owns this object on its operational carrier; do
                    # not expose it through callback-visible litellm params.
                    working_body.pop(k, None)
                    continue
                litellm_params_in_body[k] = working_body.pop(k, None)

        _metadata = dict(
            StandardLoggingUserAPIKeyMetadata(
                user_api_key_hash=safe_user_api_key_hash,
                user_api_key_alias=user_api_key_dict.key_alias,
                user_api_key_user_email=user_api_key_dict.user_email,
                user_api_key_user_id=user_api_key_dict.user_id,
                user_api_key_team_id=user_api_key_dict.team_id,
                user_api_key_org_id=user_api_key_dict.org_id,
                user_api_key_project_id=user_api_key_dict.project_id,
                user_api_key_team_alias=user_api_key_dict.team_alias,
                user_api_key_end_user_id=resolved_end_user_id,
                user_api_key_request_route=user_api_key_dict.request_route,
                user_api_key_spend=user_api_key_dict.spend,
                user_api_key_max_budget=user_api_key_dict.max_budget,
                user_api_key_budget_reset_at=(
                    user_api_key_dict.budget_reset_at.isoformat()
                    if user_api_key_dict.budget_reset_at
                    else None
                ),
                user_api_key_auth_metadata=user_api_key_dict.metadata,
            )
        )

        _metadata["user_api_key"] = safe_user_api_key_hash

        litellm_metadata = litellm_params_in_body.pop("litellm_metadata", None)
        metadata = litellm_params_in_body.pop("metadata", None)
        if litellm_metadata:
            _metadata.update(litellm_metadata)
        if metadata:
            _metadata.update(metadata)
        _metadata.pop(_AAWM_OPENAI_RAW_RETRY_EVENT_METADATA_KEY, None)
        _metadata.pop(
            _AAWM_VALIDATED_XAI_OAUTH_SERVER_ACCOUNT_METADATA_KEY,
            None,
        )
        _metadata.pop("aawm_openai_final_send_binding", None)
        if resolved_end_user_id:
            _metadata["user_api_key_end_user_id"] = resolved_end_user_id
        # Caller metadata is merged above and must not replace the principal
        # this process already authenticated. A copied hash is not that token.
        _metadata["user_api_key_hash"] = safe_user_api_key_hash
        _metadata["user_api_key"] = safe_user_api_key_hash
        # Callbacks and durable history receive the hash, not the auth object.
        # A caller-supplied copy must not put the key, token, or user record back.
        _metadata.pop("user_api_key_dict", None)
        _metadata.pop("token", None)
        _metadata.pop("api_key", None)
        if not isinstance(_metadata.get("user"), str):
            _metadata.pop("user", None)
        litellm_params_in_body.pop("user_api_key_dict", None)
        principal = HttpPassThroughEndpointHelpers._verified_passthrough_principal(
            request,
            user_api_key_dict,
        )

        _metadata = _update_metadata_with_tags_in_header(
            request=request,
            metadata=_metadata,
        )

        litellm_params = {
            **litellm_params_in_body,  # type: ignore
            "metadata": _metadata,
            "proxy_server_request": {
                "url": str(request.url),
                "method": request.method,
                "body": (
                    compiled_provider_body
                    if compiled_provider_body is not None
                    else (
                        _shallow_copy_request_dict(working_body)
                        if has_transport_body
                        else None
                    )
                ),
                "headers": request_headers,
            },
        }
        litellm_params.pop("user_api_key_dict", None)
        kwargs = {
            "litellm_params": litellm_params,
            "call_type": "pass_through_endpoint",
            "litellm_call_id": litellm_call_id,
            "passthrough_logging_payload": passthrough_logging_payload,
        }
        if principal is not None:
            kwargs["user_api_key_dict"] = principal
            litellm_params["user_api_key_dict"] = principal

        logging_obj.model_call_details[
            "passthrough_logging_payload"
        ] = passthrough_logging_payload

        return kwargs

    @staticmethod
    def _merge_passthrough_logging_metadata(
        parsed_body: dict,
        passthrough_logging_metadata: Optional[dict[str, Any]],
    ) -> dict:
        if not passthrough_logging_metadata:
            return parsed_body

        updated_body = dict(parsed_body)
        existing_metadata = updated_body.get("litellm_metadata")
        metadata = (
            dict(existing_metadata) if isinstance(existing_metadata, dict) else {}
        )

        existing_tags = metadata.get("tags")
        merged_tags = list(existing_tags) if isinstance(existing_tags, list) else []
        incoming_tags = passthrough_logging_metadata.get("tags")
        if isinstance(incoming_tags, list):
            for tag in incoming_tags:
                if isinstance(tag, str) and tag not in merged_tags:
                    merged_tags.append(tag)

        for key, value in passthrough_logging_metadata.items():
            if key == "tags":
                continue
            metadata[key] = value

        if merged_tags:
            metadata["tags"] = merged_tags
        updated_body["litellm_metadata"] = metadata
        return updated_body

    @staticmethod
    def construct_target_url_with_subpath(
        base_target: str, subpath: str, include_subpath: Optional[bool]
    ) -> str:
        """
        Helper function to construct the full target URL with subpath handling.

        Args:
            base_target: The base target URL
            subpath: The captured subpath from the request
            include_subpath: Whether to include the subpath in the target URL

        Returns:
            The constructed full target URL
        """
        if not include_subpath:
            return base_target

        if not subpath:
            return base_target

        # Ensure base_target ends with / and subpath doesn't start with /
        if not base_target.endswith("/"):
            base_target = base_target + "/"
        if subpath.startswith("/"):
            subpath = subpath[1:]

        return base_target + subpath

    @staticmethod
    def _update_stream_param_based_on_request_body(
        parsed_body: dict,
        stream: Optional[bool] = None,
    ) -> Optional[bool]:
        """
        If stream is provided in the request body, use it.
        Otherwise, use the stream parameter passed to the `pass_through_request` function
        """
        if "stream" in parsed_body:
            return parsed_body.get("stream", stream)
        return stream


def _session_affinity_mod():
    """Lazy session_affinity import (safe under module rebinding)."""
    import sys

    mod = sys.modules.get(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity"
    )
    if mod is not None:
        return mod
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as mod,
    )
    return mod


def _openai_binding_fingerprint(value: Any) -> Optional[str]:
    """Return a short non-secret fingerprint for final-send observations."""

    if value in (None, ""):
        return None
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def _current_candidate_context(request: Request) -> dict[str, Any]:
    state = getattr(request, "state", None)
    context = getattr(state, "aawm_openai_candidate_context", None)
    return dict(context) if isinstance(context, Mapping) else {}


def _current_openai_account_context(request: Request) -> dict[str, Any]:
    state = getattr(request, "state", None)
    context = getattr(
        state,
        "aawm_codex_oauth_selected_account",
        None,
    )
    return dict(context) if isinstance(context, Mapping) else {}


_selected_openai_model_cache_attr = (
    "_aawm_openai_selected_server_model"
)


def _resolve_immutable_openai_model(
    request: Request,
    *,
    selected_openai_headers: Optional[Mapping[str, str]],
    prepared_request: Optional[httpx.Request] = None,
) -> Optional[str]:
    """Resolve once from server state, then compare the exact wire model."""

    state = getattr(request, "state", None)
    if prepared_request is not None:
        wire_model = (
            HttpPassThroughEndpointHelpers._get_prepared_openai_model(
                prepared_request
            )
        )
        if state is not None and wire_model is not None:
            setattr(state, _selected_openai_model_cache_attr, wire_model)
        return wire_model
    if not selected_openai_headers:
        return None
    for context in (
        _current_openai_account_context(request),
        _current_candidate_context(request),
    ):
        model = context.get("model")
        if isinstance(model, str) and model.strip():
            model = model.strip()
            if state is not None:
                setattr(state, _selected_openai_model_cache_attr, model)
            return model
    return None


def _build_immutable_openai_binding(
    *,
    target_url: httpx.URL,
    custom_llm_provider: Optional[str],
    egress_credential_family: Optional[str],
    expected_target_family: Optional[str],
    selected_openai_headers: Optional[Mapping[str, str]],
    request: Request,
    request_body: Optional[Mapping[str, Any]] = None,
) -> _OpenAIEgressBinding:
    target_family = HttpPassThroughEndpointHelpers.get_openai_target_family(
        target_url
    )
    resolved_credential_family = (
        str(egress_credential_family)
        if egress_credential_family is not None
        else None
    )
    if expected_target_family is not None:
        resolved_target_family = str(expected_target_family)
    elif target_family in {"openai", "codex_oauth"}:
        resolved_target_family = target_family
    else:
        resolved_target_family = str(
            resolved_credential_family or target_family or "openai"
        )
    managed = resolved_target_family == "codex_oauth"
    account_context = _current_openai_account_context(request) if managed else {}
    account_hash = account_context.get("account_hash")
    lane_key = account_context.get("lane_key")
    candidate_context = _current_candidate_context(request)
    responses = str(target_url.path or "").rstrip("/").endswith("/responses")
    candidate_route_family = str(candidate_context.get("route_family") or "")
    if managed:
        route_family = (
            candidate_route_family
            if candidate_route_family
            else ("codex_responses" if responses else "codex_oauth")
        )
    else:
        route_family = (
            candidate_route_family
            if candidate_route_family
            else ("openai_responses" if responses else "openai")
        )
    endpoint_contract = (
        "codex_responses"
        if route_family == "codex_responses"
        else "openai_responses"
        if responses
        else "passthrough"
    )
    selected_model = account_context.get("model") or candidate_context.get("model")
    if selected_model in (None, "") and isinstance(request_body, Mapping):
        selected_model = request_body.get("model")
    expected_model = (
        selected_model.strip()
        if isinstance(selected_model, str) and selected_model.strip()
        else None
    )
    return _OpenAIEgressBinding(
        custom_llm_provider=(
            str(custom_llm_provider) if custom_llm_provider is not None else None
        ),
        egress_credential_family=resolved_credential_family,
        route_family=route_family,
        expected_target_family=resolved_target_family,
        target_url=str(target_url),
        selected_openai_headers=tuple(
            (str(name), str(value))
            for name, value in (selected_openai_headers or {}).items()
        ),
        expected_account_hash=(
            str(account_hash) if account_hash not in (None, "") else None
        ),
        expected_lane_key=str(lane_key) if lane_key not in (None, "") else None,
        expected_model=expected_model,
        account_label=(
            str(account_context["account_label"])
            if account_context.get("account_label") else None
        ),
        credential_affinity=(
            str(account_context["credential_affinity"])
            if account_context.get("credential_affinity") else None
        ),
        endpoint_contract=endpoint_contract,
        state_format=endpoint_contract if responses else route_family,
    )


async def _apply_managed_codex_turn_state(
    *,
    request: Request,
    headers: dict[str, str],
    immutable_openai_binding: _OpenAIEgressBinding,
    scope: CodexTurnScope | None,
) -> tuple[bool, bool]:
    """Restore the client's same-turn ``x-codex-turn-state`` replay.

    Managed OAuth drops every inbound header. Stock Codex replays the exact
    value the provider issued for this turn to keep the provider's same-turn
    affinity. The value is re-added only when it was issued to this caller on
    this account, so an absent header stays absent and any stale, unknown, or
    other-account value is left stripped. Client-supplied ``x-pass-`` and
    direct state never reaches the upstream request.

    ``scope`` is the route's resolved turn scope. A ``None`` scope means no
    authenticated caller, no turn metadata, or no resolvable session, and
    the replay fails closed.

    Returns ``(received, verified)`` stage facts for the prompt-cache
    diagnostic.  Receipt and verification are separate: an absent header is
    never verified, and a present but unverified header is received only.
    """

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_turn_state import (
        CODEX_TURN_STATE_HEADER,
        is_verified_codex_turn_state,
        request_codex_turn_state_header,
    )

    request_headers = _safe_get_request_headers(request)
    turn_state = request_codex_turn_state_header(request_headers)
    if turn_state is None or scope is None:
        return (turn_state is not None, False)
    verified = await is_verified_codex_turn_state(
        scope=scope,
        account_hash=immutable_openai_binding.expected_account_hash or "",
        lane_key=immutable_openai_binding.expected_lane_key or "",
        turn_state=turn_state,
    )
    if verified:
        headers[CODEX_TURN_STATE_HEADER] = turn_state
    return (True, verified is True)


def _strip_managed_codex_turn_state(headers: dict[str, str]) -> None:
    """Remove direct or materialized ``x-pass-`` state before managed egress."""

    for name in list(headers):
        if str(name).casefold() == CODEX_TURN_STATE_HEADER:
            del headers[name]


async def _record_managed_codex_turn_state(
    *,
    turn_state: str,
    immutable_openai_binding: _OpenAIEgressBinding | None,
    scope: CodexTurnScope | None,
) -> None:
    """Record the provider-issued turn state for the account that sent it.

    The account comes from the immutable binding captured at this send, so
    a later reselection cannot relabel an earlier response. Codex keeps the
    first value it receives, so each issued value is recorded under its own
    key and never overwritten. ``turn_state`` is the exact value from the
    selected response's headers.
    """

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_turn_state import (
        record_codex_turn_state,
    )

    if immutable_openai_binding is None or scope is None:
        return
    if not turn_state:
        return
    try:
        await record_codex_turn_state(
            scope=scope,
            account_hash=immutable_openai_binding.expected_account_hash or "",
            lane_key=immutable_openai_binding.expected_lane_key or "",
            turn_state=turn_state,
        )
    except Exception:  # noqa: BLE001
        verbose_proxy_logger.debug(
            "Failed to record managed Codex turn state",
            exc_info=True,
        )


def _codex_turn_state_response_start_callback(
    *,
    immutable_openai_binding: _OpenAIEgressBinding | None,
    scope: CodexTurnScope | None,
) -> Callable[[list[tuple[bytes, bytes]]], Awaitable[None]]:
    """Record the issued turn state at the selected response's header send.

    Registered on the native Responses wire trace and invoked immediately
    before the actual ``http.response.start`` is sent, so the marker is
    durable before the client can observe the header and start the next
    same-turn request. The value comes from the exact raw headers being sent,
    and the account from the send's immutable binding.
    """

    async def _record_on_response_start(raw_headers: list[tuple[bytes, bytes]]) -> None:
        turn_state = next(
            (
                value.decode("latin-1")
                for name, value in raw_headers
                if name.decode("latin-1").casefold() == CODEX_TURN_STATE_HEADER
            ),
            None,
        )
        if not turn_state:
            return
        await _record_managed_codex_turn_state(
            turn_state=turn_state,
            immutable_openai_binding=immutable_openai_binding,
            scope=scope,
        )

    return _record_on_response_start


def _resolve_immutable_openai_credential_family(
    *,
    egress_credential_family: Optional[str],
    expected_target_family: Optional[str],
    selected_openai_headers: Optional[Mapping[str, str]],
    target_url: Union[str, httpx.URL],
    custom_llm_provider: Optional[str] = None,
) -> Optional[str]:
    """Resolve native API-key versus managed Codex OAuth from the target URL."""

    if egress_credential_family is not None:
        return egress_credential_family
    target_family = HttpPassThroughEndpointHelpers.get_openai_target_family(
        target_url
    )
    if expected_target_family in {"openai", "codex_oauth"}:
        return expected_target_family
    if selected_openai_headers:
        return "codex_oauth"
    provider = str(custom_llm_provider or "").strip().casefold()
    if provider == "openai" or target_family == "openai":
        return "openai"
    return target_family if target_family else None


def _selected_openai_model(
    request: Request,
    *,
    selected_openai_headers: Optional[Mapping[str, str]],
) -> Optional[str]:
    if not selected_openai_headers:
        return None
    for context in (
        _current_openai_account_context(request),
        _current_candidate_context(request),
    ):
        model = context.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    return None


def _build_immutable_openai_owner_attributes(
    request: Request,
    *,
    model: str,
    egress_credential_family: Optional[str],
    expected_target_family: Optional[str],
    openai_binding: Optional[_OpenAIEgressBinding] = None,
) -> dict[str, Any]:
    """Derive final-send ownership only from the server-selected binding."""

    if openai_binding is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "Blocked OpenAI egress: ownership requires the immutable "
                "server-selected binding."
            ),
        )
    account_context = openai_binding.account_context
    return _session_affinity_mod().build_session_owner_attributes(
        provider="openai",
        model=openai_binding.expected_model or model,
        route_family=openai_binding.route_family,
        account_label=account_context.get("account_label"),
        account_hash=account_context.get("account_hash"),
        account_lane=account_context.get("lane_key"),
        endpoint_contract=openai_binding.endpoint_contract,
        state_format=openai_binding.state_format,
        ingress="pass_through_request",
        requested_model=openai_binding.expected_model or model,
        credential_affinity=account_context.get("credential_affinity"),
    )


def _validate_immutable_openai_binding(
    prepared_request: httpx.Request,
    *,
    request: Request,
    expected_url: Optional[httpx.URL],
    custom_llm_provider: Optional[str],
    egress_credential_family: Optional[str],
    expected_target_family: Optional[str],
    selected_openai_headers: Optional[Mapping[str, str]],
    openai_bound_egress: bool,
    openai_binding: Optional[_OpenAIEgressBinding] = None,
) -> tuple[Optional[str], dict[str, Any], Optional[str], bool]:
    if not openai_bound_egress:
        return (
            None,
            {},
            None,
            False,
        )
    if openai_binding is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "Blocked OpenAI egress: final-send validation requires the "
                "immutable server-selected binding."
            ),
        )
    current_context = _current_openai_account_context(request)
    expected_model = openai_binding.expected_model
    serialized_model = (
        HttpPassThroughEndpointHelpers._get_prepared_openai_model(
            prepared_request
        )
    )
    strict_owner_enabled = bool(
        expected_model
        and (
            openai_binding.egress_credential_family == "codex_oauth"
            and openai_binding.expected_target_family == "codex_oauth"
        )
    )
    if (
        openai_binding.egress_credential_family == "codex_oauth"
        and openai_binding.expected_account_hash
        and (
            not openai_binding.expected_lane_key
            or any(
                (
                    str(current_context.get(key))
                    if current_context.get(key)
                    else None
                )
                != value
                for key, value in openai_binding.account_context.items()
            )
        )
    ):
        raise HTTPException(
            status_code=500,
            detail="Blocked OpenAI egress: selected account differs from the immutable binding.",
        )
    HttpPassThroughEndpointHelpers.validate_openai_final_send_binding(
        prepared_request=prepared_request,
        expected_url=openai_binding.target_url,
        custom_llm_provider=openai_binding.custom_llm_provider,
        egress_credential_family=openai_binding.egress_credential_family,
        expected_target_family=openai_binding.expected_target_family,
        expected_account_hash=openai_binding.expected_account_hash,
        expected_lane_key=openai_binding.expected_lane_key,
        selected_account_context=openai_binding.account_context,
        expected_model=expected_model,
        selected_openai_headers=openai_binding.protected_openai_headers,
    )
    return (
        serialized_model,
        openai_binding.account_context,
        expected_model,
        strict_owner_enabled,
    )


def _canonical_openai_final_send_uuid(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    try:
        return value if str(UUID(value)) == value else None
    except (AttributeError, TypeError, ValueError):
        return None


def _emit_openai_final_send_binding_observation(
    observation: Mapping[str, Any],
) -> None:
    """Emit a fixed-field, non-secret final-send binding observation."""

    try:
        if not isinstance(observation, Mapping):
            return

        def _optional_vocab(
            value: Any,
            allowed: frozenset[str],
        ) -> Optional[str]:
            if value is None:
                return None
            if isinstance(value, str) and value in allowed:
                return value
            return "unknown"

        def _optional_bool(value: Any) -> Optional[bool]:
            return value if isinstance(value, bool) else None

        def _optional_fingerprint(value: Any) -> Optional[str]:
            if not isinstance(value, str):
                return None
            if len(value) != 16 or re.fullmatch(r"[0-9a-f]{16}", value) is None:
                return None
            return value

        def _optional_integer(value: Any) -> Optional[int]:
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            return None

        payload: dict[str, Any] = {
            "event": "openai_final_send_binding",
            "correlation_id": _canonical_openai_final_send_uuid(
                observation.get("correlation_id")
            ),
            "alias_request_litellm_call_id": _canonical_openai_final_send_uuid(
                observation.get("alias_request_litellm_call_id")
            ),
            "outcome": _optional_vocab(
                observation.get("outcome"),
                frozenset(
                    {
                        "rejected",
                        "validated",
                        "reserved",
                        "transport_returned",
                        "transport_failed",
                    }
                ),
            ),
            "owner_comparison_mode": _optional_vocab(
                observation.get("owner_comparison_mode"),
                frozenset(
                    {
                        "strict_managed_openai",
                        "portable_transition",
                        "not_applicable",
                        "none",
                    }
                ),
            ),
            "owner_comparison_result": _optional_vocab(
                observation.get("owner_comparison_result"),
                frozenset(
                    {
                        "no_session",
                        "unowned_reserved",
                        "reservation_renewed",
                        "compatible_owner",
                        "redispatch_required",
                        "source",
                        "destination",
                        "not_applicable",
                        "skipped",
                    }
                ),
            ),
            "auth_binding_present": _optional_bool(
                observation.get("auth_binding_present")
            ),
            "protected_headers_match": _optional_bool(
                observation.get("protected_headers_match")
            ),
            "expected_model_fingerprint": _optional_fingerprint(
                observation.get("expected_model_fingerprint")
            ),
            "serialized_model_fingerprint": _optional_fingerprint(
                observation.get("serialized_model_fingerprint")
            ),
            "selected_account_hash_fingerprint": _optional_fingerprint(
                observation.get("selected_account_hash_fingerprint")
            ),
            "selected_account_lane_fingerprint": _optional_fingerprint(
                observation.get("selected_account_lane_fingerprint")
            ),
            "current_account_hash_fingerprint": _optional_fingerprint(
                observation.get("current_account_hash_fingerprint")
            ),
            "current_account_lane_fingerprint": _optional_fingerprint(
                observation.get("current_account_lane_fingerprint")
            ),
            "ledger_logical_calls_before": _optional_integer(
                observation.get("ledger_logical_calls_before")
            ),
            "reservation_ordinal": _optional_integer(
                observation.get("reservation_ordinal")
            ),
            "transport_outcome": _optional_vocab(
                observation.get("transport_outcome"),
                frozenset({"response_returned", "connection_error"}),
            ),
            "rejection_reason": _optional_vocab(
                observation.get("rejection_reason"),
                frozenset({"final_send_binding_or_owner_guard"}),
            ),
        }
        if (
            payload["outcome"]
            in {"validated", "reserved", "transport_returned"}
            and not _aawm_audit_persist._aawm_alias_route_healthy_json_enabled()
        ):
            return
        verbose_aawm_route_logger.info(
            "AAWM_OPENAI_FINAL_SEND_BINDING: "
            + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        )
    except BaseException:  # noqa: BLE001
        return


def _record_openai_final_send_binding_observation(
    *,
    request: Request,
    metadata: Optional[dict[str, Any]],
    correlation_id: Optional[str],
    outcome: str,
    owner_comparison_mode: str,
    owner_comparison_result: Optional[str],
    selected_account_context: Optional[Mapping[str, Any]],
    current_account_context: Optional[Mapping[str, Any]],
    expected_model: Optional[str],
    serialized_model: Optional[str],
    protected_headers_match: Optional[bool],
    ledger_calls_before: Optional[int],
    reservation_ordinal: Optional[int] = None,
    transport_outcome: Optional[str] = None,
    rejection_reason: Optional[str] = None,
) -> None:
    """Publish only bounded, non-secret final-send binding state."""

    selected_context = (
        selected_account_context
        if isinstance(selected_account_context, Mapping)
        else {}
    )
    current_context = (
        current_account_context
        if isinstance(current_account_context, Mapping)
        else {}
    )
    request_state = getattr(request, "state", None)
    alias_request_litellm_call_id = _canonical_openai_final_send_uuid(
        (
            getattr(request_state, "aawm_alias_request_litellm_call_id", None)
            if request_state is not None
            else None
        )
    )
    observation: dict[str, Any] = {
        "correlation_id": correlation_id,
        "alias_request_litellm_call_id": alias_request_litellm_call_id,
        "outcome": outcome,
        "owner_comparison_mode": owner_comparison_mode,
        "owner_comparison_result": owner_comparison_result,
        "auth_binding_present": bool(protected_headers_match is not None),
        "protected_headers_match": protected_headers_match,
        "expected_model_fingerprint": _openai_binding_fingerprint(
            expected_model
        ),
        "serialized_model_fingerprint": _openai_binding_fingerprint(
            serialized_model
        ),
        "selected_account_hash_fingerprint": _openai_binding_fingerprint(
            selected_context.get("account_hash")
        ),
        "selected_account_lane_fingerprint": _openai_binding_fingerprint(
            selected_context.get("lane_key")
        ),
        "current_account_hash_fingerprint": _openai_binding_fingerprint(
            current_context.get("account_hash")
        ),
        "current_account_lane_fingerprint": _openai_binding_fingerprint(
            current_context.get("lane_key")
        ),
        "ledger_logical_calls_before": (
            ledger_calls_before
            if isinstance(ledger_calls_before, int)
            and not isinstance(ledger_calls_before, bool)
            else None
        ),
        "reservation_ordinal": (
            reservation_ordinal
            if isinstance(reservation_ordinal, int)
            and not isinstance(reservation_ordinal, bool)
            else None
        ),
        "transport_outcome": transport_outcome,
        "rejection_reason": rejection_reason,
    }
    _emit_openai_final_send_binding_observation(observation)
    if request_state is not None:
        try:
            setattr(request_state, "aawm_openai_final_send_binding", observation)
        except Exception:
            pass
    if isinstance(metadata, dict):
        metadata["aawm_openai_final_send_binding"] = dict(observation)


def _aawm_apply_openai_encrypted_reasoning_pre_send(
    *,
    request: Request,
    parsed_body: dict,
    custom_llm_provider: Optional[str],
    egress_credential_family: Optional[str],
    expected_target_family: Optional[str],
    url: Optional[httpx.URL],
    provider_bound_body: Optional[dict] = None,
) -> None:
    """OPENAI-006: item provenance guard before OpenAI/Codex Responses egress.

    Preparation is applied to the final upstream JSON body
    (``provider_bound_body`` when detached; otherwise ``parsed_body``) so both
    streaming and non-streaming HTTP sends serialize original ciphertext
    byte-for-byte with no ``aawm_erp`` wrapper or item sidecar. Safe disposition
    metadata is merged only into the observability ``parsed_body`` (and
    request.state), never re-injected into the provider-bound send body.
    Account lane is never a sole rejection reason.
    """
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
        build_encrypted_reasoning_disposition_metadata,
        guard_openai_encrypted_reasoning_egress,
        is_openai_responses_egress,
        merge_encrypted_reasoning_disposition_into_request_body,
        strip_route_identity_from_request_body,
    )

    path = str(getattr(url, "path", "") or "")
    if not is_openai_responses_egress(
        custom_llm_provider=custom_llm_provider,
        egress_credential_family=egress_credential_family,
        expected_target_family=expected_target_family,
        url_path=path,
        url=url,
    ):
        # OpenAI compilation owns its cleanup; direct routes still need the
        # protocol-owned identity sidecars removed without traversing user data.
        for body in (parsed_body, provider_bound_body):
            if not isinstance(body, dict):
                continue
            stripped = strip_route_identity_from_request_body(
                body, protocol_owned_only=True
            )
            body.clear()
            body.update(stripped)
        return

    # Final serialized JSON for both stream and non-stream send paths.
    send_body = (
        provider_bound_body
        if isinstance(provider_bound_body, dict)
        else parsed_body
    )
    identity_source = (
        parsed_body if isinstance(parsed_body, dict) else send_body
    )

    sa = _session_affinity_mod()
    session_identity = sa.resolve_canonical_session_identity(
        request, identity_source
    )

    compiled_wire_body = get_bound_openai_responses_wire_body(
        request, send_body
    )
    if compiled_wire_body is not None:
        # The canonical compiler already ran this gate on the exact body that
        # will be serialized. Keep this transport hook as the final gate, but
        # reuse its immutable disposition instead of applying the guard twice.
        prepared = send_body
        disposition = dict(compiled_wire_body.encrypted_reasoning_disposition)
    else:
        try:
            prepared, disposition = guard_openai_encrypted_reasoning_egress(
                send_body,
                session_identity=session_identity,
                target_provider="openai",
                target_route_family=egress_credential_family or expected_target_family,
                failure_phase="encrypted_reasoning_openai_pre_send",
            )
        except HTTPException as exc:
            _emit_openai_encrypted_reasoning_redispatch_terminal_error(
                exc,
                marker=getattr(request, "state", None),
                correlation_id=session_identity,
            )
            raise

    # Synchronize the prepared body into the live send body used by httpx.
    # ``prepare`` returns a new dict when items change; a top-level shallow
    # provider_bound_body copy would otherwise keep the original input list
    # (and shared item dicts) including function_call_output ciphertext.
    if (
        compiled_wire_body is None
        and isinstance(prepared, dict)
        and isinstance(send_body, dict)
    ):
        for key, value in prepared.items():
            if key == "litellm_metadata":
                continue
            send_body[key] = value
        if (
            isinstance(parsed_body, dict)
            and parsed_body is not send_body
            and isinstance(prepared.get("input"), list)
            and isinstance(parsed_body.get("input"), list)
        ):
            # Keep the observability body aligned with egress ciphertext.
            parsed_body["input"] = prepared["input"]

    # Disposition/observability only — do not reintroduce litellm_metadata onto
    # the stripped provider-bound send body.
    if isinstance(parsed_body, dict) and compiled_wire_body is None:
        merged = merge_encrypted_reasoning_disposition_into_request_body(
            parsed_body, disposition
        )
        if merged is not parsed_body:
            parsed_body.clear()
            parsed_body.update(merged)

    # Mirror safe disposition onto request.state for attempt/audit consumers.
    state = getattr(request, "state", None)
    if state is not None:
        try:
            setattr(
                state,
                "_aawm_encrypted_reasoning_disposition",
                build_encrypted_reasoning_disposition_metadata(
                    disposition=str(
                        disposition.get("encrypted_reasoning_disposition")
                        or "unknown"
                    ),
                    items=disposition.get("encrypted_reasoning_items") or [],
                    compatibility_ok=disposition.get(
                        "encrypted_reasoning_compatible"
                    ),
                    mismatch_reason=disposition.get(
                        "encrypted_reasoning_mismatch_reason"
                    ),
                ),
            )
        except Exception:
            pass


async def _aawm_session_owner_pre_send_guard(
    *,
    request: Request,
    parsed_body: Optional[dict],
    custom_llm_provider: Optional[str],
    egress_credential_family: Optional[str],
    expected_target_family: Optional[str],
    url: Optional[httpx.URL],
    provider_bound_body: Optional[dict] = None,
    defer_session_owner_promotion: bool = False,
) -> None:
    """Ensure tokenized session-owner reservation before upstream send.

    No-ops when the request was already guarded (alias candidate loop / handler).
    OPENAI-006 encrypted-reasoning compatibility always runs for OpenAI
    Responses egress, including when session-owner was already guarded, and is
    applied to the final provider-bound JSON body used by stream/non-stream send.
    """
    if isinstance(parsed_body, dict) or isinstance(provider_bound_body, dict):
        body_for_apply = (
            parsed_body if isinstance(parsed_body, dict) else provider_bound_body
        )
        assert isinstance(body_for_apply, dict)
        _aawm_apply_openai_encrypted_reasoning_pre_send(
            request=request,
            parsed_body=body_for_apply,
            custom_llm_provider=custom_llm_provider,
            egress_credential_family=egress_credential_family,
            expected_target_family=expected_target_family,
            url=url,
            provider_bound_body=(
                provider_bound_body
                if isinstance(provider_bound_body, dict)
                else None
            ),
        )
    sa = _session_affinity_mod()
    if sa.should_skip_session_owner_for_openai_models_discovery(
        request,
        url=url,
    ):
        return
    if sa.request_session_owner_already_guarded(request):
        # Renew held reservation before potentially long upstream I/O.
        lease = sa.get_request_session_owner_lease(request)
        if lease is not None and lease.held_reservation and not lease.promoted:
            if (
                _is_xai_egress_credential_family(egress_credential_family)
                and not defer_session_owner_promotion
            ):
                sa.raise_session_owner_redispatch_required(
                    session_identity=lease.session_identity,
                    candidate=lease.attributes,
                    failure_phase="session_owner_unpromoted_lease_managed_xai",
                    request=request,
                )
            await sa.ensure_session_owner_guard_for_request(
                request=request,
                request_body=parsed_body if isinstance(parsed_body, dict) else {},
                session_identity=lease.session_identity,
                requested_attributes=lease.attributes,
                failure_phase="session_owner_pre_send_renew",
            )
        return

    body = parsed_body if isinstance(parsed_body, dict) else {}
    requested_model = body.get("model")
    provider_name = str(custom_llm_provider or expected_target_family or "unknown")
    route_family = str(
        egress_credential_family or expected_target_family or provider_name
    )
    path = str(getattr(url, "path", "") or "")
    if "responses" in path:
        endpoint_contract = "openai_responses"
        state_format = "openai_responses"
    elif "messages" in path:
        endpoint_contract = "anthropic_messages"
        state_format = "anthropic"
    else:
        endpoint_contract = "passthrough"
        state_format = route_family
    account_identity = sa.extract_account_identity_from_context(
        request=request,
        request_body=body,
    )
    attrs = sa.build_session_owner_attributes(
        provider=provider_name,
        model=requested_model,
        route_family=route_family,
        endpoint_contract=endpoint_contract,
        state_format=state_format,
        ingress="pass_through_request",
        requested_model=requested_model,
        extra=account_identity,
    )
    # Account-scoped routes cannot reserve/send without credential identity.
    if sa.route_requires_account_identity(attrs):
        incomplete = sa.incomplete_owner_attribute_reason(attrs, for_promotion=True)
        if incomplete is not None:
            sa.raise_session_owner_redispatch_required(
                session_identity=sa.resolve_canonical_session_identity(
                    request, body
                ),
                failure_phase="session_owner_pass_through_missing_account_identity",
                candidate=attrs,
                guard=sa.SessionOwnerGuardResult(
                    decision=sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=sa.resolve_canonical_session_identity(
                        request, body
                    ),
                    mismatch_reason=incomplete,
                    provenance=sa.build_session_owner_provenance(
                        session_identity=sa.resolve_canonical_session_identity(
                            request, body
                        ),
                        decision="redispatch_required",
                        mismatch_reason=incomplete,
                    ),
                ),
                request=request,
            )
    await sa.ensure_session_owner_guard_for_request(
        request=request,
        request_body=body,
        requested_attributes=attrs,
        alias_model=str(requested_model) if requested_model is not None else None,
        failure_phase="session_owner_pass_through_pre_send",
    )


async def _aawm_session_owner_on_upstream_result(
    *,
    request: Request,
    success: bool,
    defer_session_owner_promotion: bool = False,
) -> None:
    if defer_session_owner_promotion:
        return
    sa = _session_affinity_mod()
    if not success:
        state = getattr(request, "state", None)
        if state is not None:
            try:
                # A failed candidate must not leave its staged legacy affinity
                # attached to a later candidate in the same alias request.
                setattr(
                    state,
                    "_aawm_native_openai_responses_affinity_commitment",
                    None,
                )
            except Exception:
                pass
    if success:
        await sa.finalize_request_session_owner_lease(
            request,
            response=type("R", (), {"status_code": 200})(),
            failure_phase="session_owner_pass_through_promote",
        )
    else:
        await sa.finalize_request_session_owner_lease(
            request,
            exc=RuntimeError("upstream_failed"),
            failure_phase="session_owner_pass_through_release",
        )


# Keep ownership and legacy-affinity finalization ordered at the wire boundary.
async def _finalize_native_openai_responses_owner_wire_disposition(  # noqa: PLR0915
    *,
    request: Request,
    disposition: OpenAIResponsesWireDisposition,
    trace: Optional[OpenAIResponsesWireTrace] = None,
) -> None:
    """Finalize native OpenAI ownership without failing delivered output."""

    sa = _session_affinity_mod()
    result = None
    owner_finalized = disposition is not OpenAIResponsesWireDisposition.COMPLETED
    finalization_state = getattr(request, "state", None)
    ledger_ordinal = getattr(
        finalization_state,
        "aawm_openai_send_ledger_ordinal",
        None,
    )

    def _record_wire_finalization_observation(
        *,
        owner_outcome: Optional[str],
        owner_record_source: str,
        finalization_kind: str,
        callback_error: Optional[str] = None,
    ) -> None:
        observation = {
            "disposition": disposition.value,
            "ledger_ordinal": (
                ledger_ordinal
                if isinstance(ledger_ordinal, int)
                and not isinstance(ledger_ordinal, bool)
                else None
            ),
            "owner_finalized": bool(owner_finalized),
            "owner_outcome": owner_outcome,
            "owner_record_source": owner_record_source,
            "finalization_kind": finalization_kind,
            "callback_error": callback_error,
        }
        if finalization_state is not None:
            try:
                setattr(
                    finalization_state,
                    "aawm_openai_wire_finalization",
                    observation,
                )
            except Exception:
                pass
        if trace is not None:
            trace.metadata["aawm_openai_wire_finalization"] = observation

    if trace is None:
        state = getattr(request, "state", None)
        if state is not None:
            try:
                existing_commitment = getattr(
                    state,
                    "_aawm_openai_responses_wire_commitment",
                    None,
                )
                commitment = {
                    "commitment": "done",
                    "disposition": disposition.value,
                    "terminal_wire_committed": True,
                    "done_wire_committed": True,
                    "finalized": False,
                }
                if isinstance(existing_commitment, dict):
                    for key in (
                        "precommit_replay_committed",
                        "precommit_commitment_reason",
                        "precommit_commitment_event_type",
                    ):
                        if key in existing_commitment:
                            commitment[key] = existing_commitment[key]
                setattr(
                    state,
                    "_aawm_openai_responses_wire_commitment",
                    commitment,
                )
                publish_wire_commitment_snapshot(
                    request,
                    commitment=commitment,
                )
            except Exception:
                pass
    try:
        # For COMPLETED with a staged portable canonical-owner transition,
        # run the strict source→destination CAS as the accepted-completion
        # owner mutation *before* any ordinary mutable refresh.  Ordinary
        # refresh can add ``requested_model`` to the captured source
        # attributes, causing the subsequent CAS in
        # ``_finalize_native_openai_responses_legacy_affinity`` to reject
        # its own intended account transition.
        portable_cas_applied = False
        lease = sa.get_request_session_owner_lease(request)
        if disposition is OpenAIResponsesWireDisposition.COMPLETED:
            _owner_state = getattr(request, "state", None)
            _pending = getattr(
                _owner_state,
                "_aawm_native_openai_responses_affinity_commitment",
                None,
            )
            _staged = (
                _pending.get("canonical_owner_transition")
                if isinstance(_pending, dict)
                else None
            )
            if isinstance(_staged, dict) and _staged:
                # Apply the same lease-state guards as
                # finalize_session_owner_lease_on_wire_disposition before
                # attempting the portable CAS rebind.
                if lease is not None and (
                    lease.released
                    or lease.promoted
                    or lease.wire_disposition is not None
                    or sa._session_owner_lease_release_invariant(lease) is not None
                ):
                    pass  # skip portable CAS; fall through to ordinary path
                else:
                    _rebind = getattr(
                        sa, "rebind_session_owner_for_portable_failover", None
                    )
                    if callable(_rebind):
                        result = await _rebind(
                            session_identity=_staged.get("session_identity"),
                            source_owner_id=_staged.get("source_owner_id"),
                            source_attributes=(
                                _staged.get("source_attributes") or {}
                            ),
                            destination_attributes=(
                                _staged.get("destination_attributes") or {}
                            ),
                            authorization=_staged.get("authorization"),
                            failover_ordinal=_staged.get("failover_ordinal"),
                        )
                        outcome = getattr(
                            getattr(result, "outcome", None), "value", None
                        )
                        if outcome in {"promoted", "already_owned"}:
                            if lease is not None:
                                lease.wire_disposition = disposition.value
                                lease.wire_terminal_pending = False
                                lease.promoted = True
                                _stop = getattr(
                                    sa, "_stop_session_owner_lease_renewal", None
                                )
                                if callable(_stop):
                                    _stop(lease)
                                lease.last_finalization_outcome = outcome
                            sa.record_session_owner_continuity_receipt(
                                request,
                                phase="owner_finalize",
                                source="wire_terminal",
                                session_identity=getattr(
                                    result, "session_identity", None
                                ),
                                cache_key=getattr(
                                    result, "cache_key", None
                                ),
                                outcome=outcome,
                            )
                            portable_cas_applied = True
        if not portable_cas_applied:
            lease = sa.get_request_session_owner_lease(request)
            result = await sa.finalize_session_owner_lease_on_wire_disposition(request, disposition=disposition.value)
            outcome = getattr(getattr(result, "outcome", None), "value", None)
        if trace is not None:
            trace.metadata["session_owner_wire_disposition"] = disposition.value
            if outcome is not None:
                trace.metadata["session_owner_wire_outcome"] = outcome

        release_only = sa.session_owner_lease_is_release_only(lease)
        expected_outcomes = (
            (
                {"released", "not_held"}
                if release_only
                else {"promoted", "already_owned"}
            )
            if disposition is OpenAIResponsesWireDisposition.COMPLETED
            else (
                {"released", "not_held"}
                if release_only
                else {"released", "not_held", "already_owned"}
            )
        )
        owner_finalized = (
            disposition is not OpenAIResponsesWireDisposition.COMPLETED
            or (
                result is not None
                and outcome in expected_outcomes
            )
        )
        if (
            disposition is OpenAIResponsesWireDisposition.COMPLETED
            and result is None
            and (
                lease is None
                or getattr(lease, "promoted", False)
                or (
                    not getattr(lease, "held_reservation", False)
                    and getattr(lease, "decision", None)
                    == sa.SessionOwnerGuardDecision.COMPATIBLE_OWNER.value
                )
            )
        ):
            # Compatible durable owners intentionally have no request-local
            # reservation to promote. Treat that no-op as an established owner
            # so legacy affinity is not discarded as a false finalization error.
            owner_finalized = True
        owner_record_source = (
            "mutation_result"
            if isinstance(getattr(result, "owner_record", None), Mapping)
            else "none"
        )
        established_owner_without_mutation = (
            result is None
            and lease is not None
            and (
                getattr(lease, "promoted", False)
                or (
                    not getattr(lease, "held_reservation", False)
                    and getattr(lease, "decision", None)
                    == sa.SessionOwnerGuardDecision.COMPATIBLE_OWNER.value
                )
            )
        )
        finalization_kind = (
            "promotion"
            if outcome == "promoted"
            else (
                "no_lease"
                if disposition is OpenAIResponsesWireDisposition.COMPLETED
                and result is None
                and lease is None
                else (
                    "established_owner_noop"
                    if disposition is OpenAIResponsesWireDisposition.COMPLETED
                    and owner_finalized
                    and (
                        outcome == "already_owned"
                        or established_owner_without_mutation
                    )
                    else (
                        "not_applicable"
                        if disposition is OpenAIResponsesWireDisposition.COMPLETED
                        and result is None
                        else (outcome or "unknown")
                    )
                )
            )
        )
        _record_wire_finalization_observation(
            owner_outcome=outcome,
            owner_record_source=owner_record_source,
            finalization_kind=finalization_kind,
        )
        if result is not None and outcome not in expected_outcomes:
            verbose_proxy_logger.warning(
                "Native OpenAI Responses owner finalization returned outcome=%s "
                "for disposition=%s; releasing reservation",
                outcome,
                disposition.value,
            )
            lease = sa.get_request_session_owner_lease(request)
            fallback = await sa.finalize_session_owner_lease_on_failure(lease)
            fallback_outcome = getattr(
                getattr(fallback, "outcome", None),
                "value",
                None,
            )
            if trace is not None and fallback_outcome is not None:
                trace.metadata["session_owner_wire_fallback_outcome"] = (
                    fallback_outcome
                )
            owner_finalized = False
            _record_wire_finalization_observation(
                owner_outcome=fallback_outcome,
                owner_record_source="none",
                finalization_kind="fallback_release",
            )
        await _finalize_native_openai_responses_legacy_affinity(
            request=request,
            disposition=disposition,
            trace=trace,
            owner_finalized=owner_finalized,
        )
    except Exception as exc:  # noqa: BLE001
        if trace is not None:
            trace.metadata["session_owner_wire_callback_error"] = type(exc).__name__
        _record_wire_finalization_observation(
            owner_outcome=None,
            owner_record_source="none",
            finalization_kind="callback_error",
            callback_error=type(exc).__name__,
        )
        verbose_proxy_logger.exception(
            "Native OpenAI Responses owner finalization failed after wire "
            "disposition=%s; releasing reservation",
            disposition.value,
        )
        try:
            lease = sa.get_request_session_owner_lease(request)
            fallback = await sa.finalize_session_owner_lease_on_failure(lease)
            fallback_outcome = getattr(
                getattr(fallback, "outcome", None),
                "value",
                None,
            )
            if trace is not None and fallback_outcome is not None:
                trace.metadata["session_owner_wire_fallback_outcome"] = (
                    fallback_outcome
                )
        except Exception as fallback_exc:  # noqa: BLE001
            if trace is not None:
                trace.metadata["session_owner_wire_release_error"] = type(
                    fallback_exc
                ).__name__
            verbose_proxy_logger.exception(
                "Native OpenAI Responses owner release failed after "
                "wire-finalization error"
            )
        await _finalize_native_openai_responses_legacy_affinity(
            request=request,
            disposition=disposition,
            trace=trace,
            owner_finalized=False,
        )
    if trace is None:
        state = getattr(request, "state", None)
        commitment = getattr(
            state,
            "_aawm_openai_responses_wire_commitment",
            None,
        )
        if isinstance(commitment, dict):
            commitment["finalized"] = True
            try:
                setattr(
                    state,
                    "_aawm_openai_responses_wire_commitment",
                    commitment,
                )
                publish_wire_commitment_snapshot(
                    request,
                    commitment=commitment,
                )
            except Exception:
                pass


async def _finalize_native_openai_responses_legacy_affinity(
    *,
    request: Request,
    disposition: OpenAIResponsesWireDisposition,
    trace: Optional[OpenAIResponsesWireTrace],
    owner_finalized: bool,
) -> None:
    """Commit staged legacy alias affinity only after completed wire output."""

    state = getattr(request, "state", None)
    pending = getattr(
        state,
        "_aawm_native_openai_responses_affinity_commitment",
        None,
    )
    if not isinstance(pending, dict):
        return
    try:
        canonical_transition_ok = True
        canonical_transition = pending.get("canonical_owner_transition")
        if (
            disposition is OpenAIResponsesWireDisposition.COMPLETED
            and owner_finalized
            and isinstance(canonical_transition, dict)
        ):
            transition_fn = getattr(
                _session_affinity_mod(),
                "rebind_session_owner_for_portable_failover",
                None,
            )
            if not callable(transition_fn):
                canonical_transition_ok = False
                if trace is not None:
                    trace.metadata["canonical_owner_wire_commitment"] = (
                        "unavailable"
                    )
            else:
                transition_result = await transition_fn(
                    session_identity=canonical_transition.get("session_identity"),
                    source_owner_id=canonical_transition.get("source_owner_id"),
                    source_attributes=(
                        canonical_transition.get("source_attributes") or {}
                    ),
                    destination_attributes=(
                        canonical_transition.get("destination_attributes") or {}
                    ),
                    authorization=canonical_transition.get("authorization"),
                    failover_ordinal=canonical_transition.get("failover_ordinal"),
                )
                transition_outcome = getattr(
                    getattr(transition_result, "outcome", None),
                    "value",
                    None,
                )
                canonical_transition_ok = (
                    transition_result is True
                    or transition_outcome in {"promoted", "already_owned"}
                )
                if trace is not None:
                    trace.metadata["canonical_owner_wire_commitment"] = (
                        "committed"
                        if canonical_transition_ok
                        else "discarded"
                    )
                    if transition_outcome is not None:
                        trace.metadata["canonical_owner_wire_outcome"] = (
                            transition_outcome
                        )
                if not canonical_transition_ok:
                    verbose_proxy_logger.warning(
                        "Native OpenAI Responses canonical owner transition "
                        "returned outcome=%s; discarding staged legacy affinity",
                        transition_outcome,
                    )
        if (
            disposition is OpenAIResponsesWireDisposition.COMPLETED
            and owner_finalized
            and canonical_transition_ok
            and callable(pending.get("setter"))
        ):
            setter_result = await pending["setter"](
                pending.get("session_key"),
                pending.get("candidate") or {},
            )
            if trace is not None and isinstance(setter_result, Mapping):
                trace.metadata["legacy_affinity_memory_written"] = bool(
                    setter_result.get("memory")
                )
                trace.metadata["legacy_affinity_durable_written"] = bool(
                    setter_result.get("durable")
                )
            if trace is not None:
                trace.metadata["legacy_affinity_wire_commitment"] = "committed"
        elif trace is not None:
            trace.metadata["legacy_affinity_wire_commitment"] = "discarded"
    except Exception as exc:  # noqa: BLE001
        if trace is not None:
            trace.metadata["legacy_affinity_wire_commitment_error"] = type(
                exc
            ).__name__
        verbose_proxy_logger.exception(
            "Native OpenAI Responses legacy affinity finalization failed"
        )
    finally:
        try:
            setattr(state, "_aawm_native_openai_responses_affinity_commitment", None)
        except Exception:
            pass


async def _aawm_run_with_session_owner_lease_renewal(
    *,
    request: Request,
    operation: Callable[[], Awaitable[Any]],
) -> Any:
    sa = _session_affinity_mod()
    lease = sa.get_request_session_owner_lease(request)
    renewal_runner = getattr(sa, "run_with_session_owner_lease_renewal", None)
    if renewal_runner is None:
        return await run_with_precommit_cleanup_owner(request, operation)

    renewal_error_type = getattr(sa, "SessionOwnerLeaseRenewalError", None)
    try:
        return await renewal_runner(
            lease, lambda: run_with_precommit_cleanup_owner(request, operation)
        )
    except Exception as exc:  # noqa: BLE001
        if renewal_error_type is None or not isinstance(exc, renewal_error_type):
            raise
        sa.raise_session_owner_redispatch_required(
            session_identity=getattr(lease, "session_identity", None),
            candidate=getattr(lease, "attributes", None),
            failure_phase="session_owner_reservation_renewal",
            attempted_provider_call=True,
            request=request,
        )


def _bind_grok_native_oauth_owner_session_header_after_owner_guard(
    *,
    request: Request,
    headers: Dict[str, Any],
    url: Optional[httpx.URL],
    custom_llm_provider: Optional[str],
    egress_credential_family: Optional[str],
    expected_target_family: Optional[str],
) -> Dict[str, Any]:
    """Bind raw Grok egress headers after the request owner is authoritative."""

    provider_families = {
        str(value).casefold()
        for value in (
            custom_llm_provider,
            egress_credential_family,
            expected_target_family,
        )
        if value is not None
    }
    if "xai" not in provider_families:
        return headers

    request_path = str(getattr(getattr(request, "url", None), "path", "") or "")
    target_host = str(getattr(url, "host", "") or "").casefold()
    is_grok_route = request_path == "/grok" or request_path.startswith(
        "/grok/"
    )
    is_grok_target = target_host == "cli-chat-proxy.grok.com" or target_host.endswith(
        ".grok.com"
    )
    if not (is_grok_route or is_grok_target):
        return headers

    # Header forwarding is intentionally resolved before the owner guard. The
    # provider helper is called only after that guard so caller session B cannot
    # survive when the server reserved owner A.
    from litellm.proxy.pass_through_endpoints.providers.xai.request_prep import (
        _bind_grok_native_oauth_owner_session_header,
    )

    return _bind_grok_native_oauth_owner_session_header(
        headers,
        request=request,
    )


async def pass_through_request(  # noqa: PLR0915
    request: Request,
    target: str,
    custom_headers: dict,
    user_api_key_dict: UserAPIKeyAuth,
    custom_body: Optional[dict] = None,
    forward_headers: Optional[bool] = False,
    merge_query_params: Optional[bool] = False,
    query_params: Optional[dict] = None,
    default_query_params: Optional[dict] = None,
    stream: Optional[bool] = None,
    cost_per_request: Optional[float] = None,
    custom_llm_provider: Optional[str] = None,
    guardrails_config: Optional[dict] = None,
    egress_credential_family: Optional[str] = None,
    expected_target_family: Optional[str] = None,
    managed_xai_oauth_request: bool = False,
    egress_selected_openai_headers: Optional[dict] = None,
    allowed_forward_headers: Optional[list[str]] = None,
    allowed_pass_through_prefixed_headers: Optional[list[str]] = None,
    blocked_pass_through_prefixed_headers: Optional[list[str]] = None,
    retryable_upstream_status_codes: Optional[list[int]] = None,
    caller_managed_hidden_retry: bool = False,
    defer_session_owner_promotion: bool = False,
    raw_body_passthrough: bool = False,
    passthrough_logging_metadata: Optional[dict[str, Any]] = None,
    responses_wire_owned: bool = False,
):
    """
    Pass through endpoint handler, makes the httpx request for pass-through endpoints and ensures logging hooks are called

    Args:
        request: The incoming request
        target: The target URL
        custom_headers: The custom headers
        user_api_key_dict: The user API key dictionary
        custom_body: The custom body
        forward_headers: Whether to forward headers
        merge_query_params: Whether to merge query params
        query_params: The query params
        default_query_params: The default query params to be applied if not overridden by client
        stream: Whether to stream the response
        cost_per_request: Optional field - cost per request to the target endpoint
        custom_llm_provider: Optional field - custom LLM provider for the endpoint
        guardrails_config: Optional field - guardrails configuration for passthrough endpoint
        egress_credential_family: Optional provider family for sensitive local/client credentials
        expected_target_family: Optional provider family expected for the final egress target
        managed_xai_oauth_request: Whether the route owner resolved a managed xAI OAuth request.
        retryable_upstream_status_codes: Optional upstream status codes that will be retried by the
            caller, so generic passthrough failure logging should be deferred to the adapter layer
        caller_managed_hidden_retry: When true, disables shared pre-first-byte hidden retries so
            adapter/candidate-rotation callers do not double-retry upstream failures
        defer_session_owner_promotion: When true, the caller owns lease
            promotion after validating the complete candidate response.
        responses_wire_owned: Mark an xAI Responses stream for the shared
            final-wire lifecycle coordinator owned by the caller.
        raw_body_passthrough: Forward the original request body as bytes while
            using a small synthetic body for logging. This is intended for
            native binary/protobuf side-channel endpoints.
        passthrough_logging_metadata: Optional metadata to merge only into the
            logging body. This lets routes identify GET/raw-body requests
            without changing the upstream request body.
    """
    # Inline imports: proxy_server imports this module at startup (circular).
    # Logging/PassthroughGuardrailHandler kept local for the same cycle edge.
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.pass_through_endpoints.passthrough_guardrails import (
        PassthroughGuardrailHandler,
    )
    from litellm.proxy.proxy_server import proxy_logging_obj

    #########################################################
    # Initialize variables
    #########################################################
    litellm_call_id = claim_request_call_id(str(uuid.uuid4()))
    url: Optional[httpx.URL] = None

    # parsed request body
    _parsed_body: Optional[dict] = None
    # kwargs for pass through endpoint, contains metadata, litellm_params, call_type, litellm_call_id, passthrough_logging_payload
    kwargs: Optional[dict] = None
    passthrough_metadata: Dict[str, Any] = _ensure_passthrough_metadata(kwargs)
    logging_obj: Optional[Any] = None
    error_log_context: Optional[Dict[str, Any]] = None
    raw_body: Optional[bytes] = None
    responses_function_name_rewrite: Optional[ResponsesFunctionNameRewrite] = None
    compiled_wire_body: Any = None
    client_metadata: Optional[dict[str, Any]] = None
    _transfer_identity: Optional[dict[str, Any]] = None
    transport_body_absent = False
    deferred_success_holder = (
        DeferredPassthroughSuccess()
        if defer_session_owner_promotion
        else None
    )
    route_custom_headers = dict(custom_headers or {})
    selected_openai_headers = (
        {
            str(name): str(value)
            for name, value in egress_selected_openai_headers.items()
        }
        if isinstance(egress_selected_openai_headers, Mapping)
        else None
    )
    headers: Dict[str, Any] = dict(route_custom_headers)
    retryable_status_codes = {
        status_code
        for status_code in (retryable_upstream_status_codes or [])
        if isinstance(status_code, int)
    }
    openai_call_ledger = None
    openai_bound_egress = False
    immutable_openai_binding: Optional[_OpenAIEgressBinding] = None
    responses_event_pipeline: Optional[ResponsesEventPipeline] = None

    def _publish_openai_send_telemetry() -> None:
        request_state = getattr(request, "state", None)
        if request_state is None:
            return
        if openai_call_ledger is not None or openai_bound_egress:
            ledger_snapshot = get_request_provider_call_ledger_snapshot(request)
            if ledger_snapshot is None and openai_call_ledger is not None:
                ledger_snapshot = openai_call_ledger.snapshot()
            if ledger_snapshot is None:
                ledger_snapshot = {
                    "logical_provider_calls": 0,
                    "transport_connection_attempts": 0,
                    "transport_connection_failures": 0,
                }
            transport_connection_attempts = ledger_snapshot.get(
                "transport_connection_attempts",
                ledger_snapshot.get("transport_connection_failures", 0),
            )
            setattr(
                request_state,
                "aawm_openai_send_ledger_snapshot",
                ledger_snapshot,
            )
            setattr(
                request_state,
                "aawm_openai_logical_provider_calls",
                ledger_snapshot["logical_provider_calls"],
            )
            setattr(
                request_state,
                "aawm_openai_transport_connection_attempts",
                transport_connection_attempts,
            )
            setattr(
                request_state,
                "aawm_openai_transport_connection_failures",
                transport_connection_attempts,
            )
        retry_metadata = _ensure_passthrough_metadata(kwargs)
        setattr(
            request_state,
            "aawm_passthrough_hidden_retry_count",
            retry_metadata.get("aawm_passthrough_hidden_retry_count", 0),
        )
        setattr(
            request_state,
            "aawm_passthrough_hidden_logical_retry_count",
            retry_metadata.get(
                "aawm_passthrough_hidden_logical_retry_count",
                retry_metadata.get("aawm_passthrough_hidden_retry_count", 0),
            ),
        )

    #########################################################
    try:
        start_time = datetime.now()
        operational_request_token: Optional[Token[Any]] = None
        _clear_xai_oauth_send_auth_shape(request)
        # Register before session-owner 409 / candidate selection so native
        # uvicorn ACCESS on /openai_passthrough/responses is replaced even
        # when the request never reaches emit_aawm_route_access_log.
        if is_aawm_openai_passthrough_responses_ingress(
            request,
            request_route=getattr(user_api_key_dict, "request_route", None),
        ):
            register_aawm_route_rollup_access_log_replacement(request)
        url = httpx.URL(target)
        managed_openai_credential_family = (
            _resolve_immutable_openai_credential_family(
                egress_credential_family=egress_credential_family,
                expected_target_family=expected_target_family,
                selected_openai_headers=selected_openai_headers,
                target_url=url,
                custom_llm_provider=custom_llm_provider,
            )
        )
        managed_xai_oauth_egress = (
            HttpPassThroughEndpointHelpers._is_managed_xai_oauth_egress(
                egress_credential_family
            )
        )
        managed_xai_oauth_request = (
            managed_xai_oauth_request or managed_xai_oauth_egress
        )
        openai_bound_egress = HttpPassThroughEndpointHelpers._is_openai_bound_egress(
            custom_llm_provider=custom_llm_provider,
            egress_credential_family=managed_openai_credential_family,
            expected_target_family=expected_target_family,
            url=url,
        )
        selected_openai_account_context = getattr(
            getattr(request, "state", None),
            "aawm_codex_oauth_selected_account",
            None,
        )
        if isinstance(selected_openai_account_context, Mapping):
            selected_openai_account_context = dict(selected_openai_account_context)
        validate_prepared_request_fn: Optional[
            Callable[[httpx.Request], None]
        ] = None
        if not (openai_bound_egress or managed_xai_oauth_request):
            def _validate_prepared_request(prepared_request: httpx.Request) -> None:
                HttpPassThroughEndpointHelpers.validate_prepared_request_egress(
                    prepared_request=prepared_request,
                    credential_family=egress_credential_family,
                    expected_target_family=expected_target_family,
                )
        if openai_bound_egress:
            def _validate_prepared_openai_request(
                prepared_request: httpx.Request,
            ) -> None:
                _validate_immutable_openai_binding(
                    prepared_request,
                    request=request,
                    expected_url=url,
                    custom_llm_provider=custom_llm_provider,
                    egress_credential_family=(
                        immutable_openai_binding.egress_credential_family
                    ),
                    expected_target_family=(
                        immutable_openai_binding.expected_target_family
                    ),
                    selected_openai_headers=(
                        immutable_openai_binding.protected_openai_headers
                    ),
                    openai_bound_egress=openai_bound_egress,
                    openai_binding=immutable_openai_binding,
                )
            validate_prepared_request_fn = _validate_prepared_openai_request
        elif managed_xai_oauth_request:
            def _validate_prepared_xai_request(
                prepared_request: httpx.Request,
            ) -> None:
                HttpPassThroughEndpointHelpers.validate_prepared_request_egress(
                    prepared_request=prepared_request,
                    credential_family=egress_credential_family,
                    expected_target_family=expected_target_family,
                )
            validate_prepared_request_fn = _validate_prepared_xai_request
        if not (openai_bound_egress or managed_xai_oauth_request):
            exact_xai_egress = (
                HttpPassThroughEndpointHelpers._is_exact_xai_egress_credential_family(
                    egress_credential_family
                )
                or expected_target_family
                in {XAI_OAUTH_ROUTE_FAMILY, GROK_NATIVE_OAUTH_ROUTE_FAMILY}
            )
            if exact_xai_egress:
                validate_prepared_request_fn = _validate_prepared_request
        effective_blocked_pass_through_prefixed_headers = list(
            blocked_pass_through_prefixed_headers or []
        )
        if managed_xai_oauth_egress:
            effective_blocked_pass_through_prefixed_headers.extend(
                _MANAGED_XAI_OAUTH_BLOCKED_PASSTHROUGH_HEADERS
            )
        if openai_bound_egress:
            if egress_credential_family is None:
                egress_credential_family = managed_openai_credential_family
            effective_blocked_pass_through_prefixed_headers.extend(
                list(_OPENAI_PROTECTED_PASSTHROUGH_HEADERS)
            )
        binding_headers: dict[str, str] = {}
        allowed_xpass_names = {
            str(name).casefold()
            for name in (allowed_pass_through_prefixed_headers or [])
        }
        client_owned_openai_xpass = bool(
            openai_bound_egress
            and forward_headers
            and selected_openai_headers is None
            and "authorization" in allowed_xpass_names
        )
        if openai_bound_egress:
            HttpPassThroughEndpointHelpers.validate_openai_header_duplicates(
                (
                    (name.decode("latin-1"), value.decode("latin-1"))
                    for name, value in request.scope.get("headers", [])
                ),
                reject_prefixed=not client_owned_openai_xpass,
                allow_prefixed_client_credentials=client_owned_openai_xpass,
                allowed_prefixed_names=(
                    allowed_pass_through_prefixed_headers
                    if client_owned_openai_xpass
                    else None
                ),
            )
            HttpPassThroughEndpointHelpers.validate_openai_header_duplicates(
                route_custom_headers.items()
            )
            binding_headers = {
                str(name).casefold(): str(value)
                for name, value in route_custom_headers.items()
                if str(name).casefold() in _OPENAI_PROTECTED_PASSTHROUGH_HEADERS
            }
            if selected_openai_headers is not None:
                HttpPassThroughEndpointHelpers.validate_openai_header_duplicates(
                    selected_openai_headers.items()
                )
                binding_headers.update({
                    str(name).casefold(): str(value)
                    for name, value in selected_openai_headers.items()
                })
            elif forward_headers:
                if client_owned_openai_xpass:
                    HttpPassThroughEndpointHelpers.install_client_owned_openai_xpass_headers(
                        _safe_get_request_headers(request),
                        binding_headers,
                        allowed_pass_through_prefixed_headers=(
                            allowed_pass_through_prefixed_headers
                        ),
                    )
                allowed_forward = (
                    {header.casefold() for header in allowed_forward_headers}
                    if allowed_forward_headers is not None
                    else None
                )
                for name, value in _safe_get_request_headers(request).items():
                    normalized = str(name).casefold()
                    if normalized not in _OPENAI_PROTECTED_PASSTHROUGH_HEADERS:
                        continue
                    if (
                        allowed_forward is not None
                        and normalized not in allowed_forward
                    ):
                        continue
                    if normalized in binding_headers:
                        continue
                    binding_headers[normalized] = str(value)
            forbidden_names = (
                _OPENAI_MANAGED_FORBIDDEN_HEADERS
                if managed_openai_credential_family == "codex_oauth"
                else _OPENAI_NATIVE_FORBIDDEN_HEADERS
            )
            for name in list(binding_headers):
                if name in forbidden_names:
                    binding_headers.pop(name, None)
            for existing in list(headers):
                if str(existing).casefold() in binding_headers:
                    headers.pop(existing, None)
            headers.update(binding_headers)
        headers = HttpPassThroughEndpointHelpers.forward_headers_from_request(
            request_headers=_safe_get_request_headers(request).copy(),
            headers=headers,
            forward_headers=forward_headers,
            allowed_forward_headers=allowed_forward_headers,
            allowed_pass_through_prefixed_headers=allowed_pass_through_prefixed_headers,
            blocked_pass_through_prefixed_headers=effective_blocked_pass_through_prefixed_headers,
        )
        for header_name in list(headers):
            if str(header_name).casefold() == ALPHA_OVERLOAD_PROBE_PLAN_HEADER:
                del headers[header_name]

        if openai_bound_egress:
            for name, value in headers.items():
                normalized = str(name).casefold()
                if (
                    normalized in _OPENAI_PROTECTED_PASSTHROUGH_HEADERS
                    and str(value) != binding_headers.get(normalized)
                ):
                    raise HTTPException(
                        status_code=500,
                        detail="Blocked OpenAI egress: forwarded protected header differs from the binding.",
                    )
            headers = HttpPassThroughEndpointHelpers.canonicalize_openai_protected_headers(
                headers, protected_headers=binding_headers
            )

        # Apply default query parameters if provided, regardless of merge_query_params setting

        # Apply default query parameters if provided, regardless of merge_query_params setting
        if default_query_params or merge_query_params:
            # Determine what to merge based on settings
            request_params = dict(request.query_params) if merge_query_params else {}

            # Create a new URL with the merged query params
            url = url.copy_with(
                query=urlencode(
                    HttpPassThroughEndpointHelpers.get_merged_query_parameters(
                        existing_url=url,
                        request_query_params=request_params,
                        default_query_params=default_query_params,
                    )
                ).encode("ascii")
            )

        requested_query_params: Optional[dict]
        if query_params is not None:
            requested_query_params = query_params
        else:
            requested_query_params = dict(request.query_params) or None
        url = _bind_final_transport_query(
            url=url,
            requested_query_params=requested_query_params,
        )
        HttpPassThroughEndpointHelpers.validate_outgoing_egress(
            url=url,
            headers=headers,
            credential_family=egress_credential_family,
            expected_target_family=expected_target_family,
        )

        endpoint_type: EndpointType = HttpPassThroughEndpointHelpers.get_endpoint_type(
            str(url)
        )
        is_native_openai_responses_route = (
            PassThroughStreamingHandler._is_openai_responses_stream(
                endpoint_type=endpoint_type,
                url_route=str(url),
                custom_llm_provider=custom_llm_provider,
            )
        )
        is_xai_responses_wire_owned_route = (
            responses_wire_owned
            and PassThroughStreamingHandler._is_xai_responses_route(
                endpoint_type=endpoint_type,
                url_route=str(url),
                custom_llm_provider=custom_llm_provider,
            )
        )
        if is_native_openai_responses_route:
            # Native success consumers run only from the delivered wire snapshot.
            deferred_success_holder = None

        # Skip body parsing for multipart requests - make_multipart_http_request will handle it
        # But if custom_body is provided (e.g., JSON parsed despite multipart content-type), use it
        is_multipart = (
            HttpPassThroughEndpointHelpers.is_multipart(request)
            and custom_body is None
        )

        if custom_body is not None:
            compiled_wire_body = get_bound_openai_responses_wire_body(
                request,
                custom_body,
            )
            observability_body = (
                getattr(compiled_wire_body, "observability_body", None)
                if compiled_wire_body is not None
                else None
            )
            _parsed_body = (
                copy.deepcopy(observability_body)
                if isinstance(observability_body, dict)
                else (
                    copy.deepcopy(custom_body)
                    if compiled_wire_body is not None
                    else _copy_custom_body_for_passthrough(custom_body)
                )
            )
        elif is_multipart:
            # Don't parse multipart body here - it will be handled by make_multipart_http_request
            _parsed_body = {}
            transport_body_absent = True
        elif raw_body_passthrough:
            raw_body = await request.body()
            _parsed_body = {
                "raw_body_passthrough": True,
                "raw_body_content_type": request.headers.get("content-type"),
                "raw_body_bytes": len(raw_body),
            }
        else:
            _parsed_body = await _read_request_body(request)
        immutable_openai_binding = _build_immutable_openai_binding(
            target_url=url,
            custom_llm_provider=custom_llm_provider,
            egress_credential_family=managed_openai_credential_family,
            expected_target_family=expected_target_family,
            selected_openai_headers=binding_headers,
            request=request,
            request_body=_parsed_body if isinstance(_parsed_body, Mapping) else None,
        )
        codex_managed_responses_route = bool(
            openai_bound_egress
            and immutable_openai_binding.expected_target_family == "codex_oauth"
            and immutable_openai_binding.route_family == "codex_responses"
            and immutable_openai_binding.endpoint_contract == "codex_responses"
            and immutable_openai_binding.expected_account_hash is not None
        )
        native_managed_codex_turn_state_route = bool(
            codex_managed_responses_route and is_native_openai_responses_route
        )
        codex_turn_scope: CodexTurnScope | None = None
        if codex_managed_responses_route:
            # Generic passthrough handling materializes x-pass-* headers even
            # when forward_headers is false. Strip all client-owned state on
            # every managed Codex Responses route; only the native route may
            # re-add a value after durable verification below.
            _strip_managed_codex_turn_state(headers)
        if native_managed_codex_turn_state_route and prompt_cache_producer_enabled():
            # D1-802: freeze the logical prompt-cache identity at native
            # Responses ingress, before candidate selection or retry waits.
            # The first participating history call ID survives alias
            # re-entry, where claim_request_call_id may mint a new row ID.
            # The environment and canonical session scope freeze with it.
            _prompt_cache_canonical_session_id = _session_affinity_mod().resolve_canonical_session_identity(
                request,
                _parsed_body if isinstance(_parsed_body, Mapping) else None,
            )
            ensure_logical_prompt_cache_context(
                request,
                litellm_call_id=litellm_call_id,
                canonical_session_id=(
                    _prompt_cache_canonical_session_id
                    if isinstance(_prompt_cache_canonical_session_id, str)
                    else None
                ),
            )
        if native_managed_codex_turn_state_route:
            # Resolve once from the same parsed body the route uses for its own
            # canonical session identity, and reuse it for apply and record so
            # the two can never disagree about the turn's scope.
            codex_turn_scope = resolve_codex_turn_scope(
                request=request,
                request_body=(_parsed_body if isinstance(_parsed_body, Mapping) else None),
                user_api_key_dict=user_api_key_dict,
            )
            turn_state_received, turn_state_verified = await _apply_managed_codex_turn_state(
                request=request,
                headers=headers,
                immutable_openai_binding=immutable_openai_binding,
                scope=codex_turn_scope,
            )
            record_prompt_cache_turn_state(
                request,
                received=turn_state_received,
                verified=turn_state_verified,
            )
        if openai_bound_egress:
            if egress_credential_family is None:
                egress_credential_family = (
                    immutable_openai_binding.egress_credential_family
                )
            if expected_target_family is None:
                expected_target_family = (
                    immutable_openai_binding.expected_target_family
                )
            request_state = getattr(request, "state", None)
            if request_state is not None:
                setattr(
                    request_state,
                    "aawm_openai_egress_binding_candidate_context",
                    immutable_openai_binding.candidate_context,
                )
        _parsed_body = (
            HttpPassThroughEndpointHelpers._merge_passthrough_logging_metadata(
                parsed_body=_parsed_body,
                passthrough_logging_metadata=passthrough_logging_metadata,
            )
        )
        # XAI-059: continuity is taken from the headers that will be sent,
        # after forwarding and custom-header merge. Only digests are stored.
        # Limited to the native Grok CLI chat-proxy route, not every xAI host.
        _grok_route_metadata = (
            _parsed_body.get("litellm_metadata") if isinstance(_parsed_body, dict) else None
        )
        _grok_route_family = (
            _grok_route_metadata.get("passthrough_route_family")
            if isinstance(_grok_route_metadata, dict)
            else None
        )
        if isinstance(_parsed_body, dict) and (
            _grok_route_family == "grok_cli_chat_proxy"
            or (
                _grok_route_metadata is None
                and str(custom_llm_provider or "").strip().lower() == "xai"
                and str(getattr(url, "host", "") or "").lower() == "cli-chat-proxy.grok.com"
            )
        ):
            _grok_metadata = _grok_route_metadata
            _grok_side_channel = (
                isinstance(_grok_metadata, dict) and _grok_metadata.get("grok_side_channel") is True
            )
            _grok_continuity = record_forwarded_continuity(
                forwarded_headers=headers,
                shaped_body=_parsed_body,
                endpoint=str(url),
                side_channel=_grok_side_channel,
            )
            _parsed_body["litellm_metadata"] = attach_continuity_metadata(
                _grok_metadata if isinstance(_grok_metadata, dict) else None,
                _grok_continuity,
            )
        if isinstance(_parsed_body, dict):
            parsed_metadata = _parsed_body.get("metadata")
            client_metadata = (
                copy.deepcopy(parsed_metadata)
                if isinstance(parsed_metadata, dict)
                else {}
            )
        # OpenAI function tool schema normalization is only relevant for OpenAI-like
        # targets (RR-056 #9). Skip expensive recursive walks for other providers.
        _should_normalize_openai_tools = _should_normalize_openai_function_tool_schemas(
            url=url,
            custom_llm_provider=custom_llm_provider,
            endpoint_type=endpoint_type,
        )
        normalized_tool_schema_count = 0
        _pre_hook_tools_identity: Optional[int] = None
        if _should_normalize_openai_tools:
            if isinstance(_parsed_body, dict):
                _pre_hook_tools_identity = id(_parsed_body.get("tools"))
            normalized_tool_schema_count = (
                _normalize_openai_function_tool_schemas_in_body(_parsed_body)
            )
        if normalized_tool_schema_count > 0 and isinstance(_parsed_body, dict):
            metadata = _parsed_body.get("litellm_metadata")
            if isinstance(metadata, dict):
                metadata["openai_function_tool_schema_fix_count"] = (
                    metadata.get("openai_function_tool_schema_fix_count", 0)
                    + normalized_tool_schema_count
                )
        masked_headers = HttpPassThroughEndpointHelpers.get_masked_passthrough_headers(
            headers=headers
        )
        verbose_proxy_logger.debug(
            "Pass through endpoint sending request to \nURL {}\nheaders: {}\nbody: {}\n".format(
                url, masked_headers, _parsed_body
            )
        )

        ### COLLECT GUARDRAILS FOR PASSTHROUGH ENDPOINT ###
        # Passthrough endpoints are opt-in only for guardrails
        # When enabled, collect guardrails from org/team/key levels + passthrough-specific
        guardrails_to_run = PassthroughGuardrailHandler.collect_guardrails(
            user_api_key_dict=user_api_key_dict,
            passthrough_guardrails_config=guardrails_config,
        )

        # Add guardrails to metadata if any should run
        if guardrails_to_run and len(guardrails_to_run) > 0:
            if _parsed_body is None:
                _parsed_body = {}
            if "metadata" not in _parsed_body:
                _parsed_body["metadata"] = {}
            _parsed_body["metadata"]["guardrails"] = guardrails_to_run
            verbose_proxy_logger.debug(
                f"Added guardrails to passthrough request metadata: {guardrails_to_run}"
            )

        ## LOGGING OBJECT ## - initialize before pre_call_hook so guardrails can access it
        logging_obj = Logging(
            model="unknown",
            messages=None,
            stream=False,
            call_type="pass_through_endpoint",
            start_time=start_time,
            litellm_call_id=litellm_call_id,
            function_id="1245",
        )

        # Store passthrough guardrails config on logging_obj for field targeting
        logging_obj.passthrough_guardrails_config = guardrails_config

        # Store logging_obj in data so guardrails can access it
        if _parsed_body is None:
            _parsed_body = {}
        _parsed_body["litellm_logging_obj"] = logging_obj

        ### CALL HOOKS ### - modify incoming data / reject request before calling the model
        body_before_hooks = _parsed_body
        _parsed_body = await wait_for(
            "request_hooks",
            proxy_logging_obj.pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                data=_parsed_body,
                call_type="pass_through_endpoint",
            ),
        )
        if transport_body_absent and isinstance(_parsed_body, dict):
            # Metadata-only edits to the original hook envelope do not replace
            # the multipart body. A replacement mapping, a cleared envelope, or
            # provider fields authored in place are authoritative JSON.
            transport_body_absent = (
                _parsed_body is body_before_hooks
                and "litellm_logging_obj" in _parsed_body
                and all(key in all_litellm_params for key in _parsed_body)
            )
        # The logging object was injected only for pre-call-hook ownership.
        # Its callback-visible body and litellm-params lifetime ends here.
        if isinstance(_parsed_body, dict):
            _parsed_body.pop("litellm_logging_obj", None)
        # Second normalize pass only when pre_call_hook rewrote the tools object
        # (RR-056 #9). In-place first-pass fixes are already complete; skip when
        # hooks left tools identity unchanged or tools are absent.
        _tools_after_hook = (
            _parsed_body.get("tools") if isinstance(_parsed_body, dict) else None
        )
        _tools_rewritten_by_hook = (
            isinstance(_tools_after_hook, list)
            and id(_tools_after_hook) != _pre_hook_tools_identity
        )
        if (
            _should_normalize_openai_tools
            and isinstance(_parsed_body, dict)
            and isinstance(_tools_after_hook, list)
            and _tools_rewritten_by_hook
        ):
            normalized_tool_schema_count = (
                _normalize_openai_function_tool_schemas_in_body(_parsed_body)
            )
            if normalized_tool_schema_count > 0:
                metadata = _parsed_body.get("litellm_metadata")
                if isinstance(metadata, dict):
                    metadata["openai_function_tool_schema_fix_count"] = (
                        metadata.get("openai_function_tool_schema_fix_count", 0)
                        + normalized_tool_schema_count
                    )
        # Validation walk (RR-056 #9): skip when first normalization fixed zero
        # schemas and pre_call_hook left tools identity unchanged — nothing new
        # to re-scan. Re-check only if tools were rewritten or we applied fixes.
        if (
            _should_normalize_openai_tools
            and isinstance(_tools_after_hook, list)
            and (_tools_rewritten_by_hook or normalized_tool_schema_count > 0)
        ):
            invalid_openai_tool_schemas = _collect_invalid_openai_function_tool_schemas(
                _parsed_body
            )
            if invalid_openai_tool_schemas:
                verbose_proxy_logger.warning(
                    "Pass-through request still contains invalid OpenAI function tool schemas for target=%s invalid_tools=%s",
                    str(url),
                    invalid_openai_tool_schemas[:10],
                )

        # Compile only after schema normalization, guardrail metadata, and the
        # pre-call hook have finished mutating the observability body. The
        # resulting immutable payload is the object handed to HTTPX.
        if (
            isinstance(_parsed_body, dict)
            and _is_openai_responses_function_name_target(
                url=url,
                custom_llm_provider=custom_llm_provider,
            )
        ):
            from .aawm_adapter_runtime.openai_responses_body import (
                bind_openai_responses_wire_body,
                compile_openai_responses_wire_body,
            )
            from .aawm_request_policy.codex_tool_policy import (
                _drop_unsupported_codex_request_params_from_request_body,
            )

            body_stream = (
                bool(_parsed_body["stream"])
                if "stream" in _parsed_body
                else (bool(stream) if stream is not None else None)
            )
            body_store = (
                _parsed_body.get("store")
                if isinstance(_parsed_body.get("store"), bool)
                else None
            )
            session_identity = _session_affinity_mod().resolve_canonical_session_identity(
                request,
                _parsed_body,
            )
            compiled_wire_body = compile_openai_responses_wire_body(
                _parsed_body,
                request=request,
                resolved_model=(
                    _parsed_body.get("model")
                    if isinstance(_parsed_body.get("model"), str)
                    else None
                ),
                client_stream=body_stream,
                store=body_store,
                url=url,
                egress_credential_family=egress_credential_family or "openai",
                custom_llm_provider=custom_llm_provider,
                expected_target_family=expected_target_family or "openai",
                endpoint=str(url),
                session_identity=session_identity,
                client_metadata=client_metadata,
                drop_codex_request_params_fn=(
                    _drop_unsupported_codex_request_params_from_request_body
                ),
            )
            bind_openai_responses_wire_body(request, compiled_wire_body)

        stream_read_timeout_policy = _resolve_aawm_passthrough_stream_read_timeout_policy()
        async_client_obj = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.PassThroughEndpoint,
            params={"timeout": stream_read_timeout_policy.timeout},
        )
        async_client = async_client_obj.client
        _cleaned_headers = HttpPassThroughEndpointHelpers.get_masked_passthrough_headers(
            headers=clean_headers(request.headers)
        )
        passthrough_logging_payload = PassthroughStandardLoggingPayload(
            url=str(url),
            request_body=_parsed_body,
            request_method=getattr(request, "method", None),
            cost_per_request=cost_per_request,
            request_headers=_cleaned_headers,
        )
        kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
            user_api_key_dict=user_api_key_dict,
            _parsed_body=_parsed_body,
            passthrough_logging_payload=passthrough_logging_payload,
            litellm_call_id=litellm_call_id,
            request=request,
            logging_obj=logging_obj,
            compiled_wire_body=compiled_wire_body,
            transport_body_absent=transport_body_absent,
        )
        operational_request_token = _set_operational_passthrough_request(request)
        _bind_operational_passthrough_request_to_logging_obj(logging_obj)
        _set_passthrough_stream_timeout_metadata(
            kwargs=kwargs,
            policy=stream_read_timeout_policy,
        )
        provider_bound_body = _provider_bound_body_from_kwargs(kwargs)
        compiled_wire_body = (
            get_bound_openai_responses_wire_body(request, provider_bound_body)
            or compiled_wire_body
        )
        if compiled_wire_body is not None:
            responses_function_name_rewrite = (
                compiled_wire_body.function_name_rewrite
            )
        elif _is_openai_responses_function_name_target(
            url=url,
            custom_llm_provider=custom_llm_provider,
        ):
            from .aawm_adapter_runtime.codex_collaboration_dispatch import (
                build_codex_collaboration_wire_aliases,
                collect_codex_collaboration_advertised_tool_names,
                get_bound_codex_collaboration_tool_identities,
            )

            collaboration_aliases = build_codex_collaboration_wire_aliases(
                get_bound_codex_collaboration_tool_identities(request),
                reserved_names=collect_codex_collaboration_advertised_tool_names(
                    provider_bound_body
                ),
            )
            responses_function_name_rewrite = sanitize_responses_function_names(
                provider_bound_body,
                forced_identity_rewrites={
                    alias.original: alias.upstream_name
                    for alias in collaboration_aliases
                },
            )
            if responses_function_name_rewrite.changed:
                provider_bound_body = responses_function_name_rewrite.body
        local_prepare_completed_at = datetime.now()
        local_prepare_ms = _record_passthrough_duration(
            kwargs,
            metric_key="aawm_local_prepare_ms",
            span_name="proxy.pre_send_prepare",
            start_time=start_time,
            end_time=local_prepare_completed_at,
            span_metadata={"stage": "pre_send_prepare"},
        )

        passthrough_metadata = _ensure_passthrough_metadata(kwargs)
        passthrough_metadata["aawm_passthrough_endpoint_type"] = endpoint_type.value
        if (
            responses_function_name_rewrite is not None
            and responses_function_name_rewrite.changed
        ):
            _record_responses_function_name_diagnostics(
                passthrough_metadata,
                responses_function_name_rewrite,
            )
        _merge_passthrough_request_shape_metadata(
            passthrough_metadata,
            request=request,
            parsed_body=_parsed_body,
            provider_bound_body=provider_bound_body,
        )
        canonical_session_identity = _session_affinity_mod().resolve_canonical_session_identity(
            request,
            _parsed_body if isinstance(_parsed_body, dict) else None,
        )
        if canonical_session_identity is not None:
            codex_session_id = canonical_session_identity
            base = _session_affinity_mod().get_request_codex_memory_consolidation_base_session_identity(
                request,
            )
            if base is not None:
                codex_session_id = base
            passthrough_metadata["codex_session_id"] = codex_session_id
            if is_xai_responses_wire_owned_route:
                passthrough_metadata["canonical_thread_id"] = codex_session_id
        output_guard_extra_metadata: Dict[str, Any] = {}
        if isinstance(passthrough_logging_metadata, dict):
            output_guard_extra_metadata.update(passthrough_logging_metadata)
        output_guard_extra_metadata.update(passthrough_metadata)
        output_guard_request_context = output_guard_context_from_passthrough(
            ingress_path=str(getattr(getattr(request, "url", None), "path", "") or ""),
            method=str(getattr(request, "method", None) or "POST"),
            custom_llm_provider=custom_llm_provider,
            egress_credential_family=egress_credential_family,
            request_body=_parsed_body if isinstance(_parsed_body, dict) else None,
            extra_metadata=output_guard_extra_metadata,
        )
        error_log_context = _build_passthrough_error_log_context(
            request=request,
            url=url,
            parsed_body=_parsed_body,
            kwargs=kwargs,
            passthrough_logging_metadata=passthrough_logging_metadata,
            final_headers=headers,
            custom_headers=route_custom_headers,
            custom_llm_provider=custom_llm_provider,
            status_code=None,
            litellm_call_id=litellm_call_id,
        )
        try:
            emit_aawm_route_access_log(
                request=request,
                target=url,
                request_body=_parsed_body,
                kwargs=kwargs,
                provider_bound_body=provider_bound_body,
            )
        except Exception:
            verbose_proxy_logger.debug(
                "Failed to emit AAWM route access log",
                exc_info=True,
            )

        # Store custom_llm_provider in kwargs and logging object if provided
        if custom_llm_provider:
            logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
            logging_obj.model_call_details["litellm_params"] = kwargs.get(
                "litellm_params", {}
            )

        # done for supporting 'parallel_request_limiter.py' with pass-through endpoints
        logging_obj.update_environment_variables(
            model="unknown",
            user="unknown",
            optional_params={},
            litellm_params=kwargs["litellm_params"],
            call_type="pass_through_endpoint",
        )
        logging_obj.model_call_details["litellm_call_id"] = litellm_call_id

        try:
            from litellm.proxy.aawm_session_transfer.hooks import (
                build_transfer_identity,
                publish_transfer_phase,
                publish_transfer_terminal,
            )

            _transfer_identity = build_transfer_identity(
                request=request,
                request_body=(
                    (
                        {
                            **_parsed_body,
                            "model": immutable_openai_binding.expected_model,
                        }
                        if immutable_openai_binding.expected_model is not None
                        else _parsed_body
                    )
                    if isinstance(_parsed_body, dict)
                    else None
                ),
                logging_obj=logging_obj,
                kwargs=kwargs,
                litellm_call_id=litellm_call_id,
                url_route=str(url) if url is not None else None,
                custom_llm_provider=custom_llm_provider,
                stream_path="pass_through",
            )
            if deferred_success_holder is not None:
                async def _finalize_deferred_failure(phase: str) -> None:
                    if _transfer_identity:
                        await publish_transfer_terminal(
                            _transfer_identity, phase
                        )

                deferred_success_holder.set_failure_finalizer(
                    _finalize_deferred_failure
                )
            await publish_transfer_phase(_transfer_identity, "request_received")
            await publish_transfer_phase(_transfer_identity, "request_preparing")
        except Exception:
            verbose_proxy_logger.debug(
                "Failed to publish session-transfer request phase",
                exc_info=True,
            )

        logging_url = str(url)

        _record_grok_billing_passthrough_request_contract(
            request=request,
            url=url,
            headers=headers,
            requested_query_params=requested_query_params,
            metadata=passthrough_metadata,
            custom_llm_provider=custom_llm_provider,
        )

        request_observability_envelope = (
            _build_passthrough_request_observability_envelope(_parsed_body)
        )
        passthrough_logging_input = request_observability_envelope.logging_input
        logging_obj.update_messages(passthrough_logging_input)

        logging_obj.pre_call(
            input=passthrough_logging_input,
            api_key="",
            additional_args={
                "complete_input_dict": request_observability_envelope.complete_input_dict,
                "api_base": str(logging_url),
                "headers": masked_headers,
            },
        )
        stream = (
            HttpPassThroughEndpointHelpers._update_stream_param_based_on_request_body(
                parsed_body=_parsed_body,
                stream=stream,
            )
        )
        use_json_egress = _is_json_passthrough_egress(
            request=request,
            raw_body=raw_body,
            provider_bound_body=provider_bound_body,
        )
        if isinstance(provider_bound_body, dict) and compiled_wire_body is None:
            _watermark_metadata = _ensure_passthrough_metadata(kwargs)
            _litellm_metadata = provider_bound_body.get("litellm_metadata")
            if not isinstance(_litellm_metadata, dict):
                _litellm_metadata = None
            _watermark_intake = None
            try:
                _watermark_intake = getattr(
                    getattr(request, "state", None), "watermark_intake", None
                )
            except Exception:
                _watermark_intake = None
            _watermark_egress = apply_request_watermark_egress(
                body=provider_bound_body,
                intake=_watermark_intake,
                config=_get_runtime_text_watermark_config(),
                endpoint=_watermark_endpoint_from_path(
                    url,
                    getattr(getattr(request, "url", None), "path", None),
                ),
                direction="request",
                metadata=_watermark_metadata,
                litellm_metadata=_litellm_metadata,
            )
            if isinstance(getattr(_watermark_egress, "body", None), dict):
                provider_bound_body = _watermark_egress.body
                litellm_params = (
                    kwargs.get("litellm_params") if isinstance(kwargs, dict) else None
                )
                if isinstance(litellm_params, dict):
                    proxy_server_request = litellm_params.get("proxy_server_request")
                    if isinstance(proxy_server_request, dict):
                        proxy_server_request["body"] = provider_bound_body
            watermark_input_audit = getattr(_watermark_egress, "audit", None)
            if watermark_input_audit is not None:
                _watermark_metadata["watermark_input_audit"] = watermark_input_audit

        openai_call_ledger = get_or_create_openai_provider_call_ledger(
            request,
            custom_llm_provider=custom_llm_provider,
            target=url,
        )
        openai_send_request_fn: Optional[
            Callable[[httpx.Request, bool], Awaitable[httpx.Response]]
        ] = None

        async def _retire_openai_precommit_response(
            response: Optional[httpx.Response],
            *,
            wrapper_response: Optional[httpx.Response] = None,
        ) -> bool:
            """Close wrappers and positively record successful raw retirement.

            A wrapper may close the HTTPX response before surfacing a stream
            close error. HTTPX marks that response closed before awaiting its
            stream, so a later raw-response close can be a no-op; retain the
            wrapper failure rather than recording that no-op as successful.
            """

            wrapper_close_failed = False
            if wrapper_response is not None and wrapper_response is not response:
                try:
                    await wait_for(
                        "resource_cleanup",
                        wrapper_response.aclose(),
                    )
                except BaseException:
                    wrapper_close_failed = True
                    verbose_proxy_logger.debug(
                        "Failed to close OpenAI precommit response wrapper",
                        exc_info=True,
                    )
            if response is None:
                if wrapper_close_failed:
                    request.state.aawm_openai_precommit_retirement_failed = True
                    request.state.aawm_openai_precommit_retirement_state = "failed"
                    return False
                if (
                    getattr(
                        request.state,
                        "aawm_openai_precommit_retirement_state",
                        None,
                    )
                    == "failed"
                ):
                    return False
                request.state.aawm_openai_precommit_retirement_failed = False
                request.state.aawm_openai_precommit_retirement_state = (
                    "not_applicable"
                )
                return True
            closed = not wrapper_close_failed
            try:
                await wait_for("resource_cleanup", response.aclose())
            except BaseException:
                closed = False
                verbose_proxy_logger.debug(
                    "Failed to close OpenAI precommit response",
                    exc_info=True,
                )
            finally:
                clear_active_upstream_response(request, response=response)
            if closed:
                request.state.aawm_openai_precommit_retirement_failed = False
                request.state.aawm_openai_precommit_retirement_state = "retired"
            else:
                request.state.aawm_openai_precommit_retirement_failed = True
                request.state.aawm_openai_precommit_retirement_state = "failed"
            return closed

        async def _record_retired_openai_precommit_response() -> None:
            """Record authoritative retirement after a real response was closed."""

            if (
                getattr(
                    request.state,
                    "aawm_openai_precommit_retirement_state",
                    None,
                )
                == "failed"
            ):
                return
            request.state.aawm_openai_precommit_retirement_failed = False
            request.state.aawm_openai_precommit_retirement_state = "retired"

        def _authorize_openai_capacity_retry(
            failure: Exception,
            response: Optional[httpx.Response],
        ) -> None:
            failure_origin: Mapping[str, Any] = {}

            def _record_authorization(
                *,
                authorization_result: str,
                denial_reason: Optional[str] = None,
                error_class: Optional[str] = None,
                classification: Optional[str] = None,
                retryable: Optional[bool] = None,
                classification_reason: Optional[str] = None,
                classification_status_code: Optional[int] = None,
            ) -> None:
                _record_openai_raw_retry_event(
                    event_type="openai_capacity_retry_authorization",
                    event_stage="authorization",
                    request=request,
                    kwargs=kwargs,
                    custom_llm_provider=custom_llm_provider,
                    litellm_call_id=litellm_call_id,
                    failure=failure,
                    response=response,
                    failure_origin=failure_origin,
                    classification_status_code=classification_status_code,
                    error_class=error_class,
                    classification=classification,
                    retryable=retryable,
                    classification_reason=classification_reason,
                    authorization_result=authorization_result,
                    authorization_denial_reason=denial_reason,
                    diagnostic_enabled=True,
                )

            if openai_call_ledger is None or capacity_retry_coordinator is None:
                return
            failure_origin = _ensure_openai_raw_retry_failure_origin(
                failure,
                request=request,
                response=response,
            )
            if isinstance(failure, ResponsesStreamPreCommitFailure):
                failure_error_class = failure.error_class
                failure_classification = failure.classification
                failure_retryable = failure.retryable
                failure_classification_status_code = None
            else:
                if getattr(failure, "_aawm_provider_returned", False) is not True:
                    _record_authorization(
                        authorization_result="denied",
                        denial_reason="provider_provenance_missing",
                    )
                    return
                failure_status_code = _extract_exception_status_code(failure)
                raw_http_classification = _classify_passthrough_raw_http_error(
                    failure,
                    status_code=failure_status_code,
                    request=request,
                    kwargs=kwargs,
                    custom_llm_provider=custom_llm_provider,
                    litellm_call_id=litellm_call_id,
                    event_stage="authorization_classification",
                    diagnostic_enabled=True,
                )
                if raw_http_classification is None:
                    _record_authorization(
                        authorization_result="denied",
                        denial_reason="raw_classification_unavailable",
                    )
                    return
                (
                    failure_error_class,
                    failure_classification,
                    failure_retryable,
                ) = raw_http_classification
                failure_classification_status_code = failure_status_code
            if (
                not failure_retryable
                or failure_error_class not in _RESPONSES_TRANSIENT_CAPACITY_CLASSES
            ):
                _record_authorization(
                    authorization_result="denied",
                    denial_reason=(
                        "classification_not_retryable"
                        if not failure_retryable
                        else "classification_not_capacity"
                    ),
                    error_class=failure_error_class,
                    classification=failure_classification,
                    retryable=failure_retryable,
                    classification_status_code=failure_classification_status_code,
                )
                return
            response_request = (
                getattr(response, "request", None) if response is not None else None
            )
            response_target = getattr(response_request, "url", None) or url
            authorized = openai_call_ledger.authorize_capacity_retry(
                target=response_target,
                candidate_context=current_candidate_context(request),
                deadline_at_monotonic=(
                    capacity_retry_coordinator.deadline_at_monotonic
                ),
            )
            if not authorized:
                _record_authorization(
                    authorization_result="denied",
                    denial_reason="ledger_rejected",
                    error_class=failure_error_class,
                    classification=failure_classification,
                    retryable=failure_retryable,
                    classification_status_code=failure_classification_status_code,
                )
                return
            request_state = getattr(request, "state", None)
            if request_state is not None:
                setattr(
                    request_state,
                    "aawm_openai_send_ledger_snapshot",
                    get_request_provider_call_ledger_snapshot(request),
                )
            _record_authorization(
                authorization_result="authorized",
                error_class=failure_error_class,
                classification=failure_classification,
                retryable=failure_retryable,
                classification_status_code=failure_classification_status_code,
            )

        def _classify_json_responses_precommit_failure(
            response_body: Any,
            *,
            codex_managed_route: bool = False,
        ) -> Optional[ResponsesStreamPreCommitFailure]:
            if not isinstance(response_body, dict):
                return None
            nested_response = response_body.get("response")
            response_payloads = [response_body]
            if isinstance(nested_response, dict):
                response_payloads.append(nested_response)
            if not any(
                str(payload.get("status") or "").strip().lower() == "failed"
                for payload in response_payloads
            ):
                return None
            for payload in response_payloads:
                output = payload.get("output")
                if isinstance(output, list) and output:
                    return None
                if output not in (None, "", []):
                    return None
                output_text = payload.get("output_text")
                if isinstance(output_text, str) and output_text.strip():
                    return None
            error_payload = (
                PassThroughStreamingHandler._extract_responses_stream_error_payload(
                    "response.failed",
                    response_body,
                )
            )
            if error_payload is None:
                return None
            failure = PassThroughStreamingHandler._build_responses_pre_commit_failure(
                error_payload=error_payload,
                event_type="response.failed",
                openai_alpha_capacity_retry_enabled=True,
                codex_managed_route=codex_managed_route,
            )
            if (
                not failure.retryable
                or failure.error_class not in _RESPONSES_TRANSIENT_CAPACITY_CLASSES
            ):
                return None
            return failure

        if openai_call_ledger is not None:

            def _selected_openai_model() -> Optional[str]:
                return immutable_openai_binding.expected_model

            def current_openai_selected_account() -> dict[str, Any]:
                return immutable_openai_binding.account_context

            def _candidate_scoped_openai_failover_context(
                expected_model: Optional[str],
            ) -> Optional[dict[str, Any]]:
                if not immutable_openai_binding.protected_openai_headers or not expected_model:
                    return None
                state = getattr(request, "state", None)
                if state is None:
                    return None
                candidate = immutable_openai_binding.candidate_context
                selected_context = current_openai_selected_account()
                if selected_context.get("account_hash"):
                    candidate.setdefault(
                        "codex_oauth_account_hash",
                        selected_context.get("account_hash"),
                    )
                if selected_context.get("lane_key"):
                    candidate.setdefault(
                        "codex_oauth_lane_key",
                        selected_context.get("lane_key"),
                    )
                try:
                    from .aawm_alias_routing import selection as _selection

                    context = (
                        _selection._get_codex_oauth_request_local_failover_context(
                            request,
                            candidate=candidate,
                        )
                    )
                except Exception:
                    return None
                if (
                    not isinstance(context, Mapping)
                    or context.get("portable_replay") is not True
                ):
                    return None
                return dict(context)

            def _openai_portable_transition_authority(
                expected_model: Optional[str],
            ) -> Optional[dict[str, Any]]:
                context = _candidate_scoped_openai_failover_context(
                    expected_model
                )
                if context is None:
                    return None
                state = getattr(request, "state", None)
                pending = getattr(
                    state,
                    "_aawm_native_openai_responses_affinity_commitment",
                    None,
                )
                if not isinstance(pending, dict):
                    return None
                transition = pending.get("canonical_owner_transition")
                if not isinstance(transition, Mapping):
                    return None
                selected_context = current_openai_selected_account()
                failover_ordinal = transition.get("failover_ordinal")
                if (
                    transition.get("authorization")
                    != "codex_oauth_portable_account_failover"
                    or isinstance(failover_ordinal, bool)
                    or not isinstance(failover_ordinal, int)
                    or failover_ordinal != 1
                ):
                    return None
                source_owner_id = transition.get("source_owner_id")
                source_attributes = transition.get("source_attributes")
                destination_attributes = transition.get(
                    "destination_attributes"
                )
                if (
                    not isinstance(source_owner_id, str)
                    or not source_owner_id.strip()
                    or not isinstance(source_attributes, Mapping)
                    or not isinstance(destination_attributes, Mapping)
                ):
                    return None
                source_account_hash = source_attributes.get("account_hash")
                prior_account_hash = context.get("prior_account_hash")
                if (
                    prior_account_hash is not None
                    and str(source_account_hash or "") != str(prior_account_hash)
                ):
                    return None
                for context_key, attribute_key in (
                    ("account_label", "account_label"),
                    ("account_hash", "account_hash"),
                    ("lane_key", "account_lane"),
                ):
                    current_value = selected_context.get(context_key)
                    destination_value = destination_attributes.get(attribute_key)
                    if (
                        current_value is not None
                        and destination_value is not None
                        and str(current_value) != str(destination_value)
                    ):
                        return None
                for attributes in (source_attributes, destination_attributes):
                    if str(attributes.get("model") or "") != str(
                        expected_model
                    ):
                        return None
                if not transition.get("session_identity"):
                    return None
                return {
                    "context": context,
                    "transition": dict(transition),
                }

            def _strict_managed_openai_owner_enabled(
                expected_model: Optional[str],
            ) -> bool:
                if not immutable_openai_binding.protected_openai_headers or not expected_model:
                    return False
                state = getattr(request, "state", None)
                if state is None:
                    return False
                return (
                    _openai_portable_transition_authority(expected_model)
                    is None
                )

            def _build_final_openai_owner_attributes(
                *,
                model: str,
                account_context: Mapping[str, Any],
            ) -> dict[str, Any]:
                if account_context != immutable_openai_binding.account_context:
                    raise HTTPException(
                        status_code=500,
                        detail=(
                            "Blocked OpenAI egress: ownership context differs "
                            "from the immutable server-selected binding."
                        ),
                    )
                return _build_immutable_openai_owner_attributes(
                    request,
                    model=model,
                    egress_credential_family=egress_credential_family,
                    expected_target_family=expected_target_family,
                    openai_binding=immutable_openai_binding,
                )

            def _validate_final_openai_binding(
                prepared_request: httpx.Request,
            ) -> tuple[Optional[str], dict[str, Any], Optional[str], bool]:
                return _validate_immutable_openai_binding(
                    prepared_request,
                    request=request,
                    expected_url=url,
                    custom_llm_provider=(
                        immutable_openai_binding.custom_llm_provider
                    ),
                    egress_credential_family=(
                        immutable_openai_binding.egress_credential_family
                    ),
                    expected_target_family=(
                        immutable_openai_binding.expected_target_family
                    ),
                    selected_openai_headers=(
                        immutable_openai_binding.protected_openai_headers
                    ),
                    openai_bound_egress=openai_bound_egress,
                    openai_binding=immutable_openai_binding,
                )

            def _openai_owner_attributes_exact(
                left: Mapping[str, Any],
                right: Mapping[str, Any],
            ) -> bool:
                session_affinity = _session_affinity_mod()
                core_builder = getattr(
                    session_affinity,
                    "_core_owner_attributes",
                    None,
                )
                attribute_builder = getattr(
                    session_affinity,
                    "build_session_owner_attributes",
                    None,
                )
                if not callable(core_builder) or not callable(
                    attribute_builder
                ):
                    return False
                left_core = dict(core_builder(attribute_builder(extra=left)))
                right_core = dict(core_builder(attribute_builder(extra=right)))
                if set(left_core) != set(right_core):
                    return False
                return all(
                    str(left_core[key]) == str(right_core[key])
                    for key in left_core
                )

            def _raise_openai_portable_owner_validation_failure(
                *,
                session_identity: Optional[str],
                cache_key: Optional[str],
                owner_record: Optional[Mapping[str, Any]],
                owner_id: Optional[str],
                reason: str,
                model: Optional[str],
                candidate: Optional[Mapping[str, Any]],
            ) -> None:
                session_affinity = _session_affinity_mod()
                guard = session_affinity.SessionOwnerGuardResult(
                    decision=(
                        session_affinity.SessionOwnerGuardDecision.REDISPATCH_REQUIRED
                    ),
                    session_identity=session_identity,
                    cache_key=cache_key,
                    owner_id=owner_id,
                    owner_record=(
                        dict(owner_record)
                        if isinstance(owner_record, Mapping)
                        else None
                    ),
                    mismatch_reason=reason,
                    provenance=session_affinity.build_session_owner_provenance(
                        session_identity=session_identity,
                        decision=(
                            session_affinity.SessionOwnerGuardDecision.REDISPATCH_REQUIRED.value
                        ),
                        owner_record=owner_record,
                        owner_id=owner_id,
                        mismatch_reason=reason,
                        cache_key=cache_key,
                    ),
                )
                session_affinity.raise_session_owner_redispatch_required(
                    session_identity=session_identity,
                    guard=guard,
                    alias_model=model,
                    candidate=candidate,
                    failure_phase="session_owner_openai_portable_final_send",
                    request=request,
                )

            async def _validate_openai_portable_owner_transition(
                authority: Mapping[str, Any],
                *,
                model: str,
                account_context: Mapping[str, Any],
            ) -> str:
                session_affinity = _session_affinity_mod()
                transition = authority.get("transition")
                if not isinstance(transition, Mapping):
                    _raise_openai_portable_owner_validation_failure(
                        session_identity=None,
                        cache_key=None,
                        owner_record=None,
                        owner_id=None,
                        reason=(
                            "session_owner: portable transition authority "
                            "is missing"
                        ),
                        model=model,
                        candidate=None,
                    )
                source_owner_id = str(
                    transition.get("source_owner_id") or ""
                ).strip()
                source_attributes = transition.get("source_attributes")
                destination_attributes = transition.get(
                    "destination_attributes"
                )
                if (
                    not source_owner_id
                    or not isinstance(source_attributes, Mapping)
                    or not isinstance(destination_attributes, Mapping)
                ):
                    _raise_openai_portable_owner_validation_failure(
                        session_identity=transition.get("session_identity"),
                        cache_key=None,
                        owner_record=None,
                        owner_id=None,
                        reason=(
                            "session_owner: portable transition authority "
                            "is incomplete"
                        ),
                        model=model,
                        candidate=destination_attributes
                        if isinstance(destination_attributes, Mapping)
                        else None,
                    )
                destination_owner_id = session_affinity.build_session_owner_id(
                    attributes=destination_attributes
                )
                current_attributes = _build_final_openai_owner_attributes(
                    model=model,
                    account_context=account_context,
                )
                if not _openai_owner_attributes_exact(
                    current_attributes,
                    destination_attributes,
                ):
                    _raise_openai_portable_owner_validation_failure(
                        session_identity=transition.get("session_identity"),
                        cache_key=None,
                        owner_record=None,
                        owner_id=None,
                        reason=(
                            "session_owner: portable transition destination "
                            "does not match the selected OpenAI candidate"
                        ),
                        model=model,
                        candidate=destination_attributes,
                    )
                request_body: dict[str, Any] = (
                    _parsed_body
                    if isinstance(_parsed_body, dict)
                    else (
                        provider_bound_body
                        if isinstance(provider_bound_body, dict)
                        else {}
                    )
                )
                session_identity = session_affinity.resolve_canonical_session_identity(
                    request,
                    request_body,
                    session_identity=transition.get("session_identity"),
                )
                get_owner_record = getattr(
                    session_affinity,
                    "get_session_owner_record",
                    None,
                )
                if not callable(get_owner_record) or session_identity is None:
                    _raise_openai_portable_owner_validation_failure(
                        session_identity=session_identity,
                        cache_key=None,
                        owner_record=None,
                        owner_id=None,
                        reason=(
                            "session_owner: portable transition canonical "
                            "identity is unavailable"
                        ),
                        model=model,
                        candidate=destination_attributes,
                    )

                owner_record, cache_key, owner_error = await get_owner_record(
                    session_identity=session_identity,
                    request=request,
                    wait_for_foreign_reservation=False,
                )
                actual_owner_id = (
                    str(owner_record.get("owner") or "").strip()
                    if isinstance(owner_record, Mapping)
                    else ""
                )
                if owner_error is not None:
                    _raise_openai_portable_owner_validation_failure(
                        session_identity=session_identity,
                        cache_key=cache_key,
                        owner_record=owner_record,
                        owner_id=actual_owner_id or None,
                        reason=(
                            "session_owner: portable transition owner "
                            "lookup failed"
                        ),
                        model=model,
                        candidate=destination_attributes,
                    )
                if not isinstance(owner_record, Mapping):
                    _raise_openai_portable_owner_validation_failure(
                        session_identity=session_identity,
                        cache_key=cache_key,
                        owner_record=owner_record,
                        owner_id=None,
                        reason=(
                            "session_owner: portable transition owner "
                            "is missing"
                        ),
                        model=model,
                        candidate=destination_attributes,
                    )
                record_state_fn = getattr(
                    session_affinity,
                    "_record_state",
                    lambda record: record.get("state"),
                )
                if record_state_fn(owner_record) != "owned":
                    _raise_openai_portable_owner_validation_failure(
                        session_identity=session_identity,
                        cache_key=cache_key,
                        owner_record=owner_record,
                        owner_id=actual_owner_id or None,
                        reason=(
                            "session_owner: portable transition owner "
                            "is not established"
                        ),
                        model=model,
                        candidate=destination_attributes,
                    )
                owner_attributes = getattr(
                    session_affinity,
                    "_owner_attributes",
                    lambda record: {},
                )(owner_record)
                if (
                    actual_owner_id == source_owner_id
                    and _openai_owner_attributes_exact(
                        owner_attributes,
                        source_attributes,
                    )
                ):
                    return "source"
                if (
                    actual_owner_id == destination_owner_id
                    and _openai_owner_attributes_exact(
                        owner_attributes,
                        destination_attributes,
                    )
                ):
                    return "destination"
                _raise_openai_portable_owner_validation_failure(
                    session_identity=session_identity,
                    cache_key=cache_key,
                    owner_record=owner_record,
                    owner_id=actual_owner_id or None,
                    reason=(
                        "session_owner: portable transition owner is "
                        "outside the authorized source/destination"
                    ),
                    model=model,
                    candidate=destination_attributes,
                )
                raise AssertionError("unreachable")

            async def _send_prepared_openai_request(  # noqa: PLR0915
                prepared_request: httpx.Request,
                send_stream: bool,
            ) -> httpx.Response:
                from litellm.proxy.pass_through_endpoints.aawm_alias_routing.alpha_probe_control import (
                    build_alpha_overload_probe_receipt,
                    build_synthetic_overload_response,
                    claim_alpha_overload_slot,
                    get_alpha_overload_probe_receipts,
                    get_alpha_overload_probe_control,
                )

                ensure_openai_wire_replay_allowed(
                    request,
                    ledger=openai_call_ledger,
                )
                await close_active_upstream_response(request)
                ensure_openai_wire_replay_allowed(
                    request,
                    ledger=openai_call_ledger,
                )
                request_state = getattr(request, "state", None)
                reason = (
                    getattr(
                        request_state,
                        "aawm_openai_send_reason",
                        None,
                    )
                    if request_state is not None
                    else None
                )
                ledger_calls_before = openai_call_ledger.snapshot().get(
                    "logical_provider_calls"
                )
                if (
                    isinstance(ledger_calls_before, int)
                    and not isinstance(ledger_calls_before, bool)
                    and ledger_calls_before >= 1
                ):
                    retirement_state = getattr(
                        request.state,
                        "aawm_openai_precommit_retirement_state",
                        None,
                    )
                    if retirement_state not in {"retired", "not_applicable"}:
                        raise RuntimeError(
                            "OpenAI precommit response retirement is required "
                            "before another provider send"
                        )
                has_prior_provider_send = (
                    isinstance(ledger_calls_before, int)
                    and not isinstance(ledger_calls_before, bool)
                    and ledger_calls_before >= 1
                )
                retirement_state = getattr(
                    request.state,
                    "aawm_openai_precommit_retirement_state",
                    None,
                )
                prior_response_closed = (
                    not has_prior_provider_send
                    or retirement_state in {"retired", "not_applicable"}
                )
                owner_comparison_mode = (
                    "strict_managed_openai"
                    if immutable_openai_binding.protected_openai_headers
                    else "none"
                )
                serialized_model: Optional[str] = (
                    HttpPassThroughEndpointHelpers._get_prepared_openai_model(
                        prepared_request
                    )
                    if immutable_openai_binding.protected_openai_headers
                    else None
                )
                current_selected_account_context: dict[str, Any] = (
                    current_openai_selected_account()
                )
                expected_model: Optional[str] = (
                    _selected_openai_model()
                    if immutable_openai_binding.protected_openai_headers
                    else None
                )
                owner_comparison_result: Optional[str] = None
                protected_headers_match: Optional[bool] = None
                if immutable_openai_binding.protected_openai_headers:
                    prepared_headers = {
                        str(name).casefold(): str(value)
                        for name, value in prepared_request.headers.items()
                    }
                    protected_headers_match = all(
                        prepared_headers.get(str(name).casefold())
                        == str(value)
                        for name, value in immutable_openai_binding.protected_openai_headers.items()
                    )
                try:
                    (
                        serialized_model,
                        current_selected_account_context,
                        expected_model,
                        strict_owner_enabled,
                    ) = _validate_final_openai_binding(prepared_request)
                    strict_owner_enabled = (
                        _strict_managed_openai_owner_enabled(expected_model)
                    )
                    protected_headers_match = (
                        True
                        if immutable_openai_binding.protected_openai_headers
                        else None
                    )
                    portable_transition_authority = (
                        _openai_portable_transition_authority(expected_model)
                        if immutable_openai_binding.protected_openai_headers
                        else None
                    )
                    if not strict_owner_enabled:
                        owner_comparison_mode = (
                            "portable_transition"
                            if portable_transition_authority is not None
                            else (
                                "not_applicable"
                                if immutable_openai_binding.protected_openai_headers
                                else "none"
                            )
                        )
                    # Portable transition authority outranks strict managed
                    # ownership for this send. Keep the guards mutually
                    # exclusive so an authorized failover cannot fall into
                    # strict same-account validation.
                    if (
                        strict_owner_enabled
                        and portable_transition_authority is None
                    ):
                        owner_attributes = (
                            _build_final_openai_owner_attributes(
                                model=serialized_model or expected_model or "",
                                account_context=current_selected_account_context,
                            )
                        )
                        guard = await _session_affinity_mod().ensure_session_owner_guard_for_request(
                            request=request,
                            request_body=(
                                _parsed_body
                                if isinstance(_parsed_body, dict)
                                else (
                                    provider_bound_body
                                    if isinstance(provider_bound_body, dict)
                                    else {}
                                )
                            ),
                            requested_attributes=owner_attributes,
                            alias_model=serialized_model or expected_model,
                            require_exact_attributes=True,
                            strict_managed_openai_owner=True,
                            failure_phase="session_owner_openai_final_send",
                        )
                        owner_comparison_result = getattr(
                            getattr(guard, "decision", None),
                            "value",
                            None,
                        )
                        ensure_openai_wire_replay_allowed(
                            request,
                            ledger=openai_call_ledger,
                        )
                        (
                            serialized_model,
                            current_selected_account_context,
                            _post_guard_expected_model,
                            _post_guard_strict_owner_enabled,
                        ) = _validate_final_openai_binding(prepared_request)
                    elif portable_transition_authority is not None:
                        owner_comparison_result = (
                            await _validate_openai_portable_owner_transition(
                                portable_transition_authority,
                                model=serialized_model or expected_model or "",
                                account_context=current_selected_account_context,
                            )
                        )
                        ensure_openai_wire_replay_allowed(
                            request,
                            ledger=openai_call_ledger,
                        )
                        (
                            serialized_model,
                            current_selected_account_context,
                            _post_guard_expected_model,
                            _post_guard_strict_owner_enabled,
                        ) = _validate_final_openai_binding(prepared_request)
                        post_transition_authority = (
                            _openai_portable_transition_authority(
                                _post_guard_expected_model
                            )
                        )
                        if post_transition_authority is None:
                            _raise_openai_portable_owner_validation_failure(
                                session_identity=(
                                    portable_transition_authority[
                                        "transition"
                                    ].get("session_identity")
                                ),
                                cache_key=None,
                                owner_record=None,
                                owner_id=None,
                                reason=(
                                    "session_owner: portable transition "
                                    "authority changed before send"
                                ),
                                model=(
                                    serialized_model
                                    or _post_guard_expected_model
                                    or ""
                                ),
                                candidate=(
                                    portable_transition_authority[
                                        "transition"
                                    ].get("destination_attributes")
                                ),
                            )
                        if (
                            post_transition_authority.get("transition")
                            != portable_transition_authority.get("transition")
                        ):
                            _raise_openai_portable_owner_validation_failure(
                                session_identity=(
                                    portable_transition_authority[
                                        "transition"
                                    ].get("session_identity")
                                ),
                                cache_key=None,
                                owner_record=None,
                                owner_id=None,
                                reason=(
                                    "session_owner: portable transition "
                                    "authority changed before send"
                                ),
                                model=(
                                    serialized_model
                                    or _post_guard_expected_model
                                    or ""
                                ),
                                candidate=(
                                    portable_transition_authority[
                                        "transition"
                                    ].get("destination_attributes")
                                ),
                            )
                    else:
                        owner_comparison_result = (
                            "not_applicable"
                            if immutable_openai_binding.protected_openai_headers
                            else "skipped"
                        )
                except Exception:
                    _record_openai_final_send_binding_observation(
                        request=request,
                        metadata=passthrough_metadata,
                        correlation_id=litellm_call_id,
                        outcome="rejected",
                        owner_comparison_mode=owner_comparison_mode,
                        owner_comparison_result=owner_comparison_result,
                        selected_account_context=selected_openai_account_context,
                        current_account_context=current_selected_account_context,
                        expected_model=expected_model,
                        serialized_model=serialized_model,
                        protected_headers_match=protected_headers_match,
                        ledger_calls_before=ledger_calls_before,
                        rejection_reason="final_send_binding_or_owner_guard",
                    )
                    raise
                _record_openai_final_send_binding_observation(
                    request=request,
                    metadata=passthrough_metadata,
                    correlation_id=litellm_call_id,
                    outcome="validated",
                    owner_comparison_mode=owner_comparison_mode,
                    owner_comparison_result=owner_comparison_result,
                    selected_account_context=selected_openai_account_context,
                    current_account_context=current_selected_account_context,
                    expected_model=expected_model,
                    serialized_model=serialized_model,
                    protected_headers_match=protected_headers_match,
                    ledger_calls_before=ledger_calls_before,
                )
                if openai_call_ledger is not None:
                    # D1-802: a capacity-retry reservation's causal parent is
                    # the authorized prior ordinal.  Read it before reserve()
                    # consumes the one-use authorization; never infer it from
                    # ordinal - 1, row order, or chronology.
                    _capacity_retry_authorization = openai_call_ledger.snapshot().get(
                        "capacity_retry_authorization"
                    )
                    _capacity_retry_prior_ordinal = (
                        _capacity_retry_authorization.get("prior_ordinal")
                        if isinstance(_capacity_retry_authorization, Mapping)
                        else None
                    )
                    if (
                        not isinstance(_capacity_retry_prior_ordinal, int)
                        or isinstance(_capacity_retry_prior_ordinal, bool)
                    ):
                        _capacity_retry_prior_ordinal = None
                    reservation = openai_call_ledger.reserve(
                        target=prepared_request.url,
                        reason=reason or "passthrough_provider_request",
                        candidate_context=immutable_openai_binding.candidate_context,
                        prior_response_closed=(
                            prior_response_closed
                        ),
                        allow_capacity_retry=capacity_retry_coordinator is not None,
                    )
                    publish_reservation_metadata(
                        request,
                        reservation=reservation,
                        metadata=passthrough_metadata,
                    )
                    freeze_prompt_cache_attempt(
                        request,
                        reservation=reservation,
                        litellm_call_id=litellm_call_id,
                        prepared_model=serialized_model,
                        account_label=(
                            selected_openai_account_context.get("account_label")
                            if isinstance(selected_openai_account_context, Mapping)
                            else None
                        ),
                        account_hash=(
                            selected_openai_account_context.get("account_hash")
                            if isinstance(selected_openai_account_context, Mapping)
                            else None
                        ),
                        capacity_retry_prior_ordinal=_capacity_retry_prior_ordinal,
                    )
                    _record_openai_final_send_binding_observation(
                        request=request,
                        metadata=passthrough_metadata,
                        correlation_id=litellm_call_id,
                        outcome="reserved",
                        owner_comparison_mode=owner_comparison_mode,
                        owner_comparison_result=owner_comparison_result,
                        selected_account_context=selected_openai_account_context,
                        current_account_context=current_selected_account_context,
                        expected_model=expected_model,
                        serialized_model=serialized_model,
                        protected_headers_match=protected_headers_match,
                        ledger_calls_before=ledger_calls_before,
                        reservation_ordinal=reservation.ordinal,
                    )

                overload_probe_control = get_alpha_overload_probe_control(
                    request
                )
                if overload_probe_control is not None:
                    overload_probe_action = claim_alpha_overload_slot(
                        request,
                        control=overload_probe_control,
                    )
                    if overload_probe_action == "overload":
                        synthetic_overload_response = (
                            build_synthetic_overload_response(
                                error_code="server_is_overloaded"
                            )
                        )
                        synthetic_overload_response.extensions[
                            "aawm_alpha_probe_synthetic"
                        ] = True
                        build_alpha_overload_probe_receipt(
                            request,
                            control=overload_probe_control,
                            candidate=immutable_openai_binding.candidate_context,
                        )
                        receipts = get_alpha_overload_probe_receipts(request)
                        overload_probe_receipt = receipts[-1] if receipts else None
                        _record_openai_raw_retry_event(
                            event_type="openai_alpha_overload_probe",
                            event_stage="synthetic_overload_injection",
                            request=request,
                            kwargs=kwargs,
                            custom_llm_provider=custom_llm_provider,
                            litellm_call_id=litellm_call_id,
                            failure=None,
                            response=synthetic_overload_response,
                            error_class="server_overloaded",
                            classification="transient_capacity",
                            retryable=True,
                            diagnostic_enabled=True,
                            extras={
                                "schema": (
                                    "aawm_openai_alpha_overload_probe_receipt_v1"
                                ),
                                "sequence": (
                                    overload_probe_receipt.get("sequence")
                                    if isinstance(
                                        overload_probe_receipt,
                                        Mapping,
                                    )
                                    else None
                                ),
                                "action": "inject_synthetic_overload",
                                "error_code": "server_is_overloaded",
                                "synthetic": True,
                                "attempted_provider_call": False,
                                "plan": ",".join(
                                    overload_probe_control.plan.actions
                                ),
                                "source": "alpha_overload_probe",
                                "environment": overload_probe_control.environment,
                                "provider_returned": False,
                            },
                        )
                        # The synthetic response never entered transport
                        # invocation; the reservation stays undispatched.
                        mark_prompt_cache_undispatched(
                            request,
                            reservation=reservation,
                            reason="synthetic",
                        )
                        seal_prompt_cache_attempt(
                            request=request,
                            ordinal=reservation.ordinal,
                            terminal_outcome="synthetic",
                        )
                        return synthetic_overload_response
                try:
                    if managed_xai_oauth_request:
                        _record_xai_oauth_send_auth_shape(
                            request=request,
                            prepared_request=prepared_request,
                            managed_xai_oauth_request=True,
                        )
                    if validate_prepared_request_fn is not None:
                        validate_prepared_request_fn(prepared_request)
                    provider_tools_for_send = False
                    if is_native_openai_responses_route:
                        try:
                            prepared_body = prepared_request.content
                            if not isinstance(prepared_body, (bytes, str)):
                                prepared_body = None
                            effective_body = (
                                json.loads(prepared_body)
                                if prepared_body is not None
                                else None
                            )
                        except Exception:
                            effective_body = None
                        provider_tools_for_send = (
                            responses_effective_provider_tools_allowed(
                                effective_body
                            )
                        )
                    if managed_xai_oauth_request:
                        record_managed_xai_actual_send(
                            request,
                            target=prepared_request.url,
                            route_family=(
                                expected_target_family
                                or egress_credential_family
                            ),
                        )
                    if native_managed_codex_turn_state_route:
                        _prompt_cache_context = get_logical_prompt_cache_context(
                            request
                        )
                        _prompt_cache_principal = (
                            codex_turn_scope.caller_scope
                            if codex_turn_scope is not None
                                and not getattr(
                                    request.state,
                                    "aawm_prompt_cache_auth_unverified",
                                    False,
                                )
                            else None
                        )
                        _prompt_cache_tenant = next(
                            (
                                f"{field_name}:{field_value.strip()}"
                                for field_name in (
                                    "org_id",
                                    "team_id",
                                    "project_id",
                                )
                                if isinstance(
                                    (
                                        field_value := getattr(
                                            user_api_key_dict,
                                            field_name,
                                            None,
                                        )
                                    ),
                                    str,
                                )
                                and field_value.strip()
                            ),
                            _prompt_cache_principal,
                        )
                        if _prompt_cache_context is not None:
                            _prompt_cache_claim = (
                                await prepare_prompt_cache_attempt(
                                    prepared_request=prepared_request,
                                    litellm_call_id=litellm_call_id,
                                    ordinal=reservation.ordinal,
                                    logical_request_id=(
                                        _prompt_cache_context.logical_request_id
                                    ),
                                    tenant_scope=_prompt_cache_tenant,
                                    principal_scope=_prompt_cache_principal,
                                    canonical_session_id=(
                                        _prompt_cache_context.canonical_session_id
                                    ),
                                )
                            )
                            if _prompt_cache_claim is not None:
                                bind_prompt_cache_preparation(
                                    request,
                                    reservation=reservation,
                                    comparison=_prompt_cache_claim.comparison,
                                    promotion_ticket=(
                                        _prompt_cache_claim.promotion_ticket
                                    ),
                                    predecessor=(
                                        _prompt_cache_claim.predecessor
                                    ),
                                )
                    ensure_precommit_send_active()
                    observe_prompt_cache_final_send(
                        request,
                        reservation=reservation,
                        prepared_request=prepared_request,
                    )
                    HttpPassThroughEndpointHelpers._note_pc16_provider_send(
                        logging_obj, prepared_request
                    )
                    try:
                        response = await wait_for(
                            "upstream_response",
                            async_client.send(
                                prepared_request,
                                stream=send_stream,
                                follow_redirects=immutable_openai_binding.follow_redirects,
                            ),
                        )
                    except BaseException:
                        # A transport exception after dispatch has unknown
                        # provider effect.  Preserve the replay veto, while
                        # allowing the Responses precommit parser to classify
                        # an explicit no-effect capacity response first.
                        if provider_tools_for_send:
                            publish_responses_replay_commitment(
                                request,
                                reason="provider_execution_possible",
                            )
                        raise
                    try:
                        register_active_upstream_response(request, response)
                        record_prompt_cache_transport_outcome(
                            request,
                            reservation=reservation,
                            outcome="response_returned",
                        )
                        record_native_response_headers(
                            request,
                            response=response,
                            ordinal=reservation.ordinal,
                        )
                        _record_openai_final_send_binding_observation(
                            request=request,
                            metadata=passthrough_metadata,
                            correlation_id=litellm_call_id,
                            outcome="transport_returned",
                            owner_comparison_mode=owner_comparison_mode,
                            owner_comparison_result=owner_comparison_result,
                            selected_account_context=selected_openai_account_context,
                            current_account_context=current_selected_account_context,
                            expected_model=expected_model,
                            serialized_model=serialized_model,
                            protected_headers_match=protected_headers_match,
                            ledger_calls_before=ledger_calls_before,
                            reservation_ordinal=reservation.ordinal,
                            transport_outcome="response_returned",
                        )
                    except BaseException:
                        await _retire_openai_precommit_response(response)
                        raise
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    record_prompt_cache_transport_outcome(
                        request,
                        reservation=reservation,
                        outcome="connection_error",
                    )
                    seal_prompt_cache_attempt(
                        request=request,
                        ordinal=reservation.ordinal,
                        terminal_outcome="dispatch_exception",
                    )
                    _record_openai_final_send_binding_observation(
                        request=request,
                        metadata=passthrough_metadata,
                        correlation_id=litellm_call_id,
                        outcome="transport_failed",
                        owner_comparison_mode=owner_comparison_mode,
                        owner_comparison_result=owner_comparison_result,
                        selected_account_context=selected_openai_account_context,
                        current_account_context=current_selected_account_context,
                        expected_model=expected_model,
                        serialized_model=serialized_model,
                        protected_headers_match=protected_headers_match,
                        ledger_calls_before=ledger_calls_before,
                        reservation_ordinal=reservation.ordinal,
                        transport_outcome="connection_error",
                    )
                    record_transport_connection_attempt(request)
                    await _retire_openai_precommit_response(None)
                    raise
                return response

            openai_send_request_fn = _send_prepared_openai_request

        send_request_fn = openai_send_request_fn
        if managed_xai_oauth_request and send_request_fn is None:
            async def _send_managed_xai_request(
                prepared_request: httpx.Request,
                send_stream: bool,
            ) -> httpx.Response:
                if validate_prepared_request_fn is not None:
                    validate_prepared_request_fn(prepared_request)
                _record_xai_oauth_send_auth_shape(
                    request=request,
                    prepared_request=prepared_request,
                    managed_xai_oauth_request=True,
                )
                record_managed_xai_actual_send(
                    request,
                    target=prepared_request.url,
                    route_family=(
                        expected_target_family or egress_credential_family
                    ),
                )
                HttpPassThroughEndpointHelpers._note_pc16_provider_send(
                    logging_obj, prepared_request
                )
                response = await wait_for(
                    "upstream_response",
                    async_client.send(
                        prepared_request,
                        stream=send_stream,
                        follow_redirects=False,
                    ),
                )
                await HttpPassThroughEndpointHelpers.reject_managed_xai_redirect_response(
                    response=response,
                    url=url,
                    credential_family=egress_credential_family,
                    expected_target_family=expected_target_family,
                    custom_llm_provider=custom_llm_provider,
                )
                return response

            send_request_fn = _send_managed_xai_request

        if stream:
            await _aawm_session_owner_pre_send_guard(
                request=request,
                parsed_body=_parsed_body if isinstance(_parsed_body, dict) else None,
                custom_llm_provider=custom_llm_provider,
                egress_credential_family=egress_credential_family,
                expected_target_family=expected_target_family,
                url=url,
                provider_bound_body=(
                    provider_bound_body
                    if isinstance(provider_bound_body, dict)
                    else None
                ),
                defer_session_owner_promotion=defer_session_owner_promotion,
            )
            headers = _bind_grok_native_oauth_owner_session_header_after_owner_guard(
                request=request,
                headers=headers,
                url=url,
                custom_llm_provider=custom_llm_provider,
                egress_credential_family=egress_credential_family,
                expected_target_family=expected_target_family,
            )
            upstream_wait_started_at = datetime.now()
            try:
                from litellm.proxy.aawm_session_transfer.hooks import (
                    build_transfer_identity,
                    publish_transfer_phase,
                )

                await publish_transfer_phase(
                    build_transfer_identity(
                        request=request,
                        request_body=_parsed_body
                        if isinstance(_parsed_body, dict)
                        else None,
                        logging_obj=logging_obj,
                        kwargs=kwargs,
                        litellm_call_id=litellm_call_id,
                        url_route=str(url) if url is not None else None,
                        custom_llm_provider=custom_llm_provider,
                        stream_path="pass_through",
                    ),
                    "awaiting_upstream",
                )
            except Exception:
                verbose_proxy_logger.debug(
                    "Failed to publish session-transfer awaiting_upstream phase",
                    exc_info=True,
                )

            capacity_retry_coordinator = None
            if _is_openai_alpha_capacity_retry_target(
                request=request,
                url=url,
                endpoint_type=endpoint_type,
            ):
                capacity_retry_coordinator = (
                    get_or_create_openai_alpha_capacity_retry_coordinator(
                        request,
                        target_identity=_build_openai_capacity_target_identity(
                            provider="openai",
                            model=(
                                str(provider_bound_body.get("model") or "")
                                if isinstance(provider_bound_body, dict)
                                else None
                            ),
                            upstream_url=str(url),
                        ),
                        namespace=get_aawm_alias_routing_state_namespace(),
                        account_context=current_candidate_context(request),
                    )
                )

            async def _handle_stream_status_error(
                e: httpx.HTTPStatusError,
                req: httpx.Request,
            ) -> NoReturn:
                try:
                    error_content = await wait_for(
                        "upstream_body_read", e.response.aread()
                    )
                except BaseException:
                    await _retire_openai_precommit_response(e.response)
                    raise
                await _retire_openai_precommit_response(e.response)
                await _record_retired_openai_precommit_response()
                _capture_passthrough_error_shape(
                    mode="stream_error",
                    provider=custom_llm_provider or endpoint_type.value,
                    endpoint_type=endpoint_type,
                    url_route=str(url),
                    request_body=_parsed_body,
                    response=e.response,
                    upstream_request=getattr(e.response, "request", None) or req,
                    response_content=error_content,
                    litellm_call_id=litellm_call_id,
                    extra_metadata={
                        "stream": True,
                        **_xai_oauth_send_auth_shape_metadata(
                            request
                        ),
                    },
                )
                provider_exception = _build_http_exception_from_upstream_status_error(
                    e,
                    error_content,
                )
                _authorize_openai_capacity_retry(provider_exception, e.response)
                if is_native_openai_responses_route:
                    diagnostic = {
                        "first_semantic_commitment": get_responses_first_semantic_commitment(
                            request
                        ),
                        "event_prefix": [],
                    }
                    capture_responses_failure_evidence(
                        failure=provider_exception,
                        request=request,
                        metadata={
                            "litellm_call_id": litellm_call_id,
                            "model": (
                                provider_bound_body.get("model")
                                if isinstance(provider_bound_body, dict)
                                else None
                            ),
                            "provider": custom_llm_provider or endpoint_type.value,
                        },
                        diagnostic=diagnostic,
                    )
                raise provider_exception from e
            def _prepare_stream_pre_first_byte_json_headers() -> Any:
                stream_headers, removed_content_type = (
                    _headers_for_json_passthrough_egress(headers)
                )
                if not removed_content_type:
                    return stream_headers
                _merge_passthrough_request_shape_metadata(
                    passthrough_metadata,
                    request=request,
                    parsed_body=_parsed_body,
                    provider_bound_body=provider_bound_body,
                    json_egress_content_type_removed=removed_content_type,
                )
                if error_log_context is not None:
                    error_log_context.update(
                        _build_passthrough_error_log_request_shape_context(
                            passthrough_metadata
                        )
                    )
                return stream_headers

            async def _send_stream_pre_first_byte() -> Tuple[
                httpx.Response, httpx.Request
            ]:
                nonlocal responses_event_pipeline
                responses_event_pipeline = (
                    create_responses_event_pipeline(
                        retain_events=is_native_openai_responses_route
                    )
                    if (
                        is_native_openai_responses_route
                        or is_xai_responses_wire_owned_route
                    )
                    else None
                )
                raw_response: Optional[httpx.Response] = None
                try:
                    stream_headers = (
                        _prepare_stream_pre_first_byte_json_headers()
                        if use_json_egress
                        else headers
                    )
                    req = async_client.build_request(
                        url=url,
                        **await _build_passthrough_transport_kwargs(
                            request=request,
                            headers=stream_headers,
                            raw_body=raw_body,
                            json_egress_body=provider_bound_body,
                        ),
                    )
                    if send_request_fn is not None:
                        if validate_prepared_request_fn is not None:
                            validate_prepared_request_fn(req)
                        HttpPassThroughEndpointHelpers._note_pc16_provider_send(
                            logging_obj, req
                        )
                        response = await send_request_fn(req, stream)
                    else:
                        if validate_prepared_request_fn is not None:
                            validate_prepared_request_fn(req)
                        send_kwargs: dict[str, Any] = {"stream": stream}
                        if managed_xai_oauth_egress or openai_bound_egress:
                            send_kwargs["follow_redirects"] = False
                        HttpPassThroughEndpointHelpers._note_pc16_provider_send(
                            logging_obj, req
                        )
                        response = await wait_for(
                            "upstream_response", async_client.send(req, **send_kwargs)
                        )
                    raw_response = response
                    ensure_precommit_send_active()
                    await HttpPassThroughEndpointHelpers.reject_managed_xai_redirect_response(
                        response=response,
                        url=url,
                        credential_family=egress_credential_family,
                        expected_target_family=expected_target_family,
                        custom_llm_provider=custom_llm_provider,
                    )
                    try:
                        response.raise_for_status()
                    except httpx.HTTPStatusError as e:
                        raw_response = None
                        await _handle_stream_status_error(e, req)
                    if is_xai_responses_wire_owned_route:
                        extensions = getattr(response, "extensions", None)
                        if isinstance(extensions, dict):
                            extensions["aawm_responses_wire_owned"] = True
                    if PassThroughStreamingHandler._is_openai_responses_stream(
                        endpoint_type=endpoint_type,
                        url_route=str(url),
                        custom_llm_provider=custom_llm_provider,
                    ):
                        (
                            response,
                            pre_commit_failure,
                        ) = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
                            response,
                            openai_alpha_capacity_retry_enabled=(
                                capacity_retry_coordinator is not None
                                and response.status_code == status.HTTP_200_OK
                            ),
                            event_pipeline=responses_event_pipeline,
                            request=request,
                            provider_bound_body=provider_bound_body,
                            codex_managed_route=codex_managed_responses_route,
                        )
                        if pre_commit_failure is not None:
                            if pre_commit_failure.provider_returned:
                                record_native_response_body(
                                    request,
                                    decoded_payload=pre_commit_failure.error_payload,
                                )
                            _seal_current_prompt_cache_attempt(request, "failed")
                            retired_response = raw_response
                            response_retired = (
                                await _retire_openai_precommit_response(
                                    raw_response,
                                    wrapper_response=response,
                                )
                            )
                            raw_response = None
                            if response_retired:
                                _authorize_openai_capacity_retry(
                                    pre_commit_failure,
                                    retired_response,
                                )
                            capture_responses_failure_evidence(
                                failure=pre_commit_failure,
                                request=request,
                                metadata={
                                    "litellm_call_id": litellm_call_id,
                                    "model": (
                                        provider_bound_body.get("model")
                                        if isinstance(provider_bound_body, dict)
                                        else None
                                    ),
                                },
                                diagnostic=pre_commit_failure.responses_diagnostic,
                            )
                            raise pre_commit_failure
                    ensure_precommit_send_active()
                    return response, req
                except BaseException:
                    if raw_response is not None:
                        await _retire_openai_precommit_response(raw_response)
                        raw_response = None
                    elif (
                        getattr(
                            request.state,
                            "aawm_openai_precommit_retirement_state",
                            None,
                        )
                        is None
                    ):
                        await _retire_openai_precommit_response(None)
                    raise

            try:
                (
                    response,
                    req,
                ) = await _aawm_run_with_session_owner_lease_renewal(
                    request=request,
                    operation=lambda: _execute_passthrough_pre_first_byte_with_hidden_retries(
                        kwargs=kwargs,
                        operation_name="stream_pre_first_byte",
                        operation=_send_stream_pre_first_byte,
                        caller_managed_hidden_retry=caller_managed_hidden_retry,
                        request=request,
                        url=url,
                        custom_llm_provider=custom_llm_provider,
                        immutable_openai_binding=immutable_openai_binding,
                        openai_capacity_coordinator=capacity_retry_coordinator,
                    ),
                )
            except ResponsesStreamPreCommitFailure as pre_commit_exc:
                await _aawm_session_owner_on_upstream_result(
                    request=request,
                    success=False,
                    defer_session_owner_promotion=defer_session_owner_promotion,
                )
                raise pre_commit_exc.as_http_exception() from pre_commit_exc
            except Exception:
                await _aawm_session_owner_on_upstream_result(
                    request=request,
                    success=False,
                    defer_session_owner_promotion=defer_session_owner_promotion,
                )
                raise
            # First upstream byte path succeeded enough to return a response object.
            status_ok = bool(
                getattr(response, "status_code", 500) < 300
            )
            if status_ok and is_native_openai_responses_route:
                _session_affinity_mod().defer_session_owner_lease_until_wire_terminal(
                    request
                )
            await _aawm_session_owner_on_upstream_result(
                request=request,
                success=status_ok,
                defer_session_owner_promotion=defer_session_owner_promotion,
            )
            if not status_ok:
                # Keep existing error handling below.
                pass
            upstream_wait_completed_at = datetime.now()
            _record_passthrough_duration(
                kwargs,
                metric_key="aawm_upstream_wait_ms",
                span_name="proxy.upstream_wait",
                start_time=upstream_wait_started_at,
                end_time=upstream_wait_completed_at,
                span_metadata={"stage": "upstream_wait", "stream": True},
            )

            wire_trace = (
                OpenAIResponsesWireTrace()
                if is_native_openai_responses_route or is_xai_responses_wire_owned_route
                else None
            )
            stream_bookkeeping_state: Optional[Dict[str, Any]] = (
                {} if is_native_openai_responses_route else None
            )
            processed_chunks = PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body=_parsed_body,
                litellm_logging_obj=logging_obj,
                endpoint_type=endpoint_type,
                start_time=start_time,
                passthrough_success_handler_obj=pass_through_endpoint_logging,
                url_route=str(url),
                passthrough_logging_payload=passthrough_logging_payload,
                custom_llm_provider=custom_llm_provider,
                success_handler_kwargs=kwargs,
                upstream_wait_started_at=upstream_wait_started_at,
                upstream_wait_completed_at=upstream_wait_completed_at,
                local_prepare_ms=local_prepare_ms,
                error_log_context=error_log_context,
                deferred_success_holder=deferred_success_holder,
                openai_wire_trace=wire_trace,
                openai_stream_bookkeeping_state=stream_bookkeeping_state,
                responses_event_pipeline=responses_event_pipeline,
                operational_request=request,
            )
            upstream_chunk_iterator = processed_chunks
            cfg072_output_gate = (
                _build_cfg072_send_message_output_gate(
                    request,
                    _parsed_body,
                    responses_function_name_rewrite,
                )
                if responses_function_name_rewrite is not None
                else None
            )
            if responses_function_name_rewrite is not None:
                processed_chunks = _restore_responses_function_names_in_sse_chunks(
                    processed_chunks,
                    responses_function_name_rewrite,
                    output_gate=cfg072_output_gate,
                )
            wrapper_cleanup_source = processed_chunks
            wrapper_setup_failure: Optional[BaseException] = None
            native_wire_stream_installed = False
            native_wire_bookkeeping_registered = False
            if is_native_openai_responses_route:
                async def _on_native_wire_disposition(
                    disposition: OpenAIResponsesWireDisposition,
                    trace: OpenAIResponsesWireTrace,
                ) -> None:
                    _seal_current_prompt_cache_attempt(request, disposition.value)
                    publish_prompt_cache_attempts(
                        request=request,
                        metadata=passthrough_metadata,
                        litellm_call_id=litellm_call_id,
                    )
                    await _finalize_native_openai_responses_owner_wire_disposition(
                        request=request,
                        disposition=disposition,
                        trace=trace,
                    )

                async def _run_post_delivery_bookkeeping(
                    delivered_snapshot: Dict[str, Any],
                ) -> None:
                    callback = stream_bookkeeping_state.get("finalize_callback")
                    if callback is not None:
                        await callback(delivered_snapshot)
                        return
                    await PassThroughStreamingHandler._finalize_unstarted_native_stream(
                        delivered_snapshot=delivered_snapshot,
                        response=response,
                        request_body=_parsed_body,
                        litellm_logging_obj=logging_obj,
                        endpoint_type=endpoint_type,
                        start_time=start_time,
                        passthrough_success_handler_obj=(
                            pass_through_endpoint_logging
                        ),
                        url_route=str(url),
                        passthrough_logging_payload=passthrough_logging_payload,
                        custom_llm_provider=custom_llm_provider,
                        success_handler_kwargs=kwargs,
                        local_prepare_ms=local_prepare_ms,
                        error_log_context=error_log_context,
                        upstream_prefix_bytes=getattr(response, "_prefix", None),
                        responses_event_pipeline=responses_event_pipeline,
                        operational_request=request,
                    )

                try:
                    processed_chunks = maybe_wrap_passthrough_responses_stream(
                        processed_chunks,
                        request_context=output_guard_request_context,
                        upstream_response=response,
                        event_pipeline=responses_event_pipeline,
                    )
                    wrapper_cleanup_source = processed_chunks
                    processed_chunks = maybe_wrap_passthrough_watermark_responses_stream(
                        processed_chunks,
                        config=_get_runtime_text_watermark_config(),
                        success_handler_kwargs=kwargs,
                        endpoint=_watermark_endpoint_from_path(
                            url,
                            getattr(getattr(request, "url", None), "path", None),
                        ),
                        event_pipeline=responses_event_pipeline,
                    )
                    # Transform generators need not propagate close to their
                    # source. Retain and retire the processor before GC can
                    # schedule competing finalizers for the wrapper chain.
                    processed_chunks = _CleanupBoundAsyncIterator(
                        processed_chunks,
                        upstream_chunk_iterator.aclose,
                    )
                    wrapper_cleanup_source = processed_chunks
                    prefixed_source = _PrefixedNativeResponsesAsyncIterator(
                        processed_chunks,
                        [],
                    )
                    processed_chunks, wire_trace = wrap_openai_responses_stream(
                        prefixed_source,
                        upstream_response=response,
                        on_disposition=_on_native_wire_disposition,
                        trace=wire_trace,
                        model=(
                            str(provider_bound_body.get("model"))
                            if isinstance(provider_bound_body, dict)
                            and provider_bound_body.get("model") is not None
                            else None
                        ),
                    )
                    native_wire_stream_installed = True
                    bind_openai_responses_wire_trace_to_request(
                        request,
                        wire_trace,
                    )
                    if stream_bookkeeping_state is not None:
                        wire_trace.register_post_finalization_callback(
                            _run_post_delivery_bookkeeping
                        )
                        native_wire_bookkeeping_registered = True
                    consumed_chunks = await await_with_client_disconnect(
                        lambda source=wrapper_cleanup_source: (
                            _consume_native_responses_stream_prefix(source)
                        ),
                        request=request,
                    )
                    prefixed_source.prepend(consumed_chunks)
                except asyncio.CancelledError as exc:
                    if native_wire_stream_installed:
                        disposition = (
                            OpenAIResponsesWireDisposition.DISCONNECTED
                            if isinstance(exc, ClientDisconnectedCancellation)
                            else OpenAIResponsesWireDisposition.CANCELLED
                        )
                        try:
                            await wire_trace.finalize_prefetch_abort(disposition)
                        except BaseException as cleanup_exc:  # noqa: BLE001
                            wire_trace.metadata[
                                "prefetch_cleanup_error"
                            ] = type(cleanup_exc).__name__
                    raise
                except httpx.ReadTimeout:
                    if native_wire_stream_installed:
                        try:
                            await wire_trace.finalize_prefetch_abort(
                                OpenAIResponsesWireDisposition.FAILED
                            )
                        except BaseException as cleanup_exc:  # noqa: BLE001
                            wire_trace.metadata[
                                "prefetch_cleanup_error"
                            ] = type(cleanup_exc).__name__
                    raise
                except BaseException as exc:
                    wrapper_setup_failure = exc
                    processed_chunks = iter(())
            else:
                processed_chunks = maybe_wrap_passthrough_responses_stream(
                    processed_chunks,
                    request_context=output_guard_request_context,
                    upstream_response=response,
                    event_pipeline=responses_event_pipeline,
                )
                processed_chunks = maybe_wrap_passthrough_watermark_responses_stream(
                    processed_chunks,
                    config=_get_runtime_text_watermark_config(),
                    success_handler_kwargs=kwargs,
                    endpoint=_watermark_endpoint_from_path(
                        url, getattr(getattr(request, "url", None), "path", None)
                    ),
                    event_pipeline=responses_event_pipeline,
                )
                if is_xai_responses_wire_owned_route:
                    processed_chunks = _CleanupBoundAsyncIterator(
                        processed_chunks,
                        upstream_chunk_iterator.aclose,
                    )
            response_headers = HttpPassThroughEndpointHelpers.get_response_headers(
                headers=response.headers,
                litellm_call_id=litellm_call_id,
            )
            if native_managed_codex_turn_state_route:
                _record_codex_turn_state_on_response_start = _codex_turn_state_response_start_callback(
                    immutable_openai_binding=immutable_openai_binding,
                    scope=codex_turn_scope,
                )
            if is_native_openai_responses_route:
                if not native_wire_stream_installed:
                    processed_chunks, wire_trace = wrap_openai_responses_stream(
                        wrapper_cleanup_source,
                        upstream_response=response,
                        on_disposition=_on_native_wire_disposition,
                        trace=wire_trace,
                        model=(
                            str(provider_bound_body.get("model"))
                            if isinstance(provider_bound_body, dict)
                            and provider_bound_body.get("model") is not None
                            else None
                        ),
                    )
                    bind_openai_responses_wire_trace_to_request(
                        request,
                        wire_trace,
                    )
                if native_managed_codex_turn_state_route:
                    wire_trace.register_response_start_callback(_record_codex_turn_state_on_response_start)
                if (
                    stream_bookkeeping_state is not None
                    and not native_wire_bookkeeping_registered
                ):
                    wire_trace.register_post_finalization_callback(
                        _run_post_delivery_bookkeeping
                    )
                if wrapper_setup_failure is not None:
                    failure_body, failure_status_code, failure_headers = (
                        _build_native_responses_wrapper_failure_body(
                            wire_trace=wire_trace,
                            wrapper_setup_failure=wrapper_setup_failure,
                        )
                    )
                    response_headers = (
                        HttpPassThroughEndpointHelpers.merge_response_headers(
                            response_headers,
                            failure_headers,
                        )
                    )
                    async def _failure_body_iterator():
                        yield failure_body
                        finalizer = wire_trace._finalize_transport
                        if finalizer is not None:
                            await finalizer(OpenAIResponsesWireDisposition.FAILED)

                    stream_response = OpenAIResponsesStreamingResponse(
                        _failure_body_iterator(),
                        wire_trace=wire_trace,
                        on_disposition=_on_native_wire_disposition,
                        status_code=failure_status_code,
                        headers=response_headers,
                    )
                else:
                    stream_response = OpenAIResponsesStreamingResponse(
                        processed_chunks,
                        wire_trace=wire_trace,
                        on_disposition=_on_native_wire_disposition,
                        headers=response_headers,
                        status_code=response.status_code,
                    )
            else:
                stream_response = StreamingResponse(
                    processed_chunks,
                    headers=response_headers,
                    status_code=response.status_code,
                )
                if wire_trace is not None:
                    # The xAI adapter wraps this iterator and adopts its terminal bookkeeping.
                    stream_response.wire_trace = wire_trace
            setattr(stream_response, "_aawm_upstream_response", response)
            if cfg072_output_gate is not None:
                setattr(
                    stream_response,
                    CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR,
                    cfg072_output_gate,
                )
                setattr(
                    stream_response,
                    f"{CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR}_applied",
                    True,
                )
            publish_prompt_cache_attempts(
                request=request,
                metadata=passthrough_metadata,
                litellm_call_id=litellm_call_id,
            )
            if operational_request_token is not None:
                _operational_passthrough_request.reset(operational_request_token)
                operational_request_token = None
            return bind_output_guard_to_streaming_response(
                bind_deferred_success_holder(
                    stream_response,
                    deferred_success_holder,
                ),
                request_context=output_guard_request_context,
            )

        await _aawm_session_owner_pre_send_guard(
            request=request,
            parsed_body=_parsed_body if isinstance(_parsed_body, dict) else None,
            custom_llm_provider=custom_llm_provider,
            egress_credential_family=egress_credential_family,
            expected_target_family=expected_target_family,
            url=url,
            provider_bound_body=(
                provider_bound_body
                if isinstance(provider_bound_body, dict)
                else None
            ),
            defer_session_owner_promotion=defer_session_owner_promotion,
        )
        headers = _bind_grok_native_oauth_owner_session_header_after_owner_guard(
            request=request,
            headers=headers,
            url=url,
            custom_llm_provider=custom_llm_provider,
            egress_credential_family=egress_credential_family,
            expected_target_family=expected_target_family,
        )
        upstream_wait_started_at = datetime.now()

        capacity_retry_coordinator = None
        if _is_openai_alpha_capacity_retry_target(
            request=request,
            url=url,
            endpoint_type=endpoint_type,
        ):
            capacity_retry_coordinator = (
                get_or_create_openai_alpha_capacity_retry_coordinator(
                    request,
                    target_identity=_build_openai_capacity_target_identity(
                        provider="openai",
                        model=(
                            str(provider_bound_body.get("model") or "")
                            if isinstance(provider_bound_body, dict)
                            else None
                        ),
                        upstream_url=str(url),
                    ),
                    namespace=get_aawm_alias_routing_state_namespace(),
                    account_context=current_candidate_context(request),
                )
            )

        async def _send_non_stream_pre_first_byte() -> httpx.Response:  # noqa: PLR0915
            nonlocal responses_event_pipeline
            responses_event_pipeline = (
                create_responses_event_pipeline(
                    retain_events=is_native_openai_responses_route
                )
                if (
                    is_native_openai_responses_route
                    or is_xai_responses_wire_owned_route
                )
                else None
            )
            raw_response: Optional[httpx.Response] = None
            try:
                non_stream_headers = headers
                if use_json_egress:
                    (
                        non_stream_headers,
                        removed_content_type,
                    ) = _headers_for_json_passthrough_egress(headers)
                    if removed_content_type:
                        _merge_passthrough_request_shape_metadata(
                            passthrough_metadata,
                            request=request,
                            parsed_body=_parsed_body,
                            provider_bound_body=provider_bound_body,
                            json_egress_content_type_removed=removed_content_type,
                        )
                        if error_log_context is not None:
                            error_log_context.update(
                                _build_passthrough_error_log_request_shape_context(
                                    passthrough_metadata
                                )
                            )
                # Prefer stream=True so if upstream replies with SSE we can hand off
                # without buffering the full body first (RR-056 #6). Non-SSE bodies
                # are still fully read later via response.aread().
                response = (
                    await HttpPassThroughEndpointHelpers.non_streaming_http_request_handler(
                        request=request,
                        async_client=async_client,
                        url=url,
                        headers=non_stream_headers,
                        _parsed_body=provider_bound_body,
                        raw_body=raw_body,
                        prefer_stream_for_unknown_content=True,
                        follow_redirects=(
                            False
                            if (managed_xai_oauth_egress or openai_bound_egress)
                            else None
                        ),
                        validate_request_fn=validate_prepared_request_fn,
                        send_request_fn=send_request_fn,
                        logging_obj=logging_obj,
                    )
                )
                raw_response = response
                ensure_precommit_send_active()
                await HttpPassThroughEndpointHelpers.reject_managed_xai_redirect_response(
                    response=response,
                    url=url,
                    credential_family=egress_credential_family,
                    expected_target_family=expected_target_family,
                    custom_llm_provider=custom_llm_provider,
                )
                if is_xai_responses_wire_owned_route:
                    extensions = getattr(response, "extensions", None)
                    if isinstance(extensions, dict):
                        extensions["aawm_responses_wire_owned"] = True
                if _is_streaming_response(response) is True:
                    try:
                        response.raise_for_status()
                    except httpx.HTTPStatusError as e:
                        error_content = await wait_for(
                            "upstream_body_read", e.response.aread()
                        )
                        response_retired = await _retire_openai_precommit_response(
                            e.response
                        )
                        raw_response = None
                        _capture_passthrough_error_shape(
                            mode="stream_error",
                            provider=custom_llm_provider or endpoint_type.value,
                            endpoint_type=endpoint_type,
                            url_route=str(url),
                            request_body=_parsed_body,
                            response=e.response,
                            upstream_request=getattr(e.response, "request", None),
                            response_content=error_content,
                            litellm_call_id=litellm_call_id,
                            extra_metadata={
                                "stream": True,
                                **_xai_oauth_send_auth_shape_metadata(
                                    request
                                ),
                            },
                        )
                        provider_exception = _build_http_exception_from_upstream_status_error(
                            e,
                            error_content,
                        )
                        if response_retired:
                            _authorize_openai_capacity_retry(
                                provider_exception,
                                e.response,
                            )
                        raise provider_exception from e
                    pre_commit_peeked = False
                    if (
                        response.status_code == status.HTTP_200_OK
                        and capacity_retry_coordinator is not None
                        and PassThroughStreamingHandler._is_openai_responses_stream(
                            endpoint_type=endpoint_type,
                            url_route=str(url),
                            custom_llm_provider=custom_llm_provider,
                        )
                    ):
                        (
                            response,
                            pre_commit_failure,
                        ) = await PassThroughStreamingHandler.peek_responses_pre_commit_stream(
                            response,
                            openai_alpha_capacity_retry_enabled=True,
                            event_pipeline=responses_event_pipeline,
                            request=request,
                            provider_bound_body=provider_bound_body,
                            codex_managed_route=codex_managed_responses_route,
                        )
                        pre_commit_peeked = True
                        if pre_commit_failure is not None:
                            if pre_commit_failure.provider_returned:
                                record_native_response_body(
                                    request,
                                    decoded_payload=pre_commit_failure.error_payload,
                                )
                            _seal_current_prompt_cache_attempt(request, "failed")
                            retired_response = raw_response
                            response_retired = (
                                await _retire_openai_precommit_response(
                                    raw_response,
                                    wrapper_response=response,
                                )
                            )
                            raw_response = None
                            if response_retired:
                                _authorize_openai_capacity_retry(
                                    pre_commit_failure,
                                    retired_response,
                                )
                            capture_responses_failure_evidence(
                                failure=pre_commit_failure,
                                request=request,
                                metadata={
                                    "litellm_call_id": litellm_call_id,
                                    "model": (
                                        provider_bound_body.get("model")
                                        if isinstance(provider_bound_body, dict)
                                        else None
                                    ),
                                },
                                diagnostic=pre_commit_failure.responses_diagnostic,
                            )
                            raise pre_commit_failure
                    if (
                        is_native_openai_responses_route
                        and responses_event_pipeline is not None
                        and not pre_commit_peeked
                    ):
                        # This is an unpeeked same-owner handoff: release the
                        # live-only hold without discarding associations from a
                        # successful precommit peek.
                        responses_event_pipeline.drain_held_events()
                    ensure_precommit_send_active()
                    return response

                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as e:
                    # prefer_stream_for_unknown_content uses stream=True for non-GET,
                    # so non-SSE error bodies must be drained with aread() (RR-056 #6).
                    error_content = await wait_for(
                        "upstream_body_read", e.response.aread()
                    )
                    response_retired = await _retire_openai_precommit_response(
                        e.response
                    )
                    raw_response = None
                    try:
                        error_text = error_content.decode("utf-8", errors="replace")
                    except Exception:
                        error_text = str(error_content)
                    _capture_passthrough_error_shape(
                        mode="nonstream_error",
                        provider=custom_llm_provider or endpoint_type.value,
                        endpoint_type=endpoint_type,
                        url_route=str(url),
                        request_body=_parsed_body,
                        response=e.response,
                        upstream_request=getattr(e.response, "request", None),
                        response_content=error_content,
                        litellm_call_id=litellm_call_id,
                        extra_metadata={
                            "stream": False,
                            **_xai_oauth_send_auth_shape_metadata(
                                request
                            ),
                        },
                    )
                    provider_exception = _build_http_exception_from_upstream_status_error(
                        e,
                        error_text,
                    )
                    if response_retired:
                        _authorize_openai_capacity_retry(
                            provider_exception,
                            e.response,
                        )
                    raise provider_exception from e
                if (
                    response.status_code == status.HTTP_200_OK
                    and capacity_retry_coordinator is not None
                    and is_native_openai_responses_route
                ):
                    await wait_for("upstream_body_read", response.aread())
                    pre_commit_failure = (
                        _classify_json_responses_precommit_failure(
                            get_response_body(response),
                            codex_managed_route=codex_managed_responses_route,
                        )
                    )
                    if pre_commit_failure is not None:
                        if pre_commit_failure.provider_returned:
                            record_native_response_body(
                                request,
                                decoded_payload=get_response_body(response),
                            )
                        _seal_current_prompt_cache_attempt(request, "failed")
                        retired_response = raw_response
                        response_retired = (
                            await _retire_openai_precommit_response(raw_response)
                        )
                        raw_response = None
                        if response_retired:
                            _authorize_openai_capacity_retry(
                                pre_commit_failure,
                                retired_response,
                            )
                        raise pre_commit_failure
                ensure_precommit_send_active()
                return response
            except BaseException:
                if raw_response is not None:
                    await _retire_openai_precommit_response(raw_response)
                raise

        try:
            response = await _aawm_run_with_session_owner_lease_renewal(
                request=request,
                operation=lambda: _execute_passthrough_pre_first_byte_with_hidden_retries(
                    kwargs=kwargs,
                    operation_name="non_stream_pre_first_byte",
                    operation=_send_non_stream_pre_first_byte,
                    caller_managed_hidden_retry=caller_managed_hidden_retry,
                    request=request,
                    url=url,
                    custom_llm_provider=custom_llm_provider,
                    immutable_openai_binding=immutable_openai_binding,
                    openai_capacity_coordinator=capacity_retry_coordinator,
                ),
            )
        except Exception:
            await _aawm_session_owner_on_upstream_result(
                request=request,
                success=False,
                defer_session_owner_promotion=defer_session_owner_promotion,
            )
            raise
        status_ok = bool(getattr(response, "status_code", 500) < 300)
        if status_ok and is_native_openai_responses_route:
            _session_affinity_mod().defer_session_owner_lease_until_wire_terminal(
                request
            )
        await _aawm_session_owner_on_upstream_result(
            request=request,
            success=status_ok,
            defer_session_owner_promotion=defer_session_owner_promotion,
        )
        upstream_wait_completed_at = datetime.now()
        _record_passthrough_duration(
            kwargs,
            metric_key="aawm_upstream_wait_ms",
            span_name="proxy.upstream_wait",
            start_time=upstream_wait_started_at,
            end_time=upstream_wait_completed_at,
            span_metadata={"stage": "upstream_wait", "stream": False},
        )
        verbose_proxy_logger.debug(
            "response.headers= %s",
            HttpPassThroughEndpointHelpers.get_masked_passthrough_headers(
                dict(response.headers)
            ),
        )
        if _is_streaming_response(response) is True:
            wire_trace = (
                OpenAIResponsesWireTrace()
                if is_native_openai_responses_route or is_xai_responses_wire_owned_route
                else None
            )
            stream_bookkeeping_state: Optional[Dict[str, Any]] = (
                {} if is_native_openai_responses_route else None
            )
            processed_chunks = PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body=_parsed_body,
                litellm_logging_obj=logging_obj,
                endpoint_type=endpoint_type,
                start_time=start_time,
                passthrough_success_handler_obj=pass_through_endpoint_logging,
                url_route=str(url),
                passthrough_logging_payload=passthrough_logging_payload,
                custom_llm_provider=custom_llm_provider,
                success_handler_kwargs=kwargs,
                upstream_wait_started_at=upstream_wait_started_at,
                upstream_wait_completed_at=upstream_wait_completed_at,
                local_prepare_ms=local_prepare_ms,
                error_log_context=error_log_context,
                deferred_success_holder=deferred_success_holder,
                openai_wire_trace=wire_trace,
                openai_stream_bookkeeping_state=stream_bookkeeping_state,
                responses_event_pipeline=responses_event_pipeline,
                operational_request=request,
            )
            upstream_chunk_iterator = processed_chunks
            cfg072_output_gate = (
                _build_cfg072_send_message_output_gate(
                    request,
                    _parsed_body,
                    responses_function_name_rewrite,
                )
                if responses_function_name_rewrite is not None
                else None
            )
            if responses_function_name_rewrite is not None:
                processed_chunks = _restore_responses_function_names_in_sse_chunks(
                    processed_chunks,
                    responses_function_name_rewrite,
                    output_gate=cfg072_output_gate,
                )
            wrapper_cleanup_source = processed_chunks
            wrapper_setup_failure: Optional[BaseException] = None
            native_wire_stream_installed = False
            native_wire_bookkeeping_registered = False
            if is_native_openai_responses_route:
                async def _on_native_wire_disposition(
                    disposition: OpenAIResponsesWireDisposition,
                    trace: OpenAIResponsesWireTrace,
                ) -> None:
                    _seal_current_prompt_cache_attempt(request, disposition.value)
                    publish_prompt_cache_attempts(
                        request=request,
                        metadata=passthrough_metadata,
                        litellm_call_id=litellm_call_id,
                    )
                    await _finalize_native_openai_responses_owner_wire_disposition(
                        request=request,
                        disposition=disposition,
                        trace=trace,
                    )

                async def _run_post_delivery_bookkeeping(
                    delivered_snapshot: Dict[str, Any],
                ) -> None:
                    callback = stream_bookkeeping_state.get("finalize_callback")
                    if callback is not None:
                        await callback(delivered_snapshot)
                        return
                    await PassThroughStreamingHandler._finalize_unstarted_native_stream(
                        delivered_snapshot=delivered_snapshot,
                        response=response,
                        request_body=_parsed_body,
                        litellm_logging_obj=logging_obj,
                        endpoint_type=endpoint_type,
                        start_time=start_time,
                        passthrough_success_handler_obj=(
                            pass_through_endpoint_logging
                        ),
                        url_route=str(url),
                        passthrough_logging_payload=passthrough_logging_payload,
                        custom_llm_provider=custom_llm_provider,
                        success_handler_kwargs=kwargs,
                        local_prepare_ms=local_prepare_ms,
                        error_log_context=error_log_context,
                        upstream_prefix_bytes=getattr(response, "_prefix", None),
                        responses_event_pipeline=responses_event_pipeline,
                        operational_request=request,
                    )

                try:
                    processed_chunks = maybe_wrap_passthrough_responses_stream(
                        processed_chunks,
                        request_context=output_guard_request_context,
                        upstream_response=response,
                        event_pipeline=responses_event_pipeline,
                    )
                    wrapper_cleanup_source = processed_chunks
                    processed_chunks = maybe_wrap_passthrough_watermark_responses_stream(
                        processed_chunks,
                        config=_get_runtime_text_watermark_config(),
                        success_handler_kwargs=kwargs,
                        endpoint=_watermark_endpoint_from_path(
                            url,
                            getattr(getattr(request, "url", None), "path", None),
                        ),
                        event_pipeline=responses_event_pipeline,
                    )
                    processed_chunks = _CleanupBoundAsyncIterator(
                        processed_chunks,
                        upstream_chunk_iterator.aclose,
                    )
                    wrapper_cleanup_source = processed_chunks
                    prefixed_source = _PrefixedNativeResponsesAsyncIterator(
                        processed_chunks,
                        [],
                    )
                    processed_chunks, wire_trace = wrap_openai_responses_stream(
                        prefixed_source,
                        upstream_response=response,
                        on_disposition=_on_native_wire_disposition,
                        trace=wire_trace,
                        model=(
                            str(provider_bound_body.get("model"))
                            if isinstance(provider_bound_body, dict)
                            and provider_bound_body.get("model") is not None
                            else None
                        ),
                    )
                    native_wire_stream_installed = True
                    bind_openai_responses_wire_trace_to_request(
                        request,
                        wire_trace,
                    )
                    if stream_bookkeeping_state is not None:
                        wire_trace.register_post_finalization_callback(
                            _run_post_delivery_bookkeeping
                        )
                        native_wire_bookkeeping_registered = True
                    consumed_chunks = await await_with_client_disconnect(
                        lambda source=wrapper_cleanup_source: (
                            _consume_native_responses_stream_prefix(source)
                        ),
                        request=request,
                    )
                    prefixed_source.prepend(consumed_chunks)
                except asyncio.CancelledError as exc:
                    if native_wire_stream_installed:
                        disposition = (
                            OpenAIResponsesWireDisposition.DISCONNECTED
                            if isinstance(exc, ClientDisconnectedCancellation)
                            else OpenAIResponsesWireDisposition.CANCELLED
                        )
                        try:
                            await wire_trace.finalize_prefetch_abort(disposition)
                        except BaseException as cleanup_exc:  # noqa: BLE001
                            wire_trace.metadata[
                                "prefetch_cleanup_error"
                            ] = type(cleanup_exc).__name__
                    raise
                except httpx.ReadTimeout:
                    if native_wire_stream_installed:
                        try:
                            await wire_trace.finalize_prefetch_abort(
                                OpenAIResponsesWireDisposition.FAILED
                            )
                        except BaseException as cleanup_exc:  # noqa: BLE001
                            wire_trace.metadata[
                                "prefetch_cleanup_error"
                            ] = type(cleanup_exc).__name__
                    raise
                except BaseException as exc:
                    wrapper_setup_failure = exc
                    processed_chunks = iter(())
            else:
                processed_chunks = maybe_wrap_passthrough_responses_stream(
                    processed_chunks,
                    request_context=output_guard_request_context,
                    upstream_response=response,
                    event_pipeline=responses_event_pipeline,
                )
                processed_chunks = maybe_wrap_passthrough_watermark_responses_stream(
                    processed_chunks,
                    config=_get_runtime_text_watermark_config(),
                    success_handler_kwargs=kwargs,
                    endpoint=_watermark_endpoint_from_path(
                        url, getattr(getattr(request, "url", None), "path", None)
                    ),
                    event_pipeline=responses_event_pipeline,
                )
                if is_xai_responses_wire_owned_route:
                    processed_chunks = _CleanupBoundAsyncIterator(
                        processed_chunks,
                        upstream_chunk_iterator.aclose,
                    )
            response_headers = HttpPassThroughEndpointHelpers.get_response_headers(
                headers=response.headers,
                litellm_call_id=litellm_call_id,
            )
            if is_native_openai_responses_route:
                if not native_wire_stream_installed:
                    processed_chunks, wire_trace = wrap_openai_responses_stream(
                        wrapper_cleanup_source,
                        upstream_response=response,
                        on_disposition=_on_native_wire_disposition,
                        trace=wire_trace,
                        model=(
                            str(provider_bound_body.get("model"))
                            if isinstance(provider_bound_body, dict)
                            and provider_bound_body.get("model") is not None
                            else None
                        ),
                    )
                    bind_openai_responses_wire_trace_to_request(
                        request,
                        wire_trace,
                    )
                if (
                    stream_bookkeeping_state is not None
                    and not native_wire_bookkeeping_registered
                ):
                    wire_trace.register_post_finalization_callback(
                        _run_post_delivery_bookkeeping
                    )
                if native_managed_codex_turn_state_route:
                    wire_trace.register_response_start_callback(
                        _codex_turn_state_response_start_callback(
                            immutable_openai_binding=immutable_openai_binding,
                            scope=codex_turn_scope,
                        )
                    )
                if wrapper_setup_failure is not None:
                    if isinstance(
                        wrapper_setup_failure,
                        ResponsesStreamPreCommitFailure,
                    ):
                        raise wrapper_setup_failure.as_http_exception() from (
                            wrapper_setup_failure
                        )
                    failure_body, failure_status_code, failure_headers = (
                        _build_native_responses_wrapper_failure_body(
                            wire_trace=wire_trace,
                            wrapper_setup_failure=wrapper_setup_failure,
                        )
                    )
                    response_headers = (
                        HttpPassThroughEndpointHelpers.merge_response_headers(
                            response_headers,
                            failure_headers,
                        )
                    )
                    stream_response = OpenAIResponsesBufferedResponse(
                        content=failure_body,
                        wire_trace=wire_trace,
                        disposition=OpenAIResponsesWireDisposition.FAILED,
                        on_disposition=_on_native_wire_disposition,
                        status_code=failure_status_code,
                        headers=response_headers,
                    )
                else:
                    stream_response = OpenAIResponsesStreamingResponse(
                        processed_chunks,
                        wire_trace=wire_trace,
                        on_disposition=_on_native_wire_disposition,
                        headers=response_headers,
                        status_code=response.status_code,
                    )
            else:
                stream_response = StreamingResponse(
                    processed_chunks,
                    headers=response_headers,
                    status_code=response.status_code,
                )
                if wire_trace is not None:
                    stream_response.wire_trace = wire_trace
            setattr(stream_response, "_aawm_upstream_response", response)
            if cfg072_output_gate is not None:
                setattr(
                    stream_response,
                    CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR,
                    cfg072_output_gate,
                )
                setattr(
                    stream_response,
                    f"{CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR}_applied",
                    True,
                )
            publish_prompt_cache_attempts(
                request=request,
                metadata=passthrough_metadata,
                litellm_call_id=litellm_call_id,
            )
            if operational_request_token is not None:
                _operational_passthrough_request.reset(operational_request_token)
                operational_request_token = None
            return bind_output_guard_to_streaming_response(
                bind_deferred_success_holder(
                    stream_response,
                    deferred_success_holder,
                ),
                request_context=output_guard_request_context,
            )

        if response.status_code >= 300:
            pass_through_endpoint_logging._record_upstream_rate_limit_headers_metadata(
                kwargs,
                httpx_response=response,
                url_route=str(url),
                custom_llm_provider=custom_llm_provider,
                request=request,
            )
            # Streamed non-SSE responses need aread() before .text (RR-056 #6).
            error_body = await wait_for("upstream_body_read", response.aread())
            try:
                error_detail = error_body.decode("utf-8", errors="replace")
            except Exception:
                error_detail = str(error_body)
            provider_exception = HTTPException(
                status_code=response.status_code,
                detail=error_detail,
                headers={
                    str(header_name): str(header_value)
                    for header_name, header_value in response.headers.items()
                }
                or None,
            )
            setattr(provider_exception, "_aawm_provider_returned", True)
            raise provider_exception

        finalize_started_at = datetime.now()
        content = await wait_for("upstream_body_read", response.aread())

        ## LOG SUCCESS
        response_body: Optional[dict] = get_response_body(response)
        if (
            response_body is not None
            and responses_function_name_rewrite is not None
        ):
            restored_response_body = (
                restore_function_names_in_responses_body(
                    response_body,
                    responses_function_name_rewrite.upstream_to_original,
                    responses_function_name_rewrite.upstream_to_original_identities,
                )
                if responses_function_name_rewrite.changed
                else response_body
            )
            restored_response_body = _gate_responses_send_message_calls_in_body(
                restored_response_body,
                request=request,
                request_body=_parsed_body,
                rewrite=responses_function_name_rewrite,
            )
            if restored_response_body is not response_body:
                response_body = restored_response_body
                content = json.dumps(
                    restored_response_body,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
        # OPENAI-006: stamp producer provenance on outbound encrypted reasoning.
        if isinstance(response_body, dict):
            from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
                ROUTE_IDENTITY_FIELD,
                build_producer_provenance_from_egress_context,
                stamp_encrypted_reasoning_provenance_in_response,
                stamp_route_identity_in_response,
            )

            producer_prov = build_producer_provenance_from_egress_context(
                custom_llm_provider=custom_llm_provider,
                egress_credential_family=egress_credential_family,
                expected_target_family=expected_target_family,
                request_body=_parsed_body if isinstance(_parsed_body, dict) else None,
                route_family=immutable_openai_binding.route_family,
                account_label=_current_openai_account_context(request).get(
                    "account_label"
                ),
                account_lane=immutable_openai_binding.expected_lane_key,
                account_hash=immutable_openai_binding.expected_account_hash,
            )
            stamped_body = stamp_encrypted_reasoning_provenance_in_response(
                response_body, producer_prov
            )
            if stamped_body is not response_body:
                response_body = stamped_body
            stamp_route_identity_in_response(response_body, producer_prov)
            # Re-serialize when encrypted reasoning or route identity was stamped.
            output_items = response_body.get("output") or []
            erp_stamped = any(
                isinstance(item, dict)
                and item.get("type") == "reasoning"
                and isinstance(item.get("encrypted_content"), str)
                and item.get("aawm_encrypted_reasoning_provenance")
                for item in output_items
                if isinstance(item, dict)
            )
            identity_stamped = isinstance(
                response_body.get(ROUTE_IDENTITY_FIELD), dict
            )
            if erp_stamped or identity_stamped:
                content = json.dumps(
                    response_body,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
        provider_response_body = response_body
        # Preserve the provider payload before any output-policy evaluation.
        record_native_response_body(request, decoded_payload=provider_response_body)
        passthrough_logging_payload["response_body"] = provider_response_body
        output_policy_rejection: Optional[HTTPException] = None
        if isinstance(response_body, dict):
            try:
                maybe_reject_passthrough_responses_body(
                    response_body,
                    request_context=output_guard_request_context,
                )
                response_body, content = maybe_apply_passthrough_watermark_response(
                    response_body,
                    content=content,
                    config=_get_runtime_text_watermark_config(),
                    success_handler_kwargs=kwargs,
                    endpoint=_watermark_endpoint_from_path(
                        url, getattr(getattr(request, "url", None), "path", None)
                    ),
                )
            except Exception as policy_exc:
                if not (
                    is_native_openai_responses_route
                    and _is_passthrough_output_policy_exception(policy_exc)
                ):
                    raise
                output_policy_rejection = (
                    policy_exc
                    if isinstance(policy_exc, HTTPException)
                    else HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=getattr(policy_exc, "detail", str(policy_exc)),
                    )
                )
                response_body = provider_response_body
                content = _serialize_passthrough_policy_exception(
                    output_policy_rejection
                )

        logging_response_body = (
            provider_response_body
            if output_policy_rejection is not None
            else response_body
        )
        passthrough_logging_payload["response_body"] = logging_response_body
        capture_passthrough_shape(
            mode="nonstream",
            provider=custom_llm_provider or endpoint_type.value,
            endpoint_type=endpoint_type,
            url_route=str(url),
            request_body=_parsed_body,
            response=response,
            upstream_request=getattr(response, "request", None),
            response_body=logging_response_body,
            response_content=(
                content
                if output_policy_rejection is None
                else json.dumps(
                    provider_response_body,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                if isinstance(provider_response_body, dict)
                else content
            ),
            litellm_call_id=litellm_call_id,
            extra_metadata={
                "stream": False,
                **_xai_oauth_send_auth_shape_metadata(request),
            },
        )
        end_time = datetime.now()
        async def _finalize_deferred_success() -> None:
            asyncio.create_task(
                pass_through_endpoint_logging.pass_through_async_success_handler(
                    httpx_response=response,
                    response_body=response_body,
                    url_route=str(url),
                    result="",
                    start_time=start_time,
                    end_time=end_time,
                    logging_obj=logging_obj,
                    operational_request=request,
                    cache_hit=False,
                    request_body=_parsed_body,
                    custom_llm_provider=custom_llm_provider,
                    **kwargs,
                )
            )
            try:
                from litellm.proxy.aawm_session_transfer.hooks import (
                    publish_transfer_terminal,
                )

                if _transfer_identity:
                    await publish_transfer_terminal(
                        _transfer_identity,
                        "completed",
                    )
            except Exception:
                verbose_proxy_logger.debug(
                    "Failed to publish session-transfer completed phase",
                    exc_info=True,
                )

        if (
            not defer_session_owner_promotion
            and not is_native_openai_responses_route
        ):
            asyncio.create_task(
                pass_through_endpoint_logging.pass_through_async_success_handler(
                    httpx_response=response,
                    response_body=response_body,
                    url_route=str(url),
                    result="",
                    start_time=start_time,
                    end_time=end_time,
                    logging_obj=logging_obj,
                    operational_request=request,
                    cache_hit=False,
                    request_body=_parsed_body,
                    custom_llm_provider=custom_llm_provider,
                    **kwargs,
                )
            )
        local_finalize_ms = _record_passthrough_duration(
            kwargs,
            metric_key="aawm_local_finalize_ms",
            span_name="proxy.post_response_finalize",
            start_time=finalize_started_at,
            end_time=end_time,
            span_metadata={"stage": "post_response_finalize", "stream": False},
        )
        duration_metadata = _ensure_passthrough_metadata(kwargs)
        request.state.aawm_passthrough_hidden_retry_count = (
            duration_metadata.get("aawm_passthrough_hidden_retry_count", 0)
        )
        request.state.aawm_passthrough_hidden_logical_retry_count = (
            duration_metadata.get(
                "aawm_passthrough_hidden_logical_retry_count",
                duration_metadata.get("aawm_passthrough_hidden_retry_count", 0),
            )
        )
        if duration_metadata:
            duration_metadata["aawm_total_proxy_overhead_ms"] = round(
                local_prepare_ms + local_finalize_ms, 3
            )
            duration_metadata["aawm_total_proxy_duration_ms"] = round(
                max(0.0, (end_time - start_time).total_seconds() * 1000.0), 3
            )

        ## CUSTOM HEADERS - `x-litellm-*`
        custom_headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=litellm_call_id,
            model_id=None,
            cache_key=None,
            api_base=str(url._uri_reference),
        )

        response_headers = HttpPassThroughEndpointHelpers.get_response_headers(
            headers=response.headers,
            custom_headers=custom_headers,
        )
        # Reconstructed bodies (watermark, reasoning stamp, function-name rewrite)
        # must not keep the upstream content-length.
        response_headers.pop("content-length", None)
        try:
            from litellm.proxy.aawm_session_transfer.hooks import (
                publish_transfer_terminal,
            )

            if (
                not defer_session_owner_promotion
                and not stream
                and _transfer_identity
                and not is_native_openai_responses_route
            ):
                await publish_transfer_terminal(_transfer_identity, "completed")
        except Exception:
            verbose_proxy_logger.debug(
                "Failed to publish session-transfer completed phase",
                exc_info=True,
            )
        _publish_openai_send_telemetry()
        publish_prompt_cache_attempts(
            request=request,
            metadata=passthrough_metadata,
            litellm_call_id=litellm_call_id,
        )
        if is_native_openai_responses_route:
            if output_policy_rejection is not None:
                disposition = OpenAIResponsesWireDisposition.FAILED
            else:
                response_status = (
                    response_body.get("status")
                    if isinstance(response_body, dict)
                    else None
                )
                if str(response_status or "").lower() == "completed":
                    disposition = OpenAIResponsesWireDisposition.COMPLETED
                elif str(response_status or "").lower() == "failed":
                    disposition = OpenAIResponsesWireDisposition.FAILED
                else:
                    disposition = OpenAIResponsesWireDisposition.INCOMPLETE

            wire_trace = OpenAIResponsesWireTrace()
            if output_policy_rejection is not None:
                wire_trace.record_policy_failure_from_exception(
                    output_policy_rejection
                )
            wire_trace.metadata["buffered_response_disposition"] = disposition.value

            async def _on_native_wire_disposition(
                final_disposition: OpenAIResponsesWireDisposition,
                trace: OpenAIResponsesWireTrace,
            ) -> None:
                _seal_current_prompt_cache_attempt(
                    request,
                    final_disposition.value,
                )
                publish_prompt_cache_attempts(
                    request=request,
                    metadata=passthrough_metadata,
                    litellm_call_id=litellm_call_id,
                )
                await _finalize_native_openai_responses_owner_wire_disposition(
                    request=request,
                    disposition=final_disposition,
                    trace=trace,
                )

            async def _on_native_wire_delivered(
                delivered_snapshot: Dict[str, Any],
            ) -> None:
                metadata = _ensure_passthrough_metadata(kwargs)
                metadata["aawm_delivered_wire_disposition"] = dict(
                    delivered_snapshot
                )
                delivered_disposition = str(
                    delivered_snapshot.get("disposition") or ""
                ).strip().lower()
                metadata["aawm_delivered_disposition"] = delivered_disposition
                transfer_phase = {
                    "completed": "completed",
                    "failed": "failed",
                    "incomplete": "failed",
                    "cancelled": "cancelled",
                    "disconnected": "disconnected",
                }.get(delivered_disposition, "failed")
                if _transfer_identity:
                    try:
                        from litellm.proxy.aawm_session_transfer.hooks import (
                            publish_transfer_terminal,
                        )

                        await publish_transfer_terminal(
                            _transfer_identity,
                            transfer_phase,
                        )
                    except Exception:
                        verbose_proxy_logger.debug(
                            "Failed to publish delivered session-transfer phase",
                            exc_info=True,
                        )
                await pass_through_endpoint_logging.pass_through_async_success_handler(
                    httpx_response=response,
                    response_body=response_body,
                    url_route=str(url),
                    result="",
                    start_time=start_time,
                    end_time=end_time,
                    logging_obj=logging_obj,
                    operational_request=request,
                    cache_hit=False,
                    request_body=_parsed_body,
                    custom_llm_provider=custom_llm_provider,
                    **kwargs,
                )

            wire_trace.register_post_finalization_callback(
                _on_native_wire_delivered
            )
            if native_managed_codex_turn_state_route:
                wire_trace.register_response_start_callback(
                    _codex_turn_state_response_start_callback(
                        immutable_openai_binding=immutable_openai_binding,
                        scope=codex_turn_scope,
                    )
                )
            bind_openai_responses_wire_trace_to_request(request, wire_trace)
            response_to_return = OpenAIResponsesBufferedResponse(
                content=content,
                wire_trace=wire_trace,
                disposition=disposition,
                on_disposition=_on_native_wire_disposition,
                status_code=(
                    output_policy_rejection.status_code
                    if output_policy_rejection is not None
                    else response.status_code
                ),
                headers=response_headers,
            )
        else:
            response_to_return = Response(
                content=content,
                status_code=response.status_code,
                headers=response_headers,
            )
        if deferred_success_holder is not None:
            deferred_success_holder.set_finalizer(_finalize_deferred_success)
        if operational_request_token is not None:
            _operational_passthrough_request.reset(operational_request_token)
        return bind_deferred_success_holder(
            response_to_return,
            deferred_success_holder,
        )
    except asyncio.CancelledError:
        if operational_request_token is not None:
            _operational_passthrough_request.reset(operational_request_token)
        # D1-802: the request-wide handler is the only one covering the
        # reservation -> dispatch window.  Still-reserved attempts never
        # entered transport; already-dispatched attempts are untouched.
        mark_prompt_cache_request_aborted(request)
        _seal_current_prompt_cache_attempt(request, "cancelled")
        publish_prompt_cache_attempts(
            request=request,
            metadata=passthrough_metadata,
            litellm_call_id=litellm_call_id,
        )
        try:
            await _aawm_session_owner_on_upstream_result(
                request=request,
                success=False,
                defer_session_owner_promotion=defer_session_owner_promotion,
            )
        except Exception:
            verbose_proxy_logger.debug(
                "Failed to release session-owner lease after pass-through "
                "cancellation",
                exc_info=True,
            )
        if deferred_success_holder is not None:
            await deferred_success_holder.finalize_failure(phase="cancelled")
        raise
    except Exception as e:
        if operational_request_token is not None:
            _operational_passthrough_request.reset(operational_request_token)
        mark_prompt_cache_request_aborted(request)
        _seal_current_prompt_cache_attempt(request, "failed")
        publish_prompt_cache_attempts(
            request=request,
            metadata=passthrough_metadata,
            litellm_call_id=litellm_call_id,
        )
        if deferred_success_holder is not None:
            await deferred_success_holder.finalize_failure()
        _publish_openai_send_telemetry()
        replay_blocked = getattr(e, "aawm_openai_wire_replay_blocked", False)
        if not replay_blocked:
            pending_cleanup = getattr(request.state, "aawm_precommit_cleanup_tasks", None)
            if not isinstance(pending_cleanup, set) or not pending_cleanup:
                await close_active_upstream_response(request)
            try:
                await _aawm_session_owner_on_upstream_result(
                    request=request,
                    success=False,
                    defer_session_owner_promotion=defer_session_owner_promotion,
                )
            except Exception:
                verbose_proxy_logger.debug(
                    "Failed to release session-owner lease on pass-through "
                    "exception",
                    exc_info=True,
                )
        custom_headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=litellm_call_id,
            model_id=None,
            cache_key=None,
            api_base=str(url._uri_reference) if url else None,
        )
        status_code = _extract_exception_status_code(e)
        suppress_retryable_failure_logging = (
            status_code in retryable_status_codes if status_code is not None else False
        )
        if error_log_context is None:
            error_log_context = _build_passthrough_error_log_context(
                request=request,
                url=url,
                parsed_body=_parsed_body,
                kwargs=kwargs,
                passthrough_logging_metadata=passthrough_logging_metadata,
                final_headers=headers,
                custom_headers=route_custom_headers,
                custom_llm_provider=custom_llm_provider,
                status_code=status_code,
                litellm_call_id=litellm_call_id,
            )
        else:
            error_log_context = {
                **error_log_context,
                "status_code": status_code,
            }
        # Preserve safe provider/account attribution on terminal errors. The
        # selected candidate is already bound to request state by alias
        # routing; copy only non-secret identity fields into the error context.
        candidate_context = current_candidate_context(request)
        if isinstance(candidate_context, dict):
            for context_key, candidate_key in (
                ("provider", "provider"),
                ("model", "model"),
                ("route_family", "route_family"),
                ("account_hash", "account_hash"),
                ("account_lane", "lane_key"),
            ):
                value = candidate_context.get(candidate_key)
                if (
                    value not in (None, "")
                    and error_log_context.get(context_key) in (None, "")
                ):
                    error_log_context[context_key] = value
        detail = getattr(e, "detail", None)
        detail_mapping = detail if isinstance(detail, Mapping) else {}
        provider_returned = getattr(e, "_aawm_provider_returned", None)
        if not isinstance(provider_returned, bool):
            provider_returned = getattr(e, "provider_returned", None)
        if not isinstance(provider_returned, bool):
            provider_returned = detail_mapping.get("provider_returned")
        if isinstance(provider_returned, bool):
            error_log_context["provider_returned"] = provider_returned
        attempted_provider_call = getattr(e, "attempted_provider_call", None)
        if not isinstance(attempted_provider_call, bool):
            attempted_provider_call = detail_mapping.get("attempted_provider_call")
        if isinstance(attempted_provider_call, bool):
            error_log_context["attempted_provider_call"] = attempted_provider_call
        failure_phase = getattr(e, "failure_phase", None)
        if isinstance(failure_phase, str) and failure_phase:
            error_log_context["failure_phase"] = failure_phase
        if error_log_context.get("upstream_status_code") is None:
            upstream_status_code = getattr(e, "upstream_status_code", None)
            if upstream_status_code is None:
                upstream_status_code = getattr(
                    getattr(e, "response", None),
                    "status_code",
                    None,
                )
            if upstream_status_code is None:
                error_detail = detail_mapping.get("error")
                if isinstance(error_detail, Mapping):
                    upstream_status_code = error_detail.get("upstream_status_code")
            if upstream_status_code is None:
                upstream_status_code = detail_mapping.get("upstream_status_code")
            if upstream_status_code is not None:
                error_log_context["upstream_status_code"] = upstream_status_code
        error_log_context = _enrich_passthrough_error_log_context_for_request_shape_422(
            error_log_context=error_log_context,
            exc=e,
        )
        suppress_terminal_failure_traceback = (
            _should_log_passthrough_terminal_failure_without_traceback(
                exc=e,
                kwargs=kwargs,
                status_code=status_code,
            )
        )
        suppress_alias_intermediate_safety_policy_denial = (
            _is_passthrough_alias_managed_safety_policy_denial(
                exc=e,
                status_code=status_code,
                error_log_context=error_log_context,
            )
        )
        if suppress_alias_intermediate_safety_policy_denial:
            error_log_context = {
                **error_log_context,
                "failure_kind": "safety_policy_denied",
                "failure_class": "safety_policy_denied",
            }
        suppress_provider_rate_limit_traceback = (
            _is_passthrough_expected_provider_rate_limit(status_code=status_code)
        )
        suppress_handled_http_client_error_traceback = bool(
            isinstance(e, HTTPException)
            and status_code is not None
            and status.HTTP_400_BAD_REQUEST
            <= status_code
            < status.HTTP_500_INTERNAL_SERVER_ERROR
        )
        # Provider-specific classifiers via registry-style dispatch (RR-056 #3).
        # Logging and traceback suppression are driven from classification fields
        # so registry failure_kind / log_message stay the single source of truth.
        _provider_failure_classifications = (
            _run_passthrough_provider_failure_classifiers(
                request=request,
                url=url,
                custom_llm_provider=custom_llm_provider,
                status_code=status_code,
                exc=e,
            )
        )
        # Prefer first match; registry short-circuits after first hit.
        _provider_failure_classification = (
            _provider_failure_classifications[0]
            if _provider_failure_classifications
            else None
        )
        _skip_post_call_failure_hook_for_provider_classification = bool(
            _provider_failure_classification is not None
            and getattr(
                _provider_failure_classification,
                "skip_post_call_failure_hook",
                False,
            )
        )
        route_failure_summary = (
            getattr(_provider_failure_classification, "log_error_summary", None)
            if _provider_failure_classification is not None
            else None
        ) or _get_passthrough_handled_http_error_summary(
            e,
            status_code=status_code,
        )
        direct_codex_account_quota_failure = (
            _is_direct_codex_usage_limit_error_for_rollup(e)
        )
        suppress_direct_codex_account_quota_rollup = (
            isinstance(
                selected_openai_account_context := getattr(
                    getattr(request, "state", None),
                    "aawm_codex_oauth_selected_account",
                    None,
                ),
                Mapping,
            )
            and selected_openai_account_context.get("account_hash") is not None
            and getattr(
                getattr(request, "state", None),
                "aawm_openai_fault_plan_direct_terminal_recorded",
                False,
            )
            is not True
            and direct_codex_account_quota_failure
        )
        if not suppress_direct_codex_account_quota_rollup and not (
            _is_handled_session_owner_redispatch_required(
                e,
                status_code=status_code,
            )
        ):
            route_failure_recorded = record_aawm_route_rollup_failure(
                kwargs,
                message=route_failure_summary,
            )
            request_state = getattr(request, "state", None)
            if (
                route_failure_recorded
                and not direct_codex_account_quota_failure
                and getattr(
                    request_state,
                    "aawm_openai_fault_plan_direct_tracking",
                    False,
                )
                is True
            ):
                setattr(
                    request_state,
                    "aawm_openai_fault_plan_direct_non_quota_failure_recorded",
                    True,
                )
        if suppress_retryable_failure_logging:
            verbose_proxy_logger.debug(
                "Pass through endpoint received retryable upstream status=%s; deferring failure logging to adapter handling",
                status_code,
            )
        elif suppress_alias_intermediate_safety_policy_denial:
            verbose_proxy_logger.debug(
                "Pass through endpoint deferred alias-managed safety denial status=%s to alias fallback handling",
                status_code,
                extra=error_log_context,
            )
        elif suppress_provider_rate_limit_traceback:
            verbose_proxy_logger.debug(
                "Pass through endpoint recorded expected upstream rate limit in route rollup status=%s error=%s",
                status_code,
                route_failure_summary,
                extra={
                    **error_log_context,
                    "failure_kind": "expected_provider_rate_limit",
                },
            )
        elif _provider_failure_classification is not None:
            classification = _provider_failure_classification
            log_message = (
                classification.log_message
                or "Pass through endpoint surfaced known provider failure status=%s error=%s"
            )
            log_extra = {
                **error_log_context,
            }
            if classification.failure_kind:
                log_extra["failure_kind"] = classification.failure_kind
            log_level = (classification.log_level or "warning").lower()
            log_fn = (
                verbose_proxy_logger.error
                if log_level == "error"
                else (
                    verbose_proxy_logger.info
                    if log_level == "info"
                    else (
                        verbose_proxy_logger.debug
                        if log_level == "debug"
                        else verbose_proxy_logger.warning
                    )
                )
            )
            log_fn(
                log_message,
                status_code,
                getattr(classification, "log_error_summary", None)
                or route_failure_summary,
                extra=log_extra,
            )
        elif error_log_context.get("failure_kind") == (
            "request_shape_deserialization_failed"
        ):
            try:
                agent_session_killed = _is_passthrough_agent_terminal_error_context(
                    error_log_context
                )
                if agent_session_killed:
                    _ = persist_agent_terminal_error(
                        error_context=error_log_context,
                        terminal_outcome="request_rejected",
                        fallback_result="none",
                        redispatch_required=False,
                        agent_session_killed=True,
                    )
            except Exception:
                verbose_proxy_logger.debug(
                    "Failed to append request-shape terminal error intake",
                    exc_info=True,
                )
            _emit_aawm_terminal_error(
                {
                    "event_type": "request_shape_deserialization_failed",
                    "endpoint": error_log_context.get("endpoint"),
                    "alias_family": error_log_context.get("route_family"),
                    "alias_model": error_log_context.get("model_alias"),
                    "selected_provider": error_log_context.get("provider"),
                    "selected_model": error_log_context.get("model"),
                    "selected_route": (
                        error_log_context.get("route_family")
                        or error_log_context.get("upstream_url")
                    ),
                    "status_code": status_code,
                    "error_code": "request_shape_deserialization_failed",
                    "failure_class": (
                        error_log_context.get("failure_class")
                        or error_log_context.get(
                            "aawm_passthrough_request_shape_error_class"
                        )
                        or "request_shape_deserialization_failed"
                    ),
                    "failure_phase": (
                        error_log_context.get("failure_phase")
                        or "request_shape_deserialization"
                    ),
                    "attempted_provider_call": True,
                    "redispatch_required": False,
                    "terminal_outcome": "request_rejected",
                    "fallback_result": "none",
                    "correlation_id": error_log_context.get("litellm_call_id"),
                },
                marker=getattr(request, "state", None) or error_log_context,
            )
        elif suppress_handled_http_client_error_traceback:
            handled_error_summary = _get_passthrough_handled_http_error_summary(
                e,
                status_code=status_code,
            )
            _emit_openai_encrypted_reasoning_redispatch_terminal_error(
                e,
                marker=getattr(request, "state", None) or error_log_context,
                correlation_id=error_log_context.get("litellm_call_id"),
            )
            emit_aawm_error_intake_only(
                verbose_proxy_logger,
                "Pass through endpoint surfaced handled client/provider error status=%s error=%s",
                status_code,
                handled_error_summary,
                extra={
                    **error_log_context,
                    "failure_kind": "handled_upstream_client_error",
                },
            )
            verbose_proxy_logger.debug(
                "Pass through endpoint recorded handled client/provider error in route rollup status=%s error=%s",
                status_code,
                route_failure_summary,
                extra={
                    **error_log_context,
                    "failure_kind": "handled_upstream_client_error",
                },
            )
        elif suppress_terminal_failure_traceback:
            hidden_retry_metadata = _ensure_passthrough_metadata(kwargs)
            request.state.aawm_passthrough_hidden_retry_count = (
                hidden_retry_metadata.get("aawm_passthrough_hidden_retry_count", 0)
            )
            request.state.aawm_passthrough_hidden_logical_retry_count = (
                hidden_retry_metadata.get(
                    "aawm_passthrough_hidden_logical_retry_count",
                    hidden_retry_metadata.get(
                        "aawm_passthrough_hidden_retry_count",
                        0,
                    ),
                )
            )
            hidden_retry_failure_classification = hidden_retry_metadata.get(
                "aawm_passthrough_hidden_retry_failure_classification"
            )
            terminal_failure_context = {
                **error_log_context,
                "failure_kind": _get_passthrough_terminal_failure_kind(
                    hidden_retry_failure_classification=hidden_retry_failure_classification,
                ),
                "hidden_retry_final_outcome": hidden_retry_metadata.get(
                    "aawm_passthrough_hidden_retry_final_outcome"
                ),
                "hidden_retry_failure_classification": hidden_retry_failure_classification,
                "hidden_retry_count": hidden_retry_metadata.get(
                    "aawm_passthrough_hidden_retry_count"
                ),
                "hidden_logical_retry_count": hidden_retry_metadata.get(
                    "aawm_passthrough_hidden_logical_retry_count",
                    hidden_retry_metadata.get(
                        "aawm_passthrough_hidden_retry_count"
                    ),
                ),
            }
            verbose_proxy_logger.error(
                (
                    "Pass through endpoint exhausted hidden retries for upstream failure "
                    "status=%s error=%s final_outcome=%s logical_retry_count=%s"
                ),
                status_code,
                str(e),
                hidden_retry_metadata.get(
                    "aawm_passthrough_hidden_retry_final_outcome"
                ),
                hidden_retry_metadata.get(
                    "aawm_passthrough_hidden_logical_retry_count",
                    hidden_retry_metadata.get(
                        "aawm_passthrough_hidden_retry_count"
                    ),
                ),
                extra=terminal_failure_context,
                exc_info=False,
            )
        else:
            verbose_proxy_logger.exception(
                "litellm.proxy.proxy_server.pass_through_endpoint(): Exception occured - {}".format(
                    str(e)
                ),
                extra=error_log_context,
            )

        #########################################################
        # Monitoring: Trigger post_call_failure_hook
        # for pass through endpoint failure
        #########################################################
        if (
            error_log_context.get("failure_kind")
            == "request_shape_deserialization_failed"
        ):
            request_payload = _build_passthrough_request_shape_failure_request_payload(
                error_log_context=error_log_context,
                kwargs=kwargs,
                custom_llm_provider=custom_llm_provider,
            )
        else:
            request_payload = dict(_parsed_body or {})
            # add user_api_key_dict, litellm_call_id, passthrough_logging_payloa for logging
            if kwargs:
                for key, value in kwargs.items():
                    request_payload[key] = value

            if (
                "model" not in request_payload
                and _parsed_body
                and isinstance(_parsed_body, dict)
            ):
                request_payload["model"] = _parsed_body.get("model", "")
            if "custom_llm_provider" not in request_payload and custom_llm_provider:
                request_payload["custom_llm_provider"] = custom_llm_provider
            request_litellm_params = request_payload.setdefault("litellm_params", {})
            if isinstance(request_litellm_params, dict):
                request_metadata = request_litellm_params.setdefault("metadata", {})
                if isinstance(request_metadata, dict):
                    request_metadata.update(passthrough_metadata)
            _enrich_passthrough_failure_request_payload(
                request_payload=request_payload,
                request=request,
                url=url,
                custom_llm_provider=custom_llm_provider,
            )

        traceback_str = None
        provider_classification_suppresses_traceback = bool(
            _provider_failure_classification is not None
            and _provider_failure_classification.suppress_traceback
        )
        if (
            not suppress_terminal_failure_traceback
            and not suppress_alias_intermediate_safety_policy_denial
            and not suppress_provider_rate_limit_traceback
            and not suppress_handled_http_client_error_traceback
            and not provider_classification_suppresses_traceback
            and error_log_context.get("failure_kind")
            != "request_shape_deserialization_failed"
        ):
            traceback_str = traceback.format_exc(
                limit=MAXIMUM_TRACEBACK_LINES_TO_LOG,
            )
        if (
            not suppress_retryable_failure_logging
            and not suppress_alias_intermediate_safety_policy_denial
            and not _skip_post_call_failure_hook_for_provider_classification
            and not getattr(e, "aawm_call_ledger_exhausted", False)
            and not getattr(e, "aawm_openai_wire_replay_blocked", False)
        ):
            try:
                # Match common_request_processing / auth_exception_handler: callbacks may
                # return a transformed HTTPException for the client-visible error (RR-056 #5).
                transformed_exception = await proxy_logging_obj.post_call_failure_hook(
                    user_api_key_dict=user_api_key_dict,
                    original_exception=e,
                    request_data=request_payload,
                    traceback_str=traceback_str,
                )
                # Only apply real exceptions; AsyncMock() defaults are truthy and
                # would otherwise clobber the upstream status_code (RR-056 #5).
                if isinstance(transformed_exception, BaseException):
                    e = transformed_exception
                    status_code = _extract_exception_status_code(e) or status_code
            finally:
                await _direct_capture_xai_passthrough_failure(
                    user_api_key_dict=user_api_key_dict,
                    original_exception=e,
                    request_payload=request_payload,
                    traceback_str=traceback_str,
                    url=url,
                    custom_llm_provider=custom_llm_provider,
                )

        #########################################################

        try:
            from litellm.proxy.aawm_session_transfer.hooks import (
                build_transfer_identity,
                publish_transfer_terminal,
            )

            if not stream:
                identity = _transfer_identity
                if not identity:
                    identity = build_transfer_identity(
                        request=request,
                        request_body=_parsed_body
                        if isinstance(_parsed_body, dict)
                        else None,
                        logging_obj=logging_obj,
                        kwargs=kwargs,
                        litellm_call_id=litellm_call_id,
                        url_route=str(url) if url is not None else None,
                        custom_llm_provider=custom_llm_provider,
                        stream_path="pass_through",
                    )
                if identity:
                    await publish_transfer_terminal(identity, "failed")
        except Exception:
            verbose_proxy_logger.debug(
                "Failed to publish session-transfer failed phase",
                exc_info=True,
            )

        if isinstance(e, ProviderCallReplayBlocked) or getattr(
            e,
            "aawm_openai_wire_replay_blocked",
            False,
        ):
            proxy_exc = ProxyException(
                message=str(e),
                type="openai_wire_replay_blocked",
                param="model",
                code=status_code or status.HTTP_409_CONFLICT,
                headers={
                    **(custom_headers or {}),
                    **_get_passthrough_terminal_wire_headers(e),
                },
            )
            setattr(proxy_exc, "detail", getattr(e, "detail", None))
            setattr(
                proxy_exc,
                "status_code",
                status_code or getattr(e, "status_code", status.HTTP_409_CONFLICT),
            )
            setattr(proxy_exc, "aawm_openai_wire_replay_blocked", True)
            setattr(proxy_exc, "attempted_provider_call", False)
            setattr(proxy_exc, "wire_commitment", getattr(e, "wire_commitment", None))
            setattr(proxy_exc, "ledger_snapshot", getattr(e, "ledger_snapshot", None))
            raise proxy_exc
        if getattr(e, "aawm_cleanup_timeout", False):
            proxy_exc = ProxyException(
                message=e.message, type="server_error", param=None, code=503,
                headers={**(custom_headers or {}), "Retry-After": "1"},
            )
            setattr(proxy_exc, "detail", e.detail)
            setattr(proxy_exc, "aawm_cleanup_timeout", True)
            raise proxy_exc
        if isinstance(e, ProviderCallLedgerExhausted):
            proxy_exc = ProxyException(
                message=str(e),
                type="provider_call_ledger_exhausted",
                param="model",
                code=status_code or status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={
                    **(custom_headers or {}),
                    **_get_passthrough_terminal_wire_headers(e),
                },
            )
            setattr(proxy_exc, "detail", e.detail)
            setattr(proxy_exc, "status_code", status_code or e.status_code)
            setattr(proxy_exc, "aawm_call_ledger_exhausted", True)
            setattr(proxy_exc, "attempted_provider_call", False)
            setattr(proxy_exc, "ledger_snapshot", e.ledger_snapshot)
            raise proxy_exc
        if isinstance(e, HTTPException):
            proxy_exc = ProxyException(
                message=getattr(e, "message", str(getattr(e, "detail", str(e)))),
                type=getattr(e, "type", "None"),
                param=getattr(e, "param", "None"),
                code=status_code
                if status_code is not None
                else getattr(e, "status_code", status.HTTP_400_BAD_REQUEST),
                headers={
                    **(custom_headers or {}),
                    **_get_passthrough_terminal_wire_headers(e),
                },
            )
            setattr(proxy_exc, "detail", getattr(e, "detail", None))
            upstream_headers = getattr(e, "headers", None)
            if isinstance(upstream_headers, dict):
                setattr(
                    proxy_exc,
                    "upstream_headers",
                    {
                        str(header_name): str(header_value)
                        for header_name, header_value in upstream_headers.items()
                    },
                )
        else:
            error_msg = f"{str(e)}"
            proxy_exc = ProxyException(
                message=getattr(e, "message", error_msg),
                type=getattr(e, "type", "None"),
                param=getattr(e, "param", "None"),
                code=status_code
                if status_code is not None
                else getattr(e, "status_code", 500),
                headers={
                    **(custom_headers or {}),
                    **_get_passthrough_terminal_wire_headers(e),
                },
            )
        if getattr(e, "_aawm_provider_returned", False):
            setattr(proxy_exc, "_aawm_provider_returned", True)
        # Keep the provider's typed precommit evidence private to the retry
        # owner. The wire-facing ProxyException retains its sanitized detail.
        failure = e.__cause__ if isinstance(e, HTTPException) else e
        if (
            caller_managed_hidden_retry
            and getattr(request.state, "aawm_direct_codex_oauth_inventory", False)
            and isinstance(failure, ResponsesStreamPreCommitFailure)
            and failure.error_class == "upstream_transient_internal"
            and failure.provider_returned
        ):
            setattr(proxy_exc, "_aawm_provider_returned", True)
            setattr(proxy_exc, "_aawm_direct_transient_failure", failure)
        raise proxy_exc


def _update_metadata_with_tags_in_header(request: Request, metadata: dict) -> dict:
    """
    If tags are in the request headers, add them to the metadata

    Used for google and vertex JS SDKs, and Azure passthrough
    Checks both 'tags' and 'x-litellm-tags' headers
    """
    tags_to_add = []

    # Check for 'tags' header first
    _tags = request.headers.get("tags")
    if _tags:
        tags_to_add.extend([tag.strip() for tag in _tags.split(",")])

    _tags = request.headers.get("x-litellm-tags")
    if _tags:
        tags_to_add.extend([tag.strip() for tag in _tags.split(",")])

    # Only add tags key if there are tags to add
    if tags_to_add:
        if "tags" not in metadata:
            metadata["tags"] = []
        metadata["tags"].extend(tags_to_add)

    return metadata


async def _parse_request_data_by_content_type(
    request: Request,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    """
    Parse request data based on content type.

    Handles JSON, multipart/form-data, and URL-encoded form data.

    Returns:
        Tuple of (query_params_data, custom_body_data, file_data, stream)
    """
    content_type = request.headers.get("content-type", "")

    query_params_data = None
    custom_body_data = None
    file_data = None
    stream = None

    if "application/json" in content_type:
        # ✅ Handle JSON
        try:
            body = await request.json()
            query_params_data = body.get("query_params")
            custom_body_data = body.get("custom_body")
            stream = body.get("stream")
        except json.JSONDecodeError:
            # Handle requests with no body (e.g., DELETE requests)
            pass
    elif "multipart/form-data" in content_type:
        # ✅ Try to parse as JSON first (handles misconfigured clients sending JSON with multipart content-type)
        # If that fails, skip parsing - pass_through_request will handle actual multipart
        try:
            body = await request.json()
            # Successfully parsed as JSON - treat as JSON body
            query_params_data = body.get("query_params")
            custom_body_data = body.get("custom_body")
            stream = body.get("stream")
            # If custom_body is not set, use the entire body
            if custom_body_data is None and body:
                custom_body_data = body
        except (json.JSONDecodeError, Exception):
            # Not JSON - this is actual multipart data
            # Skip parsing here to avoid consuming the request body stream
            # make_multipart_http_request will handle it
            pass

    elif "application/x-www-form-urlencoded" in content_type:
        # ✅ Handle URL-encoded form data
        form = await request.form()
        query_params_data = form.get("query_params")
        custom_body_data = form.get("custom_body")

    else:
        # ✅ Fallback: maybe no body, just query params
        query_params_data = dict(request.query_params) or None

    return query_params_data, custom_body_data, file_data, stream


def _resolve_url_route_target_params(
    target_params: Dict[str, Any], fallback_values: Dict[str, Any]
) -> Dict[str, Any]:
    """Prefer registry values while preserving captured factory fallbacks."""
    resolved_values = dict(fallback_values)
    for param_name, metadata_value in target_params.items():
        if param_name in resolved_values:
            resolved_values[param_name] = metadata_value
    return resolved_values


def create_pass_through_route(
    endpoint,
    target: str,
    custom_headers: Optional[dict] = None,
    _forward_headers: Optional[bool] = False,
    _merge_query_params: Optional[bool] = False,
    dependencies: Optional[List] = None,
    include_subpath: Optional[bool] = False,
    cost_per_request: Optional[float] = None,
    custom_llm_provider: Optional[str] = None,
    is_streaming_request: Optional[bool] = False,
    query_params: Optional[dict] = None,
    default_query_params: Optional[dict] = None,
    guardrails: Optional[Dict[str, Any]] = None,
    egress_credential_family: Optional[str] = None,
    expected_target_family: Optional[str] = None,
    managed_xai_oauth_request: bool = False,
    egress_selected_openai_headers: Optional[dict] = None,
    allowed_forward_headers: Optional[list[str]] = None,
    allowed_pass_through_prefixed_headers: Optional[list[str]] = None,
    blocked_pass_through_prefixed_headers: Optional[list[str]] = None,
    caller_managed_hidden_retry: bool = False,
    defer_session_owner_promotion: bool = False,
    responses_wire_owned: bool = False,
):
    # check if target is an adapter.py or a url
    from litellm._uuid import uuid
    from litellm.proxy.types_utils.utils import get_instance_fn

    try:
        if isinstance(target, CustomLogger):
            adapter = target
        else:
            adapter = get_instance_fn(value=target)
        adapter_id = str(uuid.uuid4())
        litellm.adapters = [{"id": adapter_id, "adapter": adapter}]

        async def endpoint_func(  # type: ignore
            request: Request,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
            subpath: str = "",  # captures sub-paths when include_subpath=True
            custom_body: Optional[
                dict
            ] = None,  # accepted for signature compatibility with URL-based path; not forwarded because chat_completion_pass_through_endpoint does not support it
        ):
            return await chat_completion_pass_through_endpoint(
                fastapi_response=fastapi_response,
                request=request,
                adapter_id=adapter_id,
                user_api_key_dict=user_api_key_dict,
            )

    except Exception:
        verbose_proxy_logger.debug("Defaulting to target being a url.")

        async def endpoint_func(  # type: ignore
            request: Request,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
            subpath: str = "",  # captures sub-paths when include_subpath=True
            custom_body: Optional[
                dict
            ] = None,  # caller-supplied body takes precedence over request-parsed body
        ):
            from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
                InitPassThroughEndpointHelpers,
            )

            # Only keyed callables claim registry ownership. An unkeyed
            # callable remains an intentional static mapped route, while a
            # retired or malformed key must not recover captured defaults.
            route_key = getattr(
                endpoint_func, "_aawm_pass_through_registry_key", None
            )
            if route_key is not None and (
                not isinstance(route_key, str)
                or route_key not in _registered_pass_through_routes
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={"error": "Retired pass-through route."},
                )

            path = request.url.path

            # Parse request data based on content type
            (
                query_params_data,
                custom_body_data,
                file_data,
                stream,
            ) = await _parse_request_data_by_content_type(request)

            # Single registered-route fetch (RR-056 #10). Prefer one index
            # lookup for existence + params. Mapped LiteLLM routes without
            # registry metadata use the cheap mapped-route check (no second
            # full registry scan).
            passthrough_params = (
                InitPassThroughEndpointHelpers.get_registered_pass_through_route(
                    route=path, method=request.method
                )
            )
            if passthrough_params is None and not (
                InitPassThroughEndpointHelpers._is_mapped_pass_through_route(path)
            ):
                raise HTTPException(
                    status_code=404,
                    detail=f"Pass-through endpoint {endpoint} not found. This could have been deleted or not yet added to the proxy.",
                )
            target_params = {
                "target": target,
                "custom_headers": custom_headers,
                "forward_headers": _forward_headers,
                "merge_query_params": _merge_query_params,
                "cost_per_request": cost_per_request,
                "guardrails": guardrails,
                "default_query_params": default_query_params,
                "egress_credential_family": egress_credential_family,
                "expected_target_family": expected_target_family,
                "managed_xai_oauth_request": managed_xai_oauth_request,
                "egress_selected_openai_headers": egress_selected_openai_headers,
                "allowed_forward_headers": allowed_forward_headers,
                "allowed_pass_through_prefixed_headers": allowed_pass_through_prefixed_headers,
                "blocked_pass_through_prefixed_headers": blocked_pass_through_prefixed_headers,
                "caller_managed_hidden_retry": caller_managed_hidden_retry,
            }

            if passthrough_params is not None:
                target_params.update(passthrough_params.get("passthrough_params", {}))

            # Registry metadata is authoritative for values it provides.
            # A partial entry falls back to the captured factory value
            # without treating an absent value as an explicit empty.
            registry_values = _resolve_url_route_target_params(
                target_params=target_params,
                fallback_values={
                    "target": target,
                    "custom_headers": custom_headers,
                    "forward_headers": _forward_headers,
                    "merge_query_params": _merge_query_params,
                    "cost_per_request": cost_per_request,
                    "guardrails": guardrails,
                    "default_query_params": default_query_params,
                    "egress_credential_family": egress_credential_family,
                    "expected_target_family": expected_target_family,
                    "managed_xai_oauth_request": managed_xai_oauth_request,
                    "allowed_forward_headers": allowed_forward_headers,
                    "allowed_pass_through_prefixed_headers": allowed_pass_through_prefixed_headers,
                    "blocked_pass_through_prefixed_headers": blocked_pass_through_prefixed_headers,
                },
            )
            (
                param_target,
                param_custom_headers,
                param_forward_headers,
                param_merge_query_params,
                param_cost_per_request,
                param_guardrails,
                param_default_query_params,
                param_egress_credential_family,
                param_expected_target_family,
                param_managed_xai_oauth_request,
                param_allowed_forward_headers,
                param_allowed_pass_through_prefixed_headers,
                param_blocked_pass_through_prefixed_headers,
            ) = registry_values.values()
            # Retry ownership is executable control flow. Route metadata must
            # not turn a direct native OpenAI request into a caller-managed
            # retry with no outer owner; callers must opt in explicitly.
            param_caller_managed_hidden_retry = bool(caller_managed_hidden_retry)
            from litellm.proxy.pass_through_endpoints.aawm_alias_routing.alpha_probe_control import (
                resolve_alpha_overload_probe,
            )

            # Construct the full target URL with subpath if needed
            full_target = (
                HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
                    base_target=cast(str, param_target),
                    subpath=subpath,
                    include_subpath=include_subpath,
                )
            )

            # Ensure custom_headers is a dict
            headers_dict = (
                param_custom_headers if isinstance(param_custom_headers, dict) else {}
            )

            # Keep omitted query parameters distinct from an explicit empty
            # replacement map so pass_through_request can apply its fallback
            # and query-default precedence without inventing an empty override.
            if isinstance(query_params_data, dict):
                request_query_params = dict(query_params_data)
            elif query_params_data is None:
                request_query_params = None
            else:
                request_query_params = {"query_params": query_params_data}
            final_query_params: Optional[dict] = (
                request_query_params
                if query_params is None
                else {
                    **(request_query_params or {}),
                    **query_params,
                }
            )
            # Caller-supplied custom_body takes precedence over the request-parsed body
            final_custom_body: Optional[dict] = None
            if custom_body is not None:
                final_custom_body = custom_body
            elif isinstance(custom_body_data, dict):
                final_custom_body = custom_body_data

            resolve_alpha_overload_probe(
                request,
                user_api_key_dict=user_api_key_dict,
                request_body=final_custom_body,
            )

            return await pass_through_request(  # type: ignore
                request=request,
                target=full_target,
                custom_headers=headers_dict,
                user_api_key_dict=user_api_key_dict,
                forward_headers=cast(Optional[bool], param_forward_headers),
                merge_query_params=cast(Optional[bool], param_merge_query_params),
                query_params=final_query_params,
                default_query_params=cast(Optional[dict], param_default_query_params),
                stream=is_streaming_request or stream,
                custom_body=final_custom_body,
                cost_per_request=cast(Optional[float], param_cost_per_request),
                custom_llm_provider=custom_llm_provider,
                guardrails_config=cast(Optional[dict], param_guardrails),
                egress_credential_family=cast(
                    Optional[str], param_egress_credential_family
                ),
                expected_target_family=cast(
                    Optional[str], param_expected_target_family
                ),
                managed_xai_oauth_request=bool(param_managed_xai_oauth_request),
                egress_selected_openai_headers=egress_selected_openai_headers,
                allowed_forward_headers=cast(
                    Optional[list[str]], param_allowed_forward_headers
                ),
                allowed_pass_through_prefixed_headers=cast(
                    Optional[list[str]], param_allowed_pass_through_prefixed_headers
                ),
                blocked_pass_through_prefixed_headers=cast(
                    Optional[list[str]], param_blocked_pass_through_prefixed_headers
                ),
                caller_managed_hidden_retry=bool(param_caller_managed_hidden_retry),
                # Promotion belongs to the calling handler, not route metadata.
                defer_session_owner_promotion=defer_session_owner_promotion,
                responses_wire_owned=responses_wire_owned,
            )

    return endpoint_func


def create_websocket_passthrough_route(
    endpoint: str,
    target: str,
    custom_headers: Optional[dict] = None,
    _forward_headers: Optional[bool] = False,
    dependencies: Optional[List] = None,
    cost_per_request: Optional[float] = None,
):
    """
    Create a WebSocket passthrough route function.

    Args:
        endpoint: The endpoint path (for logging purposes)
        target: The target WebSocket URL (e.g., "wss://api.example.com/ws")
        custom_headers: Custom headers to include in the WebSocket connection
        _forward_headers: Whether to forward incoming headers
        dependencies: FastAPI dependencies to inject

    Returns:
        A WebSocket passthrough function that can be registered with app.websocket()
    """
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    async def websocket_endpoint_func(
        websocket: WebSocket,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth_websocket),
        **kwargs,  # For additional query parameters
    ):
        """
        WebSocket passthrough endpoint function.

        This function handles the WebSocket connection by:
        1. Accepting the incoming WebSocket connection
        2. Establishing a connection to the target WebSocket
        3. Forwarding messages bidirectionally
        4. Handling connection cleanup
        """
        return await websocket_passthrough_request(
            websocket=websocket,
            target=target,
            custom_headers=custom_headers or {},
            user_api_key_dict=user_api_key_dict,
            forward_headers=_forward_headers,
            endpoint=endpoint,
            cost_per_request=cost_per_request,
            accept_websocket=True,  # Generic usage should accept the WebSocket
        )

    return websocket_endpoint_func


async def websocket_passthrough_request(  # noqa: PLR0915
    websocket: WebSocket,
    target: str,
    custom_headers: dict,
    user_api_key_dict: UserAPIKeyAuth,
    forward_headers: Optional[bool] = False,
    endpoint: Optional[str] = None,
    cost_per_request: Optional[float] = None,
    accept_websocket: bool = True,
):
    """
    WebSocket passthrough request handler.

    Args:
        websocket: The incoming WebSocket connection
        target: The target WebSocket URL
        custom_headers: Custom headers to include in the connection
        user_api_key_dict: The user API key dictionary
        forward_headers: Whether to forward incoming headers
        endpoint: The endpoint path (for logging purposes)
        cost_per_request: Optional field - cost per request to the target endpoint
    """
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    # Initialize tracking variables
    start_time = datetime.now()
    # Bounded ring buffer for cost/logging (RR-056 #4). Unbounded append of every
    # realtime message (esp. Vertex Live audio) is a memory-exhaustion risk.
    websocket_messages: deque[dict[str, Any]] = deque(
        maxlen=_WEBSOCKET_PASSTHROUGH_MESSAGE_BUFFER_MAX
    )
    litellm_call_id = str(uuid.uuid4())

    verbose_proxy_logger.info(
        f"WebSocket passthrough ({endpoint}): Starting WebSocket connection to {target}"
    )

    # Only accept the WebSocket if requested (for generic usage)
    if accept_websocket:
        await websocket.accept()
        verbose_proxy_logger.debug(
            f"WebSocket passthrough ({endpoint}): WebSocket connection accepted"
        )

    # Prepare headers for the upstream connection
    upstream_headers = custom_headers.copy()

    if forward_headers:
        # Forward relevant headers from the incoming request
        incoming_headers = dict(websocket.headers)
        for header_name, header_value in incoming_headers.items():
            # Only forward certain headers to avoid conflicts
            if header_name.lower() in [
                "authorization",
                "x-api-key",
                "x-goog-user-project",
            ]:
                upstream_headers[header_name] = header_value

    # Initialize logging object similar to HTTP passthrough
    logging_obj = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "WebSocket connection"}],
        stream=True,  # WebSockets are inherently streaming
        call_type="pass_through_endpoint",
        start_time=start_time,
        litellm_call_id=litellm_call_id,
        function_id="websocket_passthrough",
    )

    # Create passthrough logging payload
    passthrough_logging_payload = PassthroughStandardLoggingPayload(
        url=target,
        request_body={},  # WebSocket doesn't have a traditional request body
        request_method="WEBSOCKET",
        cost_per_request=cost_per_request,
    )

    # Create a dummy request object for WebSocket connections to maintain compatibility
    # with the existing _init_kwargs_for_pass_through_endpoint function
    class DummyRequest:
        def __init__(
            self, url: str, method: str = "WEBSOCKET", headers: Optional[dict] = None
        ):
            self.url = url
            self.method = method
            self.headers = headers or {}

        def __str__(self):
            return f"DummyRequest(url={self.url}, method={self.method})"

    dummy_request = DummyRequest(
        url=target,
        method="WEBSOCKET",
        headers=dict(websocket.headers) if hasattr(websocket, "headers") else {},
    )
    operational_request_token: Optional[Token[Any]] = (
        _set_operational_passthrough_request(dummy_request)
    )
    try:
        # Initialize kwargs for logging using the same pattern as HTTP passthrough
        kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
            user_api_key_dict=user_api_key_dict,
            _parsed_body={},  # WebSocket doesn't have a traditional request body
            passthrough_logging_payload=passthrough_logging_payload,
            litellm_call_id=litellm_call_id,
            request=dummy_request,  # type: ignore
            logging_obj=logging_obj,
        )
        _bind_operational_passthrough_request_to_logging_obj(logging_obj)

        # Update logging environment variables
        logging_obj.update_environment_variables(
            model="unknown",
            user="unknown",
            optional_params={},
            litellm_params=dict(kwargs.get("litellm_params", {})),
            call_type="pass_through_endpoint",
        )
        logging_obj.model_call_details["litellm_call_id"] = litellm_call_id

        # Pre-call logging
        observable_headers = HttpPassThroughEndpointHelpers.get_masked_passthrough_headers(
            upstream_headers
        )
        logging_obj.pre_call(
            input=[{"role": "user", "content": "WebSocket connection"}],
            api_key="",
            additional_args={
                "complete_input_dict": {},
                "api_base": target,
                "headers": observable_headers,
            },
        )

        ### CALL HOOKS ### - modify incoming data / reject request before calling the model
        websocket_data: dict[str, Any] = {}
        websocket_data = await wait_for(
            "request_hooks",
            proxy_logging_obj.pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                data=websocket_data,
                call_type="pass_through_endpoint",
            ),
        )

    except BaseException:
        _operational_passthrough_request.reset(operational_request_token)
        operational_request_token = None
        raise

    previous_request_token: Optional[Token[Any]] = None
    try:
        verbose_proxy_logger.debug(
            f"WebSocket passthrough ({endpoint}): Establishing upstream connection to {target}"
        )
        previous_request_token = _set_operational_passthrough_request(dummy_request)
        async with connect(
            target,
            additional_headers=upstream_headers,
        ) as upstream_ws:
            verbose_proxy_logger.info(
                f"WebSocket passthrough ({endpoint}): Upstream connection established successfully"
            )

            async def forward_client_to_upstream() -> None:
                """Forward messages from client to upstream WebSocket"""
                try:
                    while True:
                        message = await websocket.receive()
                        message_type = message.get("type")
                        if message_type == "websocket.disconnect":
                            await upstream_ws.close()
                            break

                        text_data = message.get("text")
                        bytes_data = message.get("bytes")

                        if text_data is not None:
                            # Try to extract model from client setup message for Vertex AI Live
                            if endpoint and "/vertex_ai/live" in endpoint:
                                verbose_proxy_logger.debug(
                                    f"WebSocket passthrough ({endpoint}): Processing client message for model extraction"
                                )
                                try:
                                    client_message = json.loads(text_data)
                                    if (
                                        isinstance(client_message, dict)
                                        and "setup" in client_message
                                    ):
                                        setup_data = client_message["setup"]
                                        verbose_proxy_logger.debug(
                                            f"WebSocket passthrough ({endpoint}): Found setup data in client message: {setup_data}"
                                        )
                                        if (
                                            isinstance(setup_data, dict)
                                            and "model" in setup_data
                                        ):
                                            extracted_model = (
                                                _extract_model_from_vertex_ai_setup(
                                                    setup_data
                                                )
                                            )
                                            if extracted_model:
                                                kwargs["model"] = extracted_model
                                                kwargs[
                                                    "custom_llm_provider"
                                                ] = "vertex_ai-language-models"
                                                # Update logging object with correct model
                                                logging_obj.model = extracted_model
                                                logging_obj.model_call_details[
                                                    "model"
                                                ] = extracted_model
                                                logging_obj.model_call_details[
                                                    "custom_llm_provider"
                                                ] = "vertex_ai"
                                                verbose_proxy_logger.info(
                                                    f"WebSocket passthrough ({endpoint}): Successfully extracted model '{extracted_model}' and set provider to 'vertex_ai' from client setup message"
                                                )
                                            else:
                                                verbose_proxy_logger.warning(
                                                    f"WebSocket passthrough ({endpoint}): Failed to extract model from client setup data: {setup_data}"
                                                )
                                        else:
                                            verbose_proxy_logger.debug(
                                                f"WebSocket passthrough ({endpoint}): Setup data does not contain model field: {setup_data}"
                                            )
                                    else:
                                        verbose_proxy_logger.debug(
                                            f"WebSocket passthrough ({endpoint}): Client message does not contain setup data"
                                        )
                                except (json.JSONDecodeError, KeyError, TypeError) as e:
                                    verbose_proxy_logger.debug(
                                        f"WebSocket passthrough ({endpoint}): Client message is not a valid setup message: {e}"
                                    )
                                    pass  # Not a JSON message or doesn't contain setup data

                            await upstream_ws.send(text_data)
                        elif bytes_data is not None:
                            await upstream_ws.send(bytes_data)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    verbose_proxy_logger.exception(
                        f"WebSocket passthrough ({endpoint}): error forwarding client message"
                    )
                    await upstream_ws.close()

            async def forward_upstream_to_client() -> None:
                """Forward messages from upstream to client WebSocket"""
                try:
                    # Wait for the first response from upstream
                    raw_response = await upstream_ws.recv(decode=False)
                    # Ensure raw_response is bytes before decoding
                    if isinstance(raw_response, str):
                        raw_response = raw_response.encode("ascii")
                    setup_response = json.loads(raw_response.decode("ascii"))
                    verbose_proxy_logger.debug(f"Setup response: {setup_response}")

                    # Extract model and provider from setup response for Vertex AI Live
                    if endpoint and "/vertex_ai/live" in endpoint:
                        verbose_proxy_logger.debug(
                            f"WebSocket passthrough ({endpoint}): Processing server setup response for model extraction"
                        )
                        extracted_model = _extract_model_from_vertex_ai_setup(
                            setup_response
                        )
                        if extracted_model:
                            kwargs["model"] = extracted_model
                            kwargs["custom_llm_provider"] = "vertex_ai_language_models"
                            # Update logging object with correct model
                            logging_obj.model = extracted_model
                            logging_obj.model_call_details["model"] = extracted_model
                            logging_obj.model_call_details[
                                "custom_llm_provider"
                            ] = "vertex_ai_language_models"
                            verbose_proxy_logger.debug(
                                f"WebSocket passthrough ({endpoint}): Successfully extracted model '{extracted_model}' and set provider to 'vertex_ai' from server setup response"
                            )
                        else:
                            verbose_proxy_logger.warning(
                                f"WebSocket passthrough ({endpoint}): Failed to extract model from server setup response: {setup_response}"
                            )
                    else:
                        verbose_proxy_logger.debug(
                            f"WebSocket passthrough ({endpoint}): Not a Vertex AI Live endpoint, skipping model extraction"
                        )

                    # Send the setup response to the client
                    await websocket.send_text(json.dumps(setup_response))

                    # Now continuously forward messages from upstream to client
                    async for upstream_message in upstream_ws:
                        if isinstance(upstream_message, bytes):
                            await websocket.send_bytes(upstream_message)
                            # Parse and collect for cost tracking
                            try:
                                message_data = json.loads(upstream_message.decode())
                                websocket_messages.append(message_data)
                            except (json.JSONDecodeError, UnicodeDecodeError):
                                pass
                        else:
                            await websocket.send_text(upstream_message)
                            # Parse and collect for cost tracking
                            try:
                                message_data = json.loads(upstream_message)
                                websocket_messages.append(message_data)
                            except json.JSONDecodeError:
                                pass

                except (ConnectionClosedOK, ConnectionClosedError) as e:
                    verbose_proxy_logger.debug(
                        f"Upstream WebSocket connection closed: {e}"
                    )
                    pass
                except asyncio.CancelledError:
                    verbose_proxy_logger.debug(
                        "asyncio.CancelledError in forward_upstream_to_client"
                    )
                    raise
                except Exception as e:
                    verbose_proxy_logger.debug(
                        f"Exception in forward_upstream_to_client: {e}"
                    )
                    verbose_proxy_logger.exception(
                        f"WebSocket passthrough ({endpoint}): error forwarding upstream message"
                    )
                    raise

            # Create tasks for bidirectional message forwarding
            tasks = [
                asyncio.create_task(forward_client_to_upstream()),
                asyncio.create_task(forward_upstream_to_client()),
            ]

            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )

            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # Check for exceptions in completed tasks
            for task in done:
                exception = task.exception()
                if exception is not None:
                    raise exception

            end_time = datetime.now()

            # Update passthrough logging payload with response data
            # Materialize bounded buffer for logging/cost handlers.
            websocket_messages_list = list(websocket_messages)
            passthrough_logging_payload["response_body"] = websocket_messages_list  # type: ignore
            passthrough_logging_payload["end_time"] = end_time  # type: ignore

            # Remove logging_obj from kwargs to avoid duplicate keyword argument
            success_kwargs = kwargs.copy()
            success_kwargs.pop("logging_obj", None)

            # # Add user authentication context for database logging
            # if user_api_key_dict:
            #     success_kwargs.setdefault('litellm_params', {})
            #     success_kwargs['litellm_params'].update({
            #         'proxy_server_request': {
            #             'body': {
            #                 'user': user_api_key_dict.user_id,
            #                 'team_id': user_api_key_dict.team_id,
            #                 'end_user_id': user_api_key_dict.end_user_id,
            #             }
            #         }
            #     })
            #     # Also add the user_api_key for direct access
            #     success_kwargs['user_api_key'] = user_api_key_dict.api_key

            # Create a dummy httpx.Response for WebSocket connections
            class MockWebSocketResponse:
                def __init__(self, target_url: str):
                    self.status_code = 200
                    self.text = "WebSocket connection successful"
                    self.headers: dict[str, str] = {}
                    self.request = MockWebSocketRequest(target_url)

            class MockWebSocketRequest:
                def __init__(self, target_url: str):
                    self.method = "WEBSOCKET"
                    self.url = target_url

            mock_response = MockWebSocketResponse(target)

            # Use the same success handler as HTTP passthrough endpoints
            asyncio.create_task(
                pass_through_endpoint_logging.pass_through_async_success_handler(
                    httpx_response=mock_response,  # type: ignore
                    response_body=websocket_messages_list,  # type: ignore
                    url_route=endpoint or "",
                    result="websocket_connection_successful",
                    start_time=start_time,
                    end_time=end_time,
                    logging_obj=logging_obj,
                    operational_request=dummy_request,
                    cache_hit=False,
                    request_body={},
                    **success_kwargs,
                )
            )

            # Call the proxy logging success hook
            if proxy_logging_obj:
                await proxy_logging_obj.post_call_success_hook(
                    data={},
                    user_api_key_dict=user_api_key_dict,
                    response={"status": "websocket_connection_successful"},  # type: ignore
                )
    except InvalidStatus as exc:
        verbose_proxy_logger.exception(
            f"WebSocket passthrough ({endpoint}): upstream rejected WebSocket connection"
        )

        # Prepare request payload for logging
        request_payload = {}
        if kwargs:
            for key, value in kwargs.items():
                request_payload[key] = value

        # Log the connection failure using the same pattern as HTTP
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=exc,
            request_data=request_payload,
            traceback_str=traceback.format_exc(
                limit=MAXIMUM_TRACEBACK_LINES_TO_LOG,
            ),
        )

        if websocket.client_state != WebSocketState.DISCONNECTED:
            await websocket.close(
                code=getattr(exc, "status_code", 1011),
                reason="Upstream connection rejected",
            )
    except Exception as e:
        verbose_proxy_logger.exception(
            f"WebSocket passthrough ({endpoint}): unexpected error while proxying WebSocket"
        )

        # Prepare request payload for logging
        request_payload = {}
        if kwargs:
            for key, value in kwargs.items():
                request_payload[key] = value

        # Log the unexpected error using the same pattern as HTTP
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=request_payload,
            traceback_str=traceback.format_exc(
                limit=MAXIMUM_TRACEBACK_LINES_TO_LOG,
            ),
        )

        if websocket.client_state != WebSocketState.DISCONNECTED:
            await websocket.close(code=1011, reason="WebSocket passthrough error")
    except BaseException:
        if previous_request_token is not None:
            _operational_passthrough_request.reset(previous_request_token)
            previous_request_token = None
        raise
    finally:
        if previous_request_token is not None:
            _operational_passthrough_request.reset(previous_request_token)
        if operational_request_token is not None:
            _operational_passthrough_request.reset(operational_request_token)
        if websocket.client_state != WebSocketState.DISCONNECTED:
            await websocket.close()


def _is_streaming_response(response: httpx.Response) -> bool:
    _content_type = response.headers.get("content-type")
    if _content_type is not None and "text/event-stream" in _content_type:
        return True
    return False


def _extract_model_from_vertex_ai_setup(setup_response: dict) -> Optional[str]:
    """
    Extract the model name from Vertex AI Live setup response.

    The setup response can contain a model field in two formats:
    1. Direct: {"model": "projects/.../models/gemini-2.0-flash-live-preview-04-09"}
    2. Nested: {"setup": {"model": "projects/.../models/gemini-2.0-flash-live-preview-04-09"}}

    We extract just the model name: "gemini-2.0-flash-live-preview-04-09"
    """
    try:
        # Handle both direct model field and nested setup.model field
        model_path = None
        if isinstance(setup_response, dict):
            if "model" in setup_response:
                model_path = setup_response["model"]
            elif (
                "setup" in setup_response
                and isinstance(setup_response["setup"], dict)
                and "model" in setup_response["setup"]
            ):
                model_path = setup_response["setup"]["model"]

        if isinstance(model_path, str) and "/models/" in model_path:
            # Extract the model name after the last "/models/"
            model_name = model_path.split("/models/")[-1]
            return model_name
    except Exception as e:
        verbose_proxy_logger.debug(f"Error extracting model from setup response: {e}")
    return None


class SafeRouteAdder:
    """
    Wrapper class for adding routes to FastAPI app.
    Only adds routes if they don't already exist on the app.
    """

    @staticmethod
    def _is_path_registered(app: FastAPI, path: str, methods: List[str]) -> bool:
        """
        Check if a path with any of the specified methods is already registered on the app.

        Args:
            app: The FastAPI application instance
            path: The path to check (e.g., "/v1/chat/completions")
            methods: List of HTTP methods to check (e.g., ["GET", "POST"])

        Returns:
            True if the path is already registered with any of the methods, False otherwise
        """
        for route in app.routes:
            # Use getattr to safely access route attributes
            route_path = getattr(route, "path", None)
            route_methods = getattr(route, "methods", None)

            if route_path == path and route_methods is not None:
                # Check if any of the methods overlap
                if any(method in route_methods for method in methods):
                    return True
        return False

    @staticmethod
    def _get_overlapping_route(app: FastAPI, path: str, methods: List[str]):
        """Return the first route overlapping this normalized path/method set."""
        for route in app.routes:
            route_path = getattr(route, "path", None)
            route_methods = getattr(route, "methods", None)
            if route_path == path and route_methods is not None:
                if any(method in route_methods for method in methods):
                    return route
        return None

    @staticmethod
    def _is_managed_pass_through_callable(endpoint: Any) -> bool:
        """Identify callables created by pass-through route factories."""
        managed_qualnames = {
            "create_pass_through_route.<locals>.endpoint_func",
            "create_websocket_passthrough_route.<locals>.endpoint_func",
        }
        return (
            getattr(endpoint, "__module__", None)
            == create_pass_through_route.__module__
            and getattr(endpoint, "__qualname__", None) in managed_qualnames
        )

    @staticmethod
    def add_api_route_if_not_exists(
        app: FastAPI,
        path: str,
        endpoint: Any,
        methods: List[str],
        dependencies: Optional[List] = None,
    ) -> bool:
        """
        Add an API route to the app only if it doesn't already exist.

        Args:
            app: The FastAPI application instance
            path: The path for the route
            endpoint: The endpoint function/callable
            methods: List of HTTP methods
            dependencies: Optional list of dependencies

        Returns:
            True if route was added, False if it already existed
        """
        existing_route = SafeRouteAdder._get_overlapping_route(
            app=app, path=path, methods=methods
        )
        if existing_route is not None:
            if SafeRouteAdder._is_managed_pass_through_callable(existing_route.endpoint):
                verbose_proxy_logger.debug(
                    "Refreshing existing pass-through route: %s with methods %s",
                    path,
                    methods,
                )
                existing_route.dependant.call = endpoint
                existing_route.endpoint = endpoint
                if app.router.routes and existing_route is not app.router.routes[-1]:
                    app.router.routes.remove(existing_route)
                    app.router.routes.append(existing_route)
            else:
                verbose_proxy_logger.debug(
                    "Skipping non-pass-through route registration - path %s with methods %s already registered on app",
                    path,
                    methods,
                )
            return False

        app.add_api_route(
            path=path,
            endpoint=endpoint,
            methods=methods,
            dependencies=dependencies,
        )
        verbose_proxy_logger.debug(
            "Successfully added route: %s with methods %s",
            path,
            methods,
        )
        return True


def _normalize_pass_through_route_path(path: str) -> str:
    """Normalize registered/request paths for index keys (no root prefix)."""
    cleaned = str(path or "").strip()
    if not cleaned:
        return "/"
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"
    # Collapse trailing slash except root.
    if len(cleaned) > 1 and cleaned.endswith("/"):
        cleaned = cleaned.rstrip("/")
    return cleaned or "/"


def _pass_through_path_segments(path: str) -> List[str]:
    normalized = _normalize_pass_through_route_path(path)
    if normalized == "/":
        return []
    return [segment for segment in normalized.strip("/").split("/") if segment]


def _index_pass_through_subpath_route(route_key: str, path: str) -> None:
    node = _registered_pass_through_subpath_trie
    for segment in _pass_through_path_segments(path):
        children = node.setdefault("__children__", {})
        node = children.setdefault(segment, {})
    keys = node.setdefault("__keys__", [])
    if route_key not in keys:
        keys.append(route_key)


def _unindex_pass_through_subpath_route(route_key: str, path: str) -> None:
    segments = _pass_through_path_segments(path)
    stack: List[Tuple[Dict[str, Any], Optional[str]]] = [
        (_registered_pass_through_subpath_trie, None)
    ]
    node = _registered_pass_through_subpath_trie
    for segment in segments:
        children = node.get("__children__")
        if not isinstance(children, dict) or segment not in children:
            return
        node = children[segment]
        stack.append((node, segment))
    keys = node.get("__keys__")
    if isinstance(keys, list):
        try:
            keys.remove(route_key)
        except ValueError:
            pass
        if not keys:
            node.pop("__keys__", None)
    # Prune empty nodes bottom-up.
    for idx in range(len(stack) - 1, 0, -1):
        child, segment = stack[idx]
        parent, _ = stack[idx - 1]
        if child.get("__keys__") or child.get("__children__"):
            break
        children = parent.get("__children__")
        if isinstance(children, dict) and segment in children:
            children.pop(segment, None)
            if not children:
                parent.pop("__children__", None)


def _lookup_pass_through_subpath_keys(route_path: str) -> List[str]:
    """Longest-prefix match via segment trie; O(segments), not O(all prefixes)."""
    node = _registered_pass_through_subpath_trie
    best: List[str] = []
    # Root prefix registration (path == "/")
    root_keys = node.get("__keys__")
    if isinstance(root_keys, list) and root_keys:
        best = list(root_keys)
    for segment in _pass_through_path_segments(route_path):
        children = node.get("__children__")
        if not isinstance(children, dict):
            break
        next_node = children.get(segment)
        if not isinstance(next_node, dict):
            break
        node = next_node
        keys = node.get("__keys__")
        if isinstance(keys, list) and keys:
            best = list(keys)
    return best


def _index_pass_through_route_key(route_key: str, path: str, route_type: str) -> None:
    """Maintain exact/subpath indexes when a route is registered (RR-056 #10)."""
    normalized = _normalize_pass_through_route_path(path)
    if route_type == "exact":
        bucket = _registered_pass_through_exact_index.setdefault(normalized, [])
        if route_key not in bucket:
            bucket.append(route_key)
        return
    _index_pass_through_subpath_route(route_key, normalized)


def _unindex_pass_through_route_key(route_key: str) -> None:
    """Remove a route key from path indexes."""
    value = _registered_pass_through_routes.get(route_key)
    if not isinstance(value, dict):
        return
    path = value.get("path")
    route_type = value.get("type")
    if not isinstance(path, str) or not isinstance(route_type, str):
        # Fall back to key encoding: "{id}:{type}:{path}:{methods?}"
        parts = str(route_key).split(":", 3)
        if len(parts) >= 3:
            route_type = str(parts[1])
            path = str(parts[2])
        else:
            return
    normalized = _normalize_pass_through_route_path(str(path))
    if route_type == "exact":
        keys = _registered_pass_through_exact_index.get(normalized)
        if not keys:
            return
        try:
            keys.remove(route_key)
        except ValueError:
            pass
        if not keys:
            _registered_pass_through_exact_index.pop(normalized, None)
        return
    _unindex_pass_through_subpath_route(route_key, normalized)


def _rebuild_pass_through_route_indexes() -> None:
    _registered_pass_through_exact_index.clear()
    _registered_pass_through_subpath_trie.clear()
    _registered_pass_through_subpath_index.clear()
    for route_key, value in _registered_pass_through_routes.items():
        path = None
        route_type = None
        if isinstance(value, dict):
            if isinstance(value.get("path"), str):
                path = value["path"]
            if isinstance(value.get("type"), str):
                route_type = value["type"]
        if path is None or route_type is None:
            parts = str(route_key).split(":", 3)
            if len(parts) >= 3:
                route_type = parts[1]
                path = parts[2]
        if isinstance(path, str) and isinstance(route_type, str):
            _index_pass_through_route_key(route_key, path, route_type)


def _remove_installed_pass_through_route(
    app: FastAPI, registry_entry: Dict[str, Any]
) -> bool:
    """Remove the application route installed for a registry entry."""
    route_key = registry_entry.get("_aawm_registry_key")
    path = registry_entry.get("path")
    route_type = registry_entry.get("type")
    methods = registry_entry.get("methods")
    if not isinstance(route_key, str) or not isinstance(path, str):
        verbose_proxy_logger.warning(
            "Retaining application route for registry entry without identity: %s",
            registry_entry,
        )
        return False
    if route_type not in {"exact", "subpath"} or not isinstance(methods, list):
        verbose_proxy_logger.warning(
            "Retaining application route for unsupported registry entry: %s",
            route_key,
        )
        return False

    route_path = _normalize_pass_through_route_path(path)
    if route_type == "subpath":
        route_path = f"{route_path}/{{subpath:path}}"

    for route in list(app.routes):
        route_path_value = getattr(route, "path", None)
        route_methods_value = getattr(route, "methods", None)
        route_endpoint = getattr(route, "endpoint", None)
        route_registry_key = getattr(
            route_endpoint, "_aawm_pass_through_registry_key", None
        )
        route_matches_key = route_registry_key == route_key or (
            route_registry_key is None
            and getattr(route_endpoint, "__module__", None)
            == create_pass_through_route.__module__
            and getattr(route_endpoint, "__qualname__", None)
            == "create_pass_through_route.<locals>.endpoint_func"
        )
        route_matches_identity = (
            route_path_value == route_path
            and isinstance(route_methods_value, set)
            and (not methods or any(method in route_methods_value for method in methods))
        )
        if route_matches_key and route_matches_identity:
            app.router.routes.remove(route)
            return True
    return False


class InitPassThroughEndpointHelpers:
    @staticmethod
    def add_exact_path_route(
        app: FastAPI,
        path: str,
        target: str,
        custom_headers: Optional[dict],
        forward_headers: Optional[bool],
        merge_query_params: Optional[bool],
        dependencies: Optional[List],
        cost_per_request: Optional[float],
        endpoint_id: str,
        guardrails: Optional[dict] = None,
        methods: Optional[List[str]] = None,
        default_query_params: Optional[dict] = None,
    ):
        """Add exact path route for pass-through endpoint"""
        # Default to all methods if none specified (backward compatibility)
        if methods is None or len(methods) == 0:
            methods = ["GET", "POST", "PUT", "DELETE", "PATCH"]

        # Create route key that includes methods for uniqueness
        methods_str = ",".join(sorted(methods))
        route_key = f"{endpoint_id}:exact:{path}:{methods_str}"

        # Check if this exact route is already registered
        if route_key in _registered_pass_through_routes:
            verbose_proxy_logger.debug(
                "Updating duplicate exact pass through endpoint: %s with methods %s (already registered)",
                path,
                methods,
            )

        verbose_proxy_logger.debug(
            "adding exact pass through endpoint: %s, methods: %s, dependencies: %s",
            path,
            methods,
            dependencies,
        )

        route_endpoint = create_pass_through_route(  # type: ignore
            path,
            target,
            custom_headers,
            forward_headers,
            merge_query_params,
            dependencies,
            cost_per_request=cost_per_request,
            default_query_params=default_query_params,
            guardrails=guardrails,
        )
        route_endpoint._aawm_pass_through_registry_key = route_key

        # Use SafeRouteAdder to only add route if it doesn't exist on the app
        SafeRouteAdder.add_api_route_if_not_exists(
            app=app,
            path=path,
            endpoint=route_endpoint,
            methods=methods,
            dependencies=dependencies,
        )

        # Always register/update the route metadata (headers, target) even if FastAPI route exists
        registry_entry: Dict[str, Any] = {
            "endpoint_id": endpoint_id,
            "path": path,
            "type": "exact",
            "methods": methods,
            "passthrough_params": {
                "target": target,
                "custom_headers": custom_headers,
                "forward_headers": forward_headers,
                "merge_query_params": merge_query_params,
                "default_query_params": default_query_params,
                "dependencies": dependencies,
                "cost_per_request": cost_per_request,
                "guardrails": guardrails,
            },
        }
        registry_entry["_aawm_registry_key"] = route_key
        _registered_pass_through_routes[route_key] = registry_entry
        _index_pass_through_route_key(route_key, path, "exact")

    @staticmethod
    def add_subpath_route(
        app: FastAPI,
        path: str,
        target: str,
        custom_headers: Optional[dict],
        forward_headers: Optional[bool],
        merge_query_params: Optional[bool],
        dependencies: Optional[List],
        cost_per_request: Optional[float],
        endpoint_id: str,
        guardrails: Optional[dict] = None,
        methods: Optional[List[str]] = None,
        default_query_params: Optional[dict] = None,
    ):
        """Add wildcard route for sub-paths"""
        # Default to all methods if none specified (backward compatibility)
        if methods is None or len(methods) == 0:
            methods = ["GET", "POST", "PUT", "DELETE", "PATCH"]

        wildcard_path = f"{path}/{{subpath:path}}"
        methods_str = ",".join(sorted(methods))
        route_key = f"{endpoint_id}:subpath:{path}:{methods_str}"

        # Check if this subpath route is already registered
        if route_key in _registered_pass_through_routes:
            verbose_proxy_logger.debug(
                "Updating duplicate wildcard pass through endpoint: %s with methods %s (already registered)",
                wildcard_path,
                methods,
            )

        verbose_proxy_logger.debug(
            "adding wildcard pass through endpoint: %s, methods: %s, dependencies: %s",
            wildcard_path,
            methods,
            dependencies,
        )

        route_endpoint = create_pass_through_route(  # type: ignore
            path,
            target,
            custom_headers,
            forward_headers,
            merge_query_params,
            dependencies,
            include_subpath=True,
            cost_per_request=cost_per_request,
            default_query_params=default_query_params,
            guardrails=guardrails,
        )
        route_endpoint._aawm_pass_through_registry_key = route_key

        # Use SafeRouteAdder to only add route if it doesn't exist on the app
        SafeRouteAdder.add_api_route_if_not_exists(
            app=app,
            path=wildcard_path,
            endpoint=route_endpoint,
            methods=methods,
            dependencies=dependencies,
        )

        # Register the route to prevent duplicates only if it was added
        registry_entry: Dict[str, Any] = {
            "endpoint_id": endpoint_id,
            "path": path,
            "type": "subpath",
            "methods": methods,
            "passthrough_params": {
                "target": target,
                "custom_headers": custom_headers,
                "forward_headers": forward_headers,
                "merge_query_params": merge_query_params,
                "default_query_params": default_query_params,
                "dependencies": dependencies,
                "cost_per_request": cost_per_request,
                "guardrails": guardrails,
            },
        }
        registry_entry["_aawm_registry_key"] = route_key
        _registered_pass_through_routes[route_key] = registry_entry
        _index_pass_through_route_key(route_key, path, "subpath")

    @staticmethod
    def remove_endpoint_routes(endpoint_id: str):
        """Remove registry and application routes by ID or exact registry key."""
        from litellm.proxy.proxy_server import app

        keys_to_remove = [
            key
            for key, value in _registered_pass_through_routes.items()
            if key == endpoint_id or value["endpoint_id"] == endpoint_id
        ]
        for key in keys_to_remove:
            registry_entry = _registered_pass_through_routes.get(key)
            _unindex_pass_through_route_key(key)
            del _registered_pass_through_routes[key]
            if isinstance(registry_entry, dict):
                if not _remove_installed_pass_through_route(
                    app=app, registry_entry=registry_entry
                ):
                    verbose_proxy_logger.debug(
                        "No installed application route found for pass-through registry key: %s",
                        key,
                    )
            else:
                verbose_proxy_logger.warning(
                    "Retaining application route for malformed pass-through registry entry: %s",
                    key,
                )
            verbose_proxy_logger.debug(
                "Removed pass-through route from registry: %s", key
            )

    @staticmethod
    def clear_all_pass_through_routes():
        """Clear all pass-through routes from the registry"""
        _registered_pass_through_routes.clear()
        _registered_pass_through_exact_index.clear()
        _registered_pass_through_subpath_trie.clear()
        _registered_pass_through_subpath_index.clear()

    @staticmethod
    def get_all_registered_pass_through_routes() -> List[str]:
        """Get all registered pass-through endpoints from the registry"""
        return list(_registered_pass_through_routes.keys())

    @staticmethod
    def _build_full_path_with_root(path: str) -> str:
        """
        Build full path by prepending server root path if needed.

        Args:
            path: The relative path to build

        Returns:
            Full path with server root prepended (if root is not "/")
        """
        root_path = get_server_root_path()
        if root_path == "/":
            return path
        return f"{root_path}{path}"

    @staticmethod
    def is_registered_pass_through_route(route: str) -> bool:
        """
        Check if route is a registered pass-through endpoint from DB

        Uses the in-memory registry to avoid additional DB queries.
        Path indexes avoid a full linear key scan on every request (RR-056 #10).

        Args:
            route: The route to check

        Returns:
            bool: True if route is a registered pass-through endpoint, False otherwise
        """
        return InitPassThroughEndpointHelpers.get_registered_pass_through_route(
            route
        ) is not None or InitPassThroughEndpointHelpers._is_mapped_pass_through_route(
            route
        )

    @staticmethod
    def _is_mapped_pass_through_route(route: str) -> bool:
        normalized_route = normalize_route_for_root_path(route)
        if normalized_route is None:
            return False
        for mapped_route in LiteLLMRoutes.mapped_pass_through_routes.value:
            if normalized_route.startswith(mapped_route):
                return True
        return False

    @staticmethod
    def get_registered_pass_through_route(
        route: str, method: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Get passthrough params for a given route and optionally filter by HTTP method.

        RR-056 #10:
        - Exact match is O(1) via a normalized-path dict (plus root-prefixed key).
        - Subpath match is longest-prefix via a segment trie (O(path segments)),
          not a per-request scan of every registered path.
        - Lazy rebuild only when the registry has entries but indexes are empty
          (e.g. tests that seed the flat dict directly).
        - Full registry scan only if indexes remain empty/corrupt after rebuild;
          normal misses never iterate all routes.
        """
        if _registered_pass_through_routes and not (
            _registered_pass_through_exact_index or _registered_pass_through_subpath_trie
        ):
            _rebuild_pass_through_route_indexes()

        def _select_from_keys(candidate_keys: List[str]) -> Optional[Dict[str, Any]]:
            for key in candidate_keys:
                value = _registered_pass_through_routes.get(key)
                if not isinstance(value, dict):
                    continue
                route_methods = value.get("methods", [])
                if method is None or not route_methods or method in route_methods:
                    return value  # type: ignore[return-value]
            return None

        root_path = get_server_root_path() or "/"
        root_normalized = (
            "/"
            if root_path == "/"
            else _normalize_pass_through_route_path(root_path)
        )
        # Match historical contract: when a non-default server root is active,
        # inbound routes must include that root prefix. Registered paths are
        # stored without the root and compared via build_full_path_with_root.
        if root_normalized != "/":
            root_prefix = root_normalized.rstrip("/")
            if not (
                route == root_prefix
                or route.startswith(root_prefix + "/")
            ):
                return None
            lookup_path = _normalize_pass_through_route_path(
                route[len(root_prefix) :] or "/"
            )
        else:
            lookup_path = _normalize_pass_through_route_path(route)

        exact_keys = list(_registered_pass_through_exact_index.get(lookup_path, []))
        selected = _select_from_keys(exact_keys)
        if selected is not None:
            return selected

        # Subpath longest-prefix via segment trie (O(segments)).
        subpath_keys = _lookup_pass_through_subpath_keys(lookup_path)
        selected = _select_from_keys(subpath_keys)
        if selected is not None:
            return selected

        # Last resort only when indexes themselves are empty/corrupt after the
        # lazy rebuild attempt. A healthy miss (indexes warm, path not present)
        # must not scan every registry entry (RR-056 #10).
        indexes_empty = not (
            _registered_pass_through_exact_index or _registered_pass_through_subpath_trie
        )
        if _registered_pass_through_routes and indexes_empty:
            for key, value in list(_registered_pass_through_routes.items()):
                if not isinstance(value, dict):
                    continue
                parts = str(key).split(":", 3)
                route_type = (
                    value.get("type") if isinstance(value.get("type"), str) else None
                )
                registered_path_raw = (
                    value.get("path") if isinstance(value.get("path"), str) else None
                )
                if route_type is None or registered_path_raw is None:
                    if len(parts) < 3:
                        continue
                    route_type = str(parts[1])
                    registered_path_raw = str(parts[2])
                registered_path = (
                    InitPassThroughEndpointHelpers._build_full_path_with_root(
                        str(registered_path_raw)
                    )
                )
                if route_type == "exact":
                    path_matches = route == registered_path
                elif route_type == "subpath":
                    path_matches = route == registered_path or route.startswith(
                        str(registered_path) + "/"
                    )
                else:
                    path_matches = False
                if not path_matches:
                    continue
                route_methods = value.get("methods", [])
                if method is None or not route_methods or method in route_methods:
                    return value  # type: ignore[return-value]
        return None


def _get_combined_pass_through_endpoints(
    pass_through_endpoints: Union[List[Dict], List[PassThroughGenericEndpoint]],
    config_pass_through_endpoints: List[Dict],
):
    """Get combined pass-through endpoints from db + config"""
    return pass_through_endpoints + config_pass_through_endpoints


async def initialize_pass_through_endpoints(
    pass_through_endpoints: Union[List[Dict], List[PassThroughGenericEndpoint]],
):
    """
    1. Create a global list of pass-through endpoints (db + config)
    2. Clear all existing pass-through endpoints from the FastAPI app routes
    3. Add new endpoints to the in-memory registry

    Initialize a list of pass-through endpoints by adding them to the FastAPI app routes

    Args:
        pass_through_endpoints: List of pass-through endpoints to initialize

    Returns:
        None
    """
    from litellm._uuid import uuid

    verbose_proxy_logger.debug("initializing pass through endpoints")
    from litellm.proxy.proxy_server import app
    from litellm.proxy._types import CommonProxyErrors, LiteLLMRoutes
    from litellm.proxy.proxy_server import (
        config_passthrough_endpoints,
        premium_user,
    )

    ## get combined pass-through endpoints from db + config
    combined_pass_through_endpoints: List[Union[Dict, PassThroughGenericEndpoint]]

    if config_passthrough_endpoints is not None:
        combined_pass_through_endpoints = _get_combined_pass_through_endpoints(  # type: ignore
            pass_through_endpoints, config_passthrough_endpoints
        )
    else:
        combined_pass_through_endpoints = pass_through_endpoints  # type: ignore

    ## clear all existing pass-through endpoints from the FastAPI app routes
    # InitPassThroughEndpointHelpers.clear_all_pass_through_routes()

    # get a list of all registered pass-through endpoints
    # mark the ones that are visited in the list
    # remove the ones that are not visited from the list
    registered_pass_through_endpoints = (
        InitPassThroughEndpointHelpers.get_all_registered_pass_through_routes()
    )

    visited_endpoints = set()

    for endpoint in combined_pass_through_endpoints:
        if isinstance(endpoint, PassThroughGenericEndpoint):
            endpoint = endpoint.model_dump()

        # Auto-generate ID for backwards compatibility if not present
        if endpoint.get("id") is None:
            endpoint["id"] = str(uuid.uuid4())

        # Get the endpoint_id as a string (guaranteed to be set at this point)
        endpoint_id: str = endpoint["id"]

        _target = endpoint.get("target", None)
        _path: Optional[str] = endpoint.get("path", None)
        if _path is None:
            raise ValueError("Path is required for pass-through endpoint")
        _custom_headers = endpoint.get("headers", None)
        _custom_headers = await set_env_variables_in_header(
            custom_headers=_custom_headers
        )
        _forward_headers = endpoint.get("forward_headers", None)
        _merge_query_params = endpoint.get("merge_query_params", None)
        _default_query_params = endpoint.get("default_query_params", None)
        _auth = endpoint.get("auth", None)
        _dependencies = None
        if _auth is not None and str(_auth).lower() == "true":
            if premium_user is not True:
                raise ValueError(
                    "Error Setting Authentication on Pass Through Endpoint: {}".format(
                        CommonProxyErrors.not_premium_user.value
                    )
                )
            _dependencies = [Depends(user_api_key_auth)]
            LiteLLMRoutes.openai_routes.value.append(_path)

        if _target is None:
            continue

        # Get guardrails config if present
        _guardrails = endpoint.get("guardrails", None)

        # Get methods list if present (None means all methods for backward compatibility)
        _methods = endpoint.get("methods", None)

        # Add exact path route
        verbose_proxy_logger.debug(
            "Initializing pass through endpoint: %s (ID: %s)", _path, endpoint_id
        )
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=app,
            path=_path,
            target=_target,
            custom_headers=_custom_headers,
            forward_headers=_forward_headers,
            merge_query_params=_merge_query_params,
            dependencies=_dependencies,
            cost_per_request=endpoint.get("cost_per_request", None),
            endpoint_id=endpoint_id,
            guardrails=_guardrails,
            methods=_methods,
            default_query_params=_default_query_params,
        )

        # Generate route key with methods for tracking
        methods_for_key = (
            _methods if _methods else ["GET", "POST", "PUT", "DELETE", "PATCH"]
        )
        methods_str = ",".join(sorted(methods_for_key))
        visited_endpoints.add(f"{endpoint_id}:exact:{_path}:{methods_str}")

        # Add wildcard route for sub-paths
        if endpoint.get("include_subpath", False) is True:
            InitPassThroughEndpointHelpers.add_subpath_route(
                app=app,
                path=_path,
                target=_target,
                custom_headers=_custom_headers,
                forward_headers=_forward_headers,
                merge_query_params=_merge_query_params,
                dependencies=_dependencies,
                cost_per_request=endpoint.get("cost_per_request", None),
                endpoint_id=endpoint_id,
                guardrails=_guardrails,
                methods=_methods,
                default_query_params=_default_query_params,
            )

            visited_endpoints.add(f"{endpoint_id}:subpath:{_path}:{methods_str}")

        verbose_proxy_logger.debug(
            "Added new pass through endpoint: %s (ID: %s)", _path, endpoint_id
        )

    # remove the ones that are not visited from the list
    for endpoint_key in registered_pass_through_endpoints:
        if endpoint_key not in visited_endpoints:
            InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_key)


def _get_pass_through_endpoints_from_config() -> List[PassThroughGenericEndpoint]:
    """
    Get pass-through endpoints defined in the config file.
    These are read-only and cannot be edited via the UI.
    Malformed endpoints are logged and skipped; they do not crash the function.
    """
    from pydantic import ValidationError

    from litellm.proxy.proxy_server import config_passthrough_endpoints

    if config_passthrough_endpoints is None or len(config_passthrough_endpoints) == 0:
        return []

    returned_endpoints: List[PassThroughGenericEndpoint] = []
    for endpoint in config_passthrough_endpoints:
        try:
            if isinstance(endpoint, dict):
                endpoint_dict = dict(endpoint)
                endpoint_dict["is_from_config"] = True
                returned_endpoints.append(PassThroughGenericEndpoint(**endpoint_dict))
            elif isinstance(endpoint, PassThroughGenericEndpoint):
                # Create a copy with is_from_config=True
                endpoint_dict = endpoint.model_dump()
                endpoint_dict["is_from_config"] = True
                returned_endpoints.append(PassThroughGenericEndpoint(**endpoint_dict))
        except ValidationError as e:
            verbose_proxy_logger.warning(
                "Skipping malformed pass-through endpoint from config: %s",
                e,
                exc_info=False,
            )

    return returned_endpoints


async def _get_pass_through_endpoints_from_db(
    endpoint_id: Optional[str] = None,
    user_api_key_dict: Optional[UserAPIKeyAuth] = None,
) -> List[PassThroughGenericEndpoint]:
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.proxy_server import get_config_general_settings

    try:
        if user_api_key_dict is None:
            user_api_key_dict = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
        response: ConfigFieldInfo = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        return []

    pass_through_endpoint_data: Optional[List] = response.field_value
    if pass_through_endpoint_data is None:
        return []

    returned_endpoints: List[PassThroughGenericEndpoint] = []
    if endpoint_id is None:
        # Return all endpoints from DB, mark as not from config
        for endpoint in pass_through_endpoint_data:
            if isinstance(endpoint, dict):
                endpoint_dict = dict(endpoint)
                endpoint_dict["is_from_config"] = False
                returned_endpoints.append(PassThroughGenericEndpoint(**endpoint_dict))
            elif isinstance(endpoint, PassThroughGenericEndpoint):
                endpoint_dict = endpoint.model_dump()
                endpoint_dict["is_from_config"] = False
                returned_endpoints.append(PassThroughGenericEndpoint(**endpoint_dict))
    else:
        # Find specific endpoint by ID
        found_endpoint = _find_endpoint_by_id(pass_through_endpoint_data, endpoint_id)
        if found_endpoint is not None:
            endpoint_dict = (
                found_endpoint.model_dump()
                if isinstance(found_endpoint, PassThroughGenericEndpoint)
                else dict(found_endpoint)
            )
            endpoint_dict["is_from_config"] = False
            returned_endpoints.append(PassThroughGenericEndpoint(**endpoint_dict))

    return returned_endpoints


async def _filter_endpoints_by_team_allowed_routes(
    team_id: str,
    pass_through_endpoints: List[PassThroughGenericEndpoint],
    prisma_client,
) -> List[PassThroughGenericEndpoint]:
    """
    Filter pass-through endpoints based on team's allowed_passthrough_routes metadata.

    Args:
        team_id: The team ID to check permissions for
        pass_through_endpoints: List of endpoints to filter
        prisma_client: Database client

    Returns:
        Filtered list of endpoints based on team permissions

    Raises:
        HTTPException: If team is not found
    """
    # retrieve team from db
    team = await prisma_client.db.litellm_teamtable.find_unique(
        where={"team_id": team_id},
    )
    if team is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "Team not found"},
        )

    # retrieve team metadata
    team_metadata = team.metadata
    if (
        team_metadata is not None
        and team_metadata.get("allowed_passthrough_routes") is not None
    ):
        ## FILTER pass_through_endpoints by allowed_passthrough_routes
        pass_through_endpoints = [
            endpoint
            for endpoint in pass_through_endpoints
            if endpoint.path in team_metadata.get("allowed_passthrough_routes")
        ]

    return pass_through_endpoints


@router.get(
    "/config/pass_through_endpoint",
    dependencies=[Depends(user_api_key_auth)],
    response_model=PassThroughEndpointResponse,
)
@router.get(
    "/config/pass_through_endpoint/team/{team_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_model=PassThroughEndpointResponse,
)
async def get_pass_through_endpoints(
    endpoint_id: Optional[str] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    team_id: Optional[str] = None,
):
    """
    GET configured pass through endpoint.

    If no endpoint_id given, return all configured endpoints.
    """  ## Get existing pass-through endpoint field value
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    # Get endpoints from DB (editable via UI)
    db_endpoints = await _get_pass_through_endpoints_from_db(
        endpoint_id=endpoint_id, user_api_key_dict=user_api_key_dict
    )

    # Get endpoints from config file (read-only, not editable via UI)
    config_endpoints = _get_pass_through_endpoints_from_config()

    # Merge: config endpoints not in DB + all DB endpoints (DB overrides config for same path)
    db_paths = {ep.path for ep in db_endpoints}
    config_only_endpoints = [ep for ep in config_endpoints if ep.path not in db_paths]
    if endpoint_id is not None:
        # When filtering by endpoint_id, only return if found in DB (config endpoints use generated IDs)
        pass_through_endpoints = db_endpoints
    else:
        pass_through_endpoints = config_only_endpoints + db_endpoints

    if team_id is not None:
        pass_through_endpoints = await _filter_endpoints_by_team_allowed_routes(
            team_id=team_id,
            pass_through_endpoints=pass_through_endpoints,
            prisma_client=prisma_client,
        )

    return PassThroughEndpointResponse(endpoints=pass_through_endpoints)


@router.post(
    "/config/pass_through_endpoint/{endpoint_id}",
    dependencies=[Depends(user_api_key_auth)],
)
async def update_pass_through_endpoints(
    endpoint_id: str,
    data: PassThroughGenericEndpoint,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update a pass-through endpoint by ID.
    """
    from litellm.proxy.proxy_server import (
        get_config_general_settings,
        update_config_general_settings,
    )

    ## Get existing pass-through endpoint field value
    try:
        response: ConfigFieldInfo = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        raise HTTPException(
            status_code=404,
            detail={"error": "No pass-through endpoints found"},
        )

    pass_through_endpoint_data: Optional[List] = response.field_value
    if pass_through_endpoint_data is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "No pass-through endpoints found"},
        )

    # Find the endpoint to update
    found_endpoint = _find_endpoint_by_id(pass_through_endpoint_data, endpoint_id)

    if found_endpoint is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Endpoint with ID '{endpoint_id}' not found"},
        )

    # Find the index for updating the list
    endpoint_index = None
    for idx, endpoint in enumerate(pass_through_endpoint_data):
        _endpoint = (
            PassThroughGenericEndpoint(**endpoint)
            if isinstance(endpoint, dict)
            else endpoint
        )
        if _endpoint.id == endpoint_id:
            endpoint_index = idx
            break

    if endpoint_index is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": f"Could not find index for endpoint with ID '{endpoint_id}'"
            },
        )

    # Get the update data as dict, excluding None values for partial updates
    # Exclude is_from_config as it's a response-only field (computed at read time)
    update_data = data.model_dump(exclude_none=True, exclude={"is_from_config"})

    # Start with existing endpoint data
    endpoint_dict = found_endpoint.model_dump()

    # Update with new data (only non-None values)
    endpoint_dict.update(update_data)

    # Preserve existing ID if not provided in update and endpoint has ID
    if "id" not in update_data and found_endpoint.id is not None:
        endpoint_dict["id"] = found_endpoint.id

    # Remove is_from_config before saving - it's a response-only field (computed at read time)
    endpoint_dict.pop("is_from_config", None)

    # Create updated endpoint object
    updated_endpoint = PassThroughGenericEndpoint(**endpoint_dict)

    # Update the list
    pass_through_endpoint_data[endpoint_index] = endpoint_dict

    # Remove old routes from registry before they get re-registered
    InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id)

    ## Update db
    updated_data = ConfigFieldUpdate(
        field_name="pass_through_endpoints",
        field_value=pass_through_endpoint_data,
        config_type="general_settings",
    )

    await update_config_general_settings(
        data=updated_data, user_api_key_dict=user_api_key_dict
    )

    # Re-register the route with updated headers
    _custom_headers: Optional[dict] = updated_endpoint.headers or {}
    _custom_headers = await set_env_variables_in_header(custom_headers=_custom_headers)

    if updated_endpoint.include_subpath:
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=request.app,
            path=updated_endpoint.path,
            target=updated_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,  # Defaults not available in model? assuming None logic handles it
            merge_query_params=None,
            dependencies=None,
            cost_per_request=updated_endpoint.cost_per_request,
            endpoint_id=updated_endpoint.id or endpoint_id or "",
            guardrails=getattr(updated_endpoint, "guardrails", None),
            methods=updated_endpoint.methods,
            default_query_params=updated_endpoint.default_query_params,
        )
    else:
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=request.app,
            path=updated_endpoint.path,
            target=updated_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=updated_endpoint.cost_per_request,
            endpoint_id=updated_endpoint.id or endpoint_id or "",
            guardrails=getattr(updated_endpoint, "guardrails", None),
            methods=updated_endpoint.methods,
            default_query_params=updated_endpoint.default_query_params,
        )

    return PassThroughEndpointResponse(
        endpoints=[updated_endpoint] if updated_endpoint else []
    )


@router.post(
    "/config/pass_through_endpoint",
    dependencies=[Depends(user_api_key_auth)],
)
async def create_pass_through_endpoints(
    data: PassThroughGenericEndpoint,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create new pass-through endpoint
    """
    from litellm._uuid import uuid
    from litellm.proxy.proxy_server import (
        get_config_general_settings,
        update_config_general_settings,
    )

    ## Get existing pass-through endpoint field value

    try:
        response: ConfigFieldInfo = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        response = ConfigFieldInfo(
            field_name="pass_through_endpoints", field_value=None
        )

    ## Auto-generate ID if not provided
    # Exclude is_from_config as it's a response-only field (computed at read time)
    data_dict = data.model_dump(exclude={"is_from_config"})
    if data_dict.get("id") is None:
        data_dict["id"] = str(uuid.uuid4())

    if response.field_value is None:
        response.field_value = [data_dict]
    elif isinstance(response.field_value, List):
        response.field_value.append(data_dict)

    ## Update db
    updated_data = ConfigFieldUpdate(
        field_name="pass_through_endpoints",
        field_value=response.field_value,
        config_type="general_settings",
    )
    await update_config_general_settings(
        data=updated_data, user_api_key_dict=user_api_key_dict
    )

    # Return the created endpoint with the generated ID
    created_endpoint = PassThroughGenericEndpoint(**data_dict)

    # Register the new route
    _custom_headers: Optional[dict] = created_endpoint.headers or {}
    _custom_headers = await set_env_variables_in_header(custom_headers=_custom_headers)

    if created_endpoint.include_subpath:
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=request.app,
            path=created_endpoint.path,
            target=created_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=created_endpoint.cost_per_request,
            endpoint_id=created_endpoint.id or "",
            guardrails=getattr(created_endpoint, "guardrails", None),
            methods=created_endpoint.methods,
            default_query_params=created_endpoint.default_query_params,
        )
    else:
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=request.app,
            path=created_endpoint.path,
            target=created_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=created_endpoint.cost_per_request,
            endpoint_id=created_endpoint.id or "",
            guardrails=getattr(created_endpoint, "guardrails", None),
            methods=created_endpoint.methods,
            default_query_params=created_endpoint.default_query_params,
        )

    return PassThroughEndpointResponse(endpoints=[created_endpoint])


@router.delete(
    "/config/pass_through_endpoint",
    dependencies=[Depends(user_api_key_auth)],
    response_model=PassThroughEndpointResponse,
)
async def delete_pass_through_endpoints(
    endpoint_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete a pass-through endpoint by ID.

    Returns - the deleted endpoint
    """
    from litellm.proxy.proxy_server import (
        get_config_general_settings,
        update_config_general_settings,
    )

    ## Get existing pass-through endpoint field value

    try:
        response: ConfigFieldInfo = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        response = ConfigFieldInfo(
            field_name="pass_through_endpoints", field_value=None
        )

    ## Update field by removing endpoint
    pass_through_endpoint_data: Optional[List] = response.field_value
    if response.field_value is None or pass_through_endpoint_data is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "There are no pass-through endpoints setup."},
        )

    # Find the endpoint to delete
    found_endpoint = _find_endpoint_by_id(pass_through_endpoint_data, endpoint_id)

    if found_endpoint is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Endpoint with ID '{}' was not found in pass-through endpoint list.".format(
                    endpoint_id
                )
            },
        )

    # Find the index for deleting from the list
    endpoint_index = None
    for idx, endpoint in enumerate(pass_through_endpoint_data):
        _endpoint = (
            PassThroughGenericEndpoint(**endpoint)
            if isinstance(endpoint, dict)
            else endpoint
        )
        if _endpoint.id == endpoint_id:
            endpoint_index = idx
            break

    if endpoint_index is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Could not find index for endpoint with ID '{endpoint_id}'"
            },
        )

    # Remove the endpoint
    pass_through_endpoint_data.pop(endpoint_index)
    response_obj = found_endpoint

    # Remove routes from registry
    InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id)

    ## Update db
    updated_data = ConfigFieldUpdate(
        field_name="pass_through_endpoints",
        field_value=pass_through_endpoint_data,
        config_type="general_settings",
    )
    await update_config_general_settings(
        data=updated_data, user_api_key_dict=user_api_key_dict
    )

    return PassThroughEndpointResponse(endpoints=[response_obj])


def _find_endpoint_by_id(
    endpoints_data: List,
    endpoint_id: str,
) -> Optional[PassThroughGenericEndpoint]:
    """
    Find an endpoint by ID.

    Args:
        endpoints_data: List of endpoint data (dicts or PassThroughGenericEndpoint objects)
        endpoint_id: ID to search for

    Returns:
        Found endpoint or None if not found
    """
    for endpoint in endpoints_data:
        _endpoint: Optional[PassThroughGenericEndpoint] = None
        if isinstance(endpoint, dict):
            _endpoint = PassThroughGenericEndpoint(**endpoint)
        elif isinstance(endpoint, PassThroughGenericEndpoint):
            _endpoint = endpoint

        # Only compare IDs to IDs
        if _endpoint is not None and _endpoint.id == endpoint_id:
            return _endpoint

    return None


async def initialize_pass_through_endpoints_in_db():
    """
    Gets all pass-through endpoints from db and initializes them in the proxy server.
    """
    pass_through_endpoints = await _get_pass_through_endpoints_from_db()
    await initialize_pass_through_endpoints(
        pass_through_endpoints=pass_through_endpoints
    )
