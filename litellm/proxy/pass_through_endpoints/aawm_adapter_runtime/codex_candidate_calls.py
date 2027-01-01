"""Wave 6F extraction: Codex auto-agent provider candidate request functions.

Behavior-preserving extraction from llm_passthrough_endpoints.py.
Do not import llm_passthrough_endpoints at module scope.
"""

from __future__ import annotations
# ruff: noqa: F821 - free names resolve via host globals after install() rebind

import asyncio
import copy
import hashlib
import inspect
import json
import math
import os
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from types import FunctionType, MethodType
from typing import TYPE_CHECKING, Any, Callable, Optional, Union, cast

import litellm
from litellm._logging import verbose_aawm_route_logger
from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    _PC16_VALIDATION_HEADER,
    place_pc16_reduced_server_context,
    stamp_pc16_server_validation_marker,
)
from litellm.llms.anthropic.experimental_pass_through.providers.opencode_zen.constants import (
    _OPENCODE_GO_CREDENTIAL_FAMILY,
    _OPENCODE_GO_TARGET_FAMILY,
    _OPENCODE_ZEN_CREDENTIAL_FAMILY,
    _OPENCODE_ZEN_TARGET_FAMILY,
)
from litellm.llms.cohere.chat.v2_transformation import (
    prepare_cohere_v2_strict_completion_kwargs,
    restore_cohere_responses_function_parameters,
    shield_cohere_responses_function_parameters,
)
from litellm.llms.xai.route_descriptors import (
    GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
    GROK_NATIVE_OAUTH_ROUTE_FAMILY,
    XAI_OAUTH_CREDENTIAL_FAMILY,
    XAI_OAUTH_ROUTE_FAMILY,
)
from litellm.proxy.pass_through_endpoints.aawm_text_watermark.config import (
    load_text_watermark_config,
)
from litellm.proxy.pass_through_endpoints.aawm_text_watermark.policy import (
    apply_request_watermark_egress,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.audit_persist import (
    _aawm_alias_route_healthy_json_enabled,
    _emit_aawm_terminal_error,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.attempt_records import (
    _persist_opencode_go_direct_rejection_audit,
    alibaba_ciphertext_repair_prohibited,
    begin_alibaba_ciphertext_subattempt,
    finish_alibaba_ciphertext_subattempt,
    mark_alibaba_downstream_response_committed,
    note_alibaba_ciphertext_repair_blocked,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.opencode_go_preflight import (
    classify_opencode_go_credential_preflight_reason,
    raise_opencode_go_preflight,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.opencode_go_rejections import (
    build_opencode_go_rejection_evidence,
    extract_opencode_go_offending_tool_index,
    opencode_go_tool_type,
    opencode_go_tool_types,
    record_opencode_go_rejection_evidence,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.lane_keys import (
    capture_cohere_attempt_credential_sentinel,
    clear_cohere_attempt_credential_sentinel,
    stamp_cohere_attempt_credential_sentinel,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY,
)
from litellm.secret_managers.credential_error_sanitizer import (
    sanitize_credential_error_message,
)
from litellm.proxy.pass_through_endpoints.provider_failure_classifiers.opencode_go import (
    apply_opencode_go_failure_classification,
    classify_opencode_go_failure,
    extract_opencode_go_status_code,
)

# First-event / connect probe budget. Not a total-generation ceiling (OC-021).
_OPENCODE_GO_ALIAS_CANDIDATE_TIMEOUT_SECONDS = 30.0
_OPENCODE_GO_NONSEMANTIC_TOOL_CHOICE = frozenset({"auto", "none"})
_NOUS_TOOL_CHOICE_ENUMS = frozenset({"auto", "none", "required"})
_CURSOR_REPLAY_TTL_SECONDS = 600.0
_CURSOR_REPLAY_MAX_SIZE = 256
_CURSOR_REPLAY_MAX_ENTRY_BYTES = 1 * 1024 * 1024
_CURSOR_REPLAY_MAX_TOTAL_BYTES = 16 * 1024 * 1024
# Live Ohmypi expert skip sample is 43 completed pairs
# (alpha-error.jsonl 2026-09-19T01:19:58Z). Keep a finite cap.
_CURSOR_REPLAY_MAX_STOCK_FUNCTION_CALLS = 64
_CURSOR_REPLAY_MAX_STOCK_INPUT_ITEMS = 256
_OHMYPI_CLIENT_HISTORY_EXTRA_KEYS = frozenset({"aawm_route_identity"})
_OHMYPI_CLIENT_HISTORY_MESSAGE_ROLES = frozenset(
    {"assistant", "developer", "system", "user"}
)
_OHMYPI_CLIENT_HISTORY_MESSAGE_STATUSES = frozenset({"completed"})
_OHMYPI_CURSOR_REASONING_CORE_KEYS = frozenset(
    {"type", "encrypted_content", "summary", "id", "status"}
)
_OHMYPI_SKIP_HISTORY_ITEM = object()
_CURSOR_REPLAY_ACLOSE_TIMEOUT_SECONDS = 1.0
_CURSOR_REPLAY_SHUTDOWN_TIMEOUT_SECONDS = 2.0
_CURSOR_REPLAY_REGISTRY: OrderedDict[str, dict[str, Any]] = OrderedDict()
_CURSOR_REPLAY_TOTAL_BYTES = 0
_CURSOR_REPLAY_DISPOSAL_TASKS: set[asyncio.Task[Any]] = set()
_CURSOR_REPLAY_SHUTDOWN_STARTED = False
_CURSOR_REPLAY_VALIDATION_RUN_COUNT = 0
_CURSOR_REPLAY_RECEIPT_REUSE_COUNT = 0
_CURSOR_REPLAY_REQUEST_RECEIPT: ContextVar[
    Optional["_CursorReplayRequestReceipt"]
] = ContextVar("cursor_replay_request_receipt", default=None)
_CURSOR_TOOL_CONTINUATION_CUE = (
    "Finish the original user request using the completed tool result above. "
    "Do not repeat completed tool calls."
)
_CURSOR_TOOL_CONTINUATION_CUE_MARKER = "_cursor_tool_continuation_cue"

_CURSOR_SESSION_CONTINUATION_FAILURE_MARKER = (
    "_cursor_session_continuation_failure"
)
_CURSOR_RETAINED_TRANSPORT_FAILURE_MARKER = "_cursor_retained_transport_failure"
_CURSOR_REPLAY_STATE_BOUND_EXCEEDED_MARKER = "_cursor_replay_state_bound_exceeded"
_CURSOR_CONTINUATION_EVIDENCE_FIELD = "cursor_continuation_evidence"
_CURSOR_REPLAY_STATE_FIELD = "_cursor_replay_state"
_CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD = "cursor_sanitized_proto_structure"
_CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD = (
    "cursor_replay_fresh_dispatch_reject"
)
_CURSOR_REQUEST_SCHEMA_REJECTION_FIELD = "_aawm_schema_rejection"
_CURSOR_PROTO_STRUCTURE_MAX_DEPTH = 3
_CURSOR_PROTO_STRUCTURE_MAX_ITEMS = 64
_CURSOR_REPLAY_DIAGNOSTIC_MAX_INDEX = 4096
_CURSOR_REPLAY_DIAGNOSTIC_MAX_KEY_COUNT = 32
_CURSOR_REPLAY_DIAGNOSTIC_MAX_TOKEN_CHARS = 64
_CURSOR_RETAINED_HISTORY_REJECTION_FIELD = (
    "_cursor_retained_history_rejection"
)
_CURSOR_RETAINED_HISTORY_DIAGNOSTIC_TYPES = frozenset(
    {
        "message",
        "agent_message",
        "function_call",
        "function_call_output",
        "reasoning",
        "computer_call",
        "computer_call_output",
        "mcp_call",
        "mcp_call_output",
        "mcp_approval_request",
        "mcp_approval_response",
        "item_reference",
        "tool_use",
        "tool_result",
    }
)
_CURSOR_RETAINED_HISTORY_DIAGNOSTIC_KEYS = frozenset(
    {
        "type",
        "id",
        "status",
        "role",
        "author",
        "recipient",
        "content",
        "summary",
        "annotations",
        "name",
        "arguments",
        "call_id",
        "callId",
        "output",
        "namespace",
        "action",
        "computer",
        "pending_safety_checks",
        "acknowledged_safety_checks",
        "server_label",
        "item_id",
        "internal_chat_message_metadata_passthrough",
    }
)
_CURSOR_AUTO_REVIEW_ALIASES = frozenset(
    {
        "codex-auto-review",
        "auto-review",
        "chatgpt/codex-auto-review",
    }
)
_CURSOR_AUTO_REVIEW_CANONICAL_ALIAS = "codex-auto-review"
_CURSOR_AUTO_REVIEW_DIAGNOSTIC_SWITCH = "1"
_CURSOR_AUTO_REVIEW_DIAGNOSTIC_ENVIRONMENT = "litellm-alpha"
_CURSOR_AUTO_REVIEW_DIAGNOSTIC_MAX_RESULT_BYTES = 64 * 1024
_CURSOR_AUTO_REVIEW_DIAGNOSTIC_MAX_EVENTS = 64
_CURSOR_OBSERVATION_ALIAS = "sota-cursor"
_CURSOR_OBSERVATION_ENVIRONMENT = "litellm-alpha"
_CURSOR_OBSERVATION_MAX_TEXT_HASH_BYTES = 64 * 1024
_CURSOR_OBSERVATION_MAX_CONTENT_ITEMS = 8
_CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS = 32
_CURSOR_AUTO_REVIEW_DIAGNOSTIC_EVENT_FIELDS = (
    ("interactionUpdate", "interaction_update_count"),
    ("textDelta", "text_delta_count"),
    ("turnEnded", "turn_ended_count"),
    ("execServerMessage", "exec_server_message_count"),
    ("toolCall", "tool_event_count"),
    ("toolCallStarted", "tool_event_count"),
    ("toolCallDelta", "tool_event_count"),
    ("toolCallCompleted", "tool_event_count"),
    ("partialToolCall", "tool_event_count"),
    ("mcpToolCall", "mcp_tool_event_count"),
    ("mcpToolCallStarted", "mcp_tool_event_count"),
    ("mcpToolCallDelta", "mcp_tool_event_count"),
    ("mcpToolCallCompleted", "mcp_tool_event_count"),
    ("functionCall", "tool_event_count"),
    ("toolUse", "tool_event_count"),
)
_CURSOR_AGENT_ALLOWED_TOOLS_HEADER = "x-cursor-agent-allowed-tools"
_CURSOR_REQUEST_SCHEMA_REJECTION_REASONS = frozenset(
    {
        "function_call_fields",
        "unresolved_call_id",
        "item_not_object",
        "item_type",
        "cursor_continuation_identifier",
    }
)
_CURSOR_REQUEST_SCHEMA_REJECTION_CATEGORIES = frozenset(
    {"request_shape", "tool_schema"}
)
_CURSOR_REQUEST_SCHEMA_REJECTION_OBJECT_TYPES = frozenset(
    {"function_call", "function_call_output", "object", "unknown"}
)
_CURSOR_SUBAGENT_SCHEMA_REJECTION_PREFIXES = (
    "Cursor Agent advertised ",
    "Cursor Agent subagent operation requires the advertised spawn_agent tool.",
    "Cursor Agent subagent operation requests readonly execution, ",
)
_CURSOR_REQUEST_SCHEMA_SAFE_KEYS = frozenset(
    {
        "arguments",
        "call_id",
        "content",
        "function",
        "id",
        "name",
        "output",
        "role",
        "type",
    }
)
_CURSOR_REPLAY_FRESH_DISPATCH_REJECTION_STAGES = frozenset(
    {
        "stock_full_history",
        "provider_neutral_tools",
        "fresh_body_copy",
        "rebuilt_body_replay_unsafe",
    }
)
_CURSOR_REPLAY_FRESH_DISPATCH_REJECTION_REASONS = frozenset(
    {
        "request_body_shape",
        "missing_replay_state",
        "replay_state_lookup",
        "replay_state_copy",
        "invalid_replay_state",
        "retained_session_present",
        "messages_container",
        "messages_empty",
        "message_role",
        "message_conversion",
        "replayed_input_container",
        "input_container",
        "input_item_count",
        "item_not_object",
        "item_key_set",
        "item_type",
        "agent_message_identity",
        "id_shape",
        "metadata_shape",
        "metadata_key_set",
        "metadata_value_type",
        "content_container",
        "content_part_container",
        "content_part_keys",
        "content_part_type",
        "content_part_text_type",
        "empty_user_text",
        "function_call_position",
        "function_call_count",
        "function_call_output_position",
        "function_call_output_count",
        "function_call_fields",
        "call_id_shape",
        "call_id_alias_mismatch",
        "function_name",
        "function_namespace",
        "arguments_not_object",
        "output_container",
        "output_not_string",
        "call_graph",
        "unresolved_call_id",
        "tool_container",
        "tool_item",
        "tool_type_validation",
        "tool_key_set",
        "tool_name",
        "tool_transform",
        "tool_validation",
        "tool_canonical_mismatch",
        "tool_copy_failure",
        "copy_failure",
        "replay_safety_rejected",
        "previous_response_id",
        "id_only_reasoning_reference",
        "explicit_item_reference",
        "invalid_body_shape",
        "cursor_continuation_identifier",
        "replay_entry_too_large",
        "replay_registry_capacity",
    }
)
_CURSOR_CONTINUATION_FIELDS = frozenset(
    {
        "previous_response_id",
        "message_id",
        "messageId",
        "conversation_id",
        "conversationId",
        "conversation_group_id",
        "conversationGroupId",
        "run_id",
        "runId",
        "agent_session_id",
        "agentSessionId",
    }
)
_CURSOR_REPLAY_PRESERVED_STATUS_CODES = frozenset(
    {408, 500, 502, 503, 504, 529}
)


def _build_nous_candidate_preflight_diagnostic(
    *,
    unsupported_capabilities: list[str],
    request_body: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a bounded diagnostic for Nous contract-incompatibility rejects."""
    tool_choice_key_present = "tool_choice" in request_body
    tool_choice = request_body.get("tool_choice")
    if not tool_choice_key_present:
        tool_choice_type = "absent"
    elif tool_choice is None:
        tool_choice_type = "null"
    elif isinstance(tool_choice, bool):
        tool_choice_type = "boolean"
    elif isinstance(tool_choice, str):
        tool_choice_type = "string"
    elif isinstance(tool_choice, dict):
        tool_choice_type = "object"
    elif isinstance(tool_choice, list):
        tool_choice_type = "array"
    elif isinstance(tool_choice, (int, float)):
        tool_choice_type = "number"
    else:
        tool_choice_type = "other"

    return {
        "unsupported_capabilities": [
            capability
            for capability in unsupported_capabilities
            if capability in {"streaming", "function_calling", "tool_choice"}
        ],
        "tool_choice_key_present": tool_choice_key_present,
        "tool_choice_present": tool_choice is not None,
        "tool_choice_type": tool_choice_type,
        "tool_choice_enum": (
            tool_choice
            if isinstance(tool_choice, str)
            and tool_choice in _NOUS_TOOL_CHOICE_ENUMS
            else None
        ),
    }


def _emit_nous_candidate_preflight_diagnostic(
    diagnostic: Mapping[str, Any],
) -> None:
    """Emit only fixed-domain Nous preflight evidence to the route logger."""
    try:
        verbose_aawm_route_logger.warning(
            "AAWM_NOUS_CANDIDATE_PREFLIGHT_REJECTION: %s",
            json.dumps(
                {
                    "event": "nous_candidate_preflight_rejection",
                    "diagnostic": dict(diagnostic),
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    except Exception:
        # Diagnostic logging must never alter candidate selection or fallback.
        pass


def _nous_catalog_capability_info(*, adapter_model: str) -> dict[str, Any]:
    """Load Nous catalog capability flags without provider credential lookup."""
    try:
        from litellm.utils import _get_model_info_helper

        model_info = _get_model_info_helper(
            model=adapter_model,
            custom_llm_provider="nous",
        )
    except Exception:
        model_info = {}
    if not isinstance(model_info, dict):
        return {}
    return model_info


def _nous_alias_probe_unsupported_capabilities(
    *,
    client_requested_stream: bool,
    requested_tools: bool,
    requested_tool_choice: bool,
    model_info: Mapping[str, Any],
) -> list[str]:
    """Return remaining unsupported capabilities on the adapted alias body."""
    supports_streaming = model_info.get("supports_streaming")
    if supports_streaming is None:
        supports_streaming = model_info.get("supports_native_streaming")
    supports_function_calling = model_info.get("supports_function_calling")
    supports_tool_choice = model_info.get("supports_tool_choice")
    unsupported_capabilities: list[str] = []
    if client_requested_stream and supports_streaming is not True:
        unsupported_capabilities.append("streaming")
    if requested_tools and supports_function_calling is not True:
        unsupported_capabilities.append("function_calling")
    if requested_tool_choice and supports_tool_choice is not True:
        unsupported_capabilities.append("tool_choice")
    return unsupported_capabilities


def _raise_nous_alias_probe_contract_incompatible(
    *,
    unsupported_capabilities: list[str],
    request_body: Mapping[str, Any],
) -> None:
    """Raise tagged alias-probe ineligible before Nous JWT or provider egress."""
    from litellm.proxy._types import ProxyException

    nous_preflight_diagnostic = _build_nous_candidate_preflight_diagnostic(
        unsupported_capabilities=unsupported_capabilities,
        request_body=request_body,
    )
    _emit_nous_candidate_preflight_diagnostic(nous_preflight_diagnostic)
    incompatibility = ValueError(
        "Nous candidate capability metadata does not support "
        + ", ".join(unsupported_capabilities)
    )
    message = (
        "Nous auto-agent candidate is incompatible with the "
        "requested Codex contract for the selected model."
    )
    exc = ProxyException(
        message=message,
        type="invalid_request_error",
        param="model",
        code=400,
    )
    setattr(exc, "candidate_status", "ineligible")
    setattr(exc, "ineligibility_reason", "contract_incompatible")
    setattr(exc, "failure_phase", "candidate_preflight")
    setattr(exc, "attempted_provider_call", False)
    setattr(
        exc,
        "nous_candidate_preflight_diagnostic",
        nous_preflight_diagnostic,
    )
    setattr(
        exc,
        "detail",
        {
            "error": {
                "message": message,
                "code": "aawm_codex_auto_agent_candidate_ineligible",
            },
            "unsupported_capabilities": unsupported_capabilities,
            "nous_candidate_preflight_diagnostic": nous_preflight_diagnostic,
        },
    )
    raise exc from incompatibility


def _raise_nous_direct_dispatch_unsupported(
    *,
    unsupported_capabilities: list[str],
) -> None:
    """Reject a direct Nous request before credential load or provider egress.

    Alias probes keep candidate-ineligibility metadata. Direct dispatch uses
    the ordinary invalid-request error and does not attach that state.
    """
    from litellm.proxy._types import ProxyException

    param_by_capability = {
        "streaming": "stream",
        "function_calling": "tools",
        "tool_choice": "tool_choice",
    }
    param = "stream"
    for capability in ("streaming", "function_calling", "tool_choice"):
        if capability in unsupported_capabilities:
            param = param_by_capability[capability]
            break
    raise ProxyException(
        message=f"{param} is not supported for this Nous Portal model.",
        type="invalid_request_error",
        param=param,
        code=400,
    )


class _CursorPostEgressOutputError(ValueError):
    """A returned Cursor payload could not be normalized after provider Run."""


def _raise_codex_alibaba_auto_review_validation_error(
    reason: str,
    *,
    diagnostic: Optional[Mapping[str, Any]] = None,
) -> None:
    from litellm.proxy._types import ProxyException

    detail_message = reason
    if isinstance(diagnostic, Mapping):
        detail_message = (
            f"{reason} "
            f"guard={diagnostic.get('reason', 'unknown')};"
            f"choice_count={diagnostic.get('choice_count', -1)};"
            f"finish={diagnostic.get('finish', 'unknown')};"
            f"role={diagnostic.get('role', 'unknown')};"
            f"content_type={diagnostic.get('content_type', 'unknown')};"
            "raw_retention_present="
            f"{bool(diagnostic.get('raw_retention_present', False))}"
        )

    proxy_exc = ProxyException(
        message=detail_message,
        type="upstream_error",
        param="model",
        code=502,
    )
    setattr(proxy_exc, "status_code", 502)
    setattr(proxy_exc, "_aawm_provider_returned", True)
    setattr(proxy_exc, "attempted_provider_call", True)
    setattr(proxy_exc, "failure_phase", "candidate_post_egress_normalization")
    setattr(proxy_exc, "candidate_status", "retryable")
    setattr(
        proxy_exc,
        "detail",
        {
            "error": {
                "message": detail_message,
                "code": "upstream_transient_internal",
                "type": "upstream_error",
            },
            **(
                {"diagnostic": dict(diagnostic)}
                if isinstance(diagnostic, Mapping)
                else {}
            ),
        },
    )
    raise proxy_exc from None


def _validate_codex_alibaba_auto_review_completion_or_raise(
    completion_response: Any,
    *,
    schema: Optional[dict[str, Any]],
) -> None:
    from litellm.llms.alibaba_token_plan.adapters import (
        adapter as _alibaba_token_plan_adapters,
    )

    try:
        _alibaba_token_plan_adapters.validate_codex_auto_review_completion(
            completion_response,
            schema=schema,
        )
    except ValueError as exc:
        diagnostic = (
            _alibaba_token_plan_adapters.codex_auto_review_completion_diagnostic(
                completion_response,
                validation_error=exc,
            )
        )
        _raise_codex_alibaba_auto_review_validation_error(
            "Alibaba Token Plan auto-review provider response failed "
            "native completion validation.",
            diagnostic=diagnostic,
        )


def _validate_codex_alibaba_auto_review_response_body_or_raise(
    response_body: Mapping[str, Any],
    *,
    schema: Optional[dict[str, Any]],
) -> None:
    from litellm.exceptions import JSONSchemaValidationError
    from litellm.llms.alibaba_token_plan.adapters import (
        adapter as _alibaba_token_plan_adapters,
    )

    try:
        _alibaba_token_plan_adapters.validate_codex_auto_review_response_body(
            response_body,
            schema=schema,
        )
    except JSONSchemaValidationError:
        _raise_codex_alibaba_auto_review_validation_error(
            "Alibaba Token Plan auto-review provider response failed "
            "output schema validation."
        )


class _CursorRequestSchemaError(ValueError):
    """A bounded pre-egress Cursor request-shape rejection."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        category: str,
        object_type: str,
        item_index: Optional[int] = None,
        item: Any = None,
    ) -> None:
        super().__init__(message)
        if (
            reason not in _CURSOR_REQUEST_SCHEMA_REJECTION_REASONS
            or category not in _CURSOR_REQUEST_SCHEMA_REJECTION_CATEGORIES
            or object_type not in _CURSOR_REQUEST_SCHEMA_REJECTION_OBJECT_TYPES
        ):
            raise ValueError("Invalid bounded Cursor request-schema diagnostic.")
        diagnostic: dict[str, Any] = {
            "stage": "request_preparation",
            "reason": reason,
            "category": category,
            "object_type": object_type,
        }
        bounded_item_index = _cursor_replay_bounded_diagnostic_index(item_index)
        if bounded_item_index is not None:
            diagnostic["item_index"] = bounded_item_index
        safe_keys = _cursor_request_schema_safe_keys(item)
        if safe_keys:
            diagnostic["safe_keys"] = list(safe_keys)
        setattr(self, _CURSOR_REQUEST_SCHEMA_REJECTION_FIELD, diagnostic)


@dataclass(frozen=True)
class _CursorReplayFreshDispatchReject:
    stage: str
    reason: str
    item_index: Optional[int] = None
    tool_index: Optional[int] = None
    item_type: Optional[str] = None
    tool_type: Optional[str] = None
    item_keys: Optional[tuple[str, ...]] = None
    tool_keys: Optional[tuple[str, ...]] = None

    def to_dict(self) -> dict[str, Any]:
        diagnostic: dict[str, Any] = {
            "stage": self.stage,
            "reason": self.reason,
        }
        for field in ("item_index", "tool_index", "item_type", "tool_type"):
            value = getattr(self, field)
            if value is not None:
                diagnostic[field] = value
        for field in ("item_keys", "tool_keys"):
            value = getattr(self, field)
            if value is not None:
                diagnostic[field] = list(value)
        return diagnostic


@dataclass(frozen=True)
class _CursorReplayValidationResult:
    value: Any
    rejection: Optional[_CursorReplayFreshDispatchReject] = None


@dataclass(frozen=True)
class _CursorReplayRequestReceipt:
    """Request-local fail-closed replay validation bound to one body identity."""

    body_ref: Any
    body_id: int
    body_fingerprint: str
    history: Any
    tools: Any
    call_graph: Any
    opaque_state_rejected: bool = True


@dataclass(frozen=True)
class _CursorReplayFreshDispatchBuildResult:
    body: Optional[dict[str, Any]]
    rejection: Optional[_CursorReplayFreshDispatchReject] = None
    receipt: Optional[_CursorReplayRequestReceipt] = None


def _cursor_replay_safe_diagnostic_token(value: Any) -> Optional[str]:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > _CURSOR_REPLAY_DIAGNOSTIC_MAX_TOKEN_CHARS
        or re.fullmatch(r"[A-Za-z0-9_.-]+", value) is None
    ):
        return None
    return value


def _cursor_observation_enabled(
    *,
    request: Any,
    request_body: Mapping[str, Any],
) -> bool:
    """Gate bounded Cursor observation to alpha traffic in the rollup scope."""
    if (
        os.getenv("AAWM_LITELLM_ENVIRONMENT", "").strip()
        != _CURSOR_OBSERVATION_ENVIRONMENT
    ):
        return False
    metadata = request_body.get("litellm_metadata")
    if not isinstance(metadata, Mapping):
        return False
    alias = metadata.get("codex_auto_agent_alias")
    if not (isinstance(alias, str) and alias.strip().casefold() == (
        _CURSOR_OBSERVATION_ALIAS
    )):
        return False
    try:
        request_state = getattr(request, "state", None)
        cached_origin = getattr(
            request_state,
            "aawm_alias_request_context",
            None,
        )
        if not isinstance(cached_origin, Mapping):
            return False
        origin_context = dict(cached_origin)
    except Exception:  # noqa: BLE001
        return False
    try:
        from litellm.proxy.aawm_route_logging import (
            _aawm_route_rollup_observation_scope_matches,
        )
    except Exception:  # noqa: BLE001
        return False
    try:
        if not _aawm_route_rollup_observation_scope_matches(
            origin_context,
            origin_identity=None,
        ):
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _emit_cursor_observation_payload(
    *,
    request: Any,
    payload: dict[str, Any],
) -> None:
    try:
        payload["event"] = "cursor049_observation"
        payload["code_provenance"] = _cursor_observation_code_provenance()
        correlation_id = _cursor_retained_history_correlation_id(request)
        if correlation_id is not None:
            payload["litellm_call_id"] = correlation_id
        verbose_aawm_route_logger.info(
            "AAWM_CURSOR049_OBSERVATION: %s",
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
        )
    except Exception:
        # Observation must never alter continuation or fresh-dispatch behavior.
        return


def _cursor_observation_fingerprint(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _cursor_observation_tool_output_evidence(
    outputs: list[tuple[str, str]],
) -> dict[str, Any]:
    bounded_outputs = outputs[:_CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS]
    call_ids: list[str] = []
    hashes: list[str] = []
    lengths: list[int] = []
    for call_id, output in bounded_outputs:
        call_ids.append(_cursor_replay_safe_diagnostic_token(call_id) or "other")
        encoded = str(output).encode("utf-8")
        hashes.append(hashlib.sha256(encoded).hexdigest())
        lengths.append(len(encoded))
    return {
        "tool_output_call_ids": call_ids,
        "tool_output_hashes": hashes,
        "tool_output_lengths": lengths,
        "tool_outputs_omitted_unbounded": (
            len(outputs) > _CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS
        ),
    }


def _cursor_observation_request_identity(
    cursor_request: Mapping[str, Any],
) -> dict[str, Any]:
    run_request = _cursor_as_mapping(cursor_request.get("runRequest"))
    action = _cursor_as_mapping(run_request.get("action"))
    user_message_action = _cursor_as_mapping(action.get("userMessageAction"))
    user_message = _cursor_as_mapping(user_message_action.get("userMessage"))
    user_text = user_message.get("text")
    user_text = user_text if isinstance(user_text, str) else ""
    history = user_message_action.get("conversationHistory")
    history = history if isinstance(history, Mapping) else {}
    history_items = history.get("messages")
    history_items = history_items if isinstance(history_items, list) else []
    roles: list[str] = []
    call_ids: list[str] = []
    content_omitted = False
    for raw_item in history_items[:_CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS]:
        item = _cursor_as_mapping(raw_item)
        user = item.get("user")
        assistant = item.get("assistant")
        tool = item.get("tool")
        if isinstance(user, Mapping):
            roles.append("user")
            contents = user.get("content")
            contents = contents if isinstance(contents, list) else []
            content_omitted = content_omitted or len(contents) > (
                _CURSOR_OBSERVATION_MAX_CONTENT_ITEMS
            )
            continue
        if isinstance(assistant, Mapping):
            roles.append("assistant")
            contents = assistant.get("content")
            contents = contents if isinstance(contents, list) else []
            content_omitted = content_omitted or len(contents) > (
                _CURSOR_OBSERVATION_MAX_CONTENT_ITEMS
            )
            for raw_content in contents[:_CURSOR_OBSERVATION_MAX_CONTENT_ITEMS]:
                content = _cursor_as_mapping(raw_content)
                tool_call = content.get("toolCall")
                if not isinstance(tool_call, Mapping):
                    continue
                call_ids.append(
                    _cursor_replay_safe_diagnostic_token(
                        tool_call.get("toolCallId")
                    )
                    or "other"
                )
            continue
        if isinstance(tool, Mapping):
            roles.append("tool")
            call_ids.append(
                _cursor_replay_safe_diagnostic_token(tool.get("toolCallId"))
                or "other"
            )
            contents = tool.get("content")
            contents = contents if isinstance(contents, list) else []
            content_omitted = content_omitted or len(contents) > (
                _CURSOR_OBSERVATION_MAX_CONTENT_ITEMS
            )
            continue
        roles.append("other")
    return {
        "native_run_id": _cursor_replay_safe_diagnostic_token(
            run_request.get("runId")
        ),
        "native_conversation_id": _cursor_replay_safe_diagnostic_token(
            run_request.get("conversationId")
        ),
        "native_message_id": _cursor_replay_safe_diagnostic_token(
            user_message.get("messageId")
        ),
        "native_agent_session_id": _cursor_replay_safe_diagnostic_token(
            run_request.get("agentSessionId")
        ),
        "user_message_text_sha256": hashlib.sha256(
            user_text.encode("utf-8")
        ).hexdigest(),
        "conversation_history_roles": roles,
        "conversation_history_call_ids": call_ids,
        "identity_omitted_unbounded": len(history_items)
        > _CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS,
        "conversation_history_content_omitted_unbounded": content_omitted,
    }


def _cursor_observation_result_evidence(result: Any) -> dict[str, Any]:
    text = getattr(result, "text", "")
    if not isinstance(text, str):
        text = ""
    encoded = text.encode("utf-8")
    tool_calls = getattr(result, "tool_calls", [])
    if not isinstance(tool_calls, list):
        tool_calls = []
    tool_call_ids = [
        _cursor_replay_safe_diagnostic_token(item.get("call_id")) or "other"
        for item in tool_calls
        if isinstance(item, Mapping)
    ][:_CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS]
    events = getattr(result, "events", [])
    if not isinstance(events, list):
        events = []
    event_counts: dict[str, int] = {}
    for raw_event in events[:_CURSOR_AUTO_REVIEW_DIAGNOSTIC_MAX_EVENTS]:
        event = raw_event if isinstance(raw_event, Mapping) else {}
        recognized = False
        for event_name, count_name in (
            _CURSOR_AUTO_REVIEW_DIAGNOSTIC_EVENT_FIELDS
        ):
            if event_name in event:
                event_counts[count_name] = event_counts.get(count_name, 0) + 1
                recognized = True
        if not recognized:
            event_counts["unknown_event_count"] = (
                event_counts.get("unknown_event_count", 0) + 1
            )
    exec_server_messages = getattr(result, "exec_server_messages", [])
    if not isinstance(exec_server_messages, list):
        exec_server_messages = []
    return {
        "result_text_sha256": hashlib.sha256(
            encoded[:_CURSOR_OBSERVATION_MAX_TEXT_HASH_BYTES]
        ).hexdigest(),
        "result_text_sha256_truncated": len(encoded)
        > _CURSOR_OBSERVATION_MAX_TEXT_HASH_BYTES,
        "result_text_length": len(text),
        "result_tool_call_ids": tool_call_ids,
        "result_tool_call_count": len(tool_calls),
        "result_turn_ended": bool(getattr(result, "turn_ended", False)),
        "result_end_stream": bool(getattr(result, "end_stream", False)),
        "result_event_type_counts": event_counts,
        "result_exec_server_message_count": len(exec_server_messages),
        "result_omitted_unbounded": len(events)
        > _CURSOR_AUTO_REVIEW_DIAGNOSTIC_MAX_EVENTS,
    }


def _cursor_observation_session_evidence(session: Any) -> dict[str, Any]:
    evidence = getattr(session, "continuation_evidence", None)
    evidence = dict(evidence) if isinstance(evidence, Mapping) else {}
    encode_evidence = getattr(session, "_continuation_encode_evidence", None)
    if isinstance(encode_evidence, list):
        evidence["encode_evidence"] = encode_evidence[
            :_CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS
        ]
        evidence["encode_evidence_omitted_unbounded"] = len(
            encode_evidence
        ) > _CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS
    write_bytes = getattr(session, "_h2_write_bytes_total", None)
    if isinstance(write_bytes, int) and not isinstance(write_bytes, bool):
        evidence["h2_write_bytes_total"] = write_bytes
    encoder_bytes = getattr(session, "_h2_encoder_payload_bytes_total", None)
    if isinstance(encoder_bytes, int) and not isinstance(encoder_bytes, bool):
        evidence["h2_encoder_payload_bytes_total"] = encoder_bytes
    writer_handoff_attempt = getattr(
        session,
        "_h2_first_result_writer_handoff_attempt",
        None,
    )
    if isinstance(writer_handoff_attempt, Mapping):
        evidence["h2_first_result_writer_handoff_attempt"] = dict(
            writer_handoff_attempt
        )
    return evidence


def _cursor_observation_code_provenance() -> dict[str, Any]:
    module_prefix = (
        "litellm.proxy.pass_through_endpoints.aawm_adapter_runtime"
        ".codex_candidate_calls"
    )
    targets = (
        f"{module_prefix}:_cursor_observation_enabled",
        f"{module_prefix}:_emit_cursor_observation_payload",
        f"{module_prefix}:_perform_codex_auto_agent_cursor_agent_request",
    )
    functions: list[dict[str, Any]] = []
    try:
        from litellm.proxy.aawm_route_logging import (
            _hash_aawm_route_observation_code_object,
        )
    except Exception:  # noqa: BLE001
        return {
            "algorithm": "aawm-code-object-sha256-v1",
            "available": False,
            "functions": [],
            "reason": "shared_hash_helper_unavailable",
        }
    for symbol in targets:
        prefix, local_name = symbol.split(":", 1)
        owner: Any = sys.modules.get(prefix)
        if owner is None:
            functions.append({"symbol": symbol, "digest": None})
            continue
        for attribute_name in local_name.split("."):
            owner = getattr(owner, attribute_name, None)
            if owner is None:
                break
        if isinstance(owner, MethodType):
            function = owner.__func__
        elif isinstance(owner, FunctionType):
            function = owner
        else:
            function = None
        try:
            digest = _hash_aawm_route_observation_code_object(function)
        except Exception:  # noqa: BLE001
            digest = None
        functions.append({"symbol": symbol, "digest": digest})
    connector_provenance: dict[str, Any] = {
        "algorithm": "aawm-code-object-sha256-v1",
        "available": False,
        "functions": [],
        "reason": "connector_provenance_collector_unavailable",
    }
    try:
        from litellm.llms.cursor_agent.connect import (
            _cursor_observation_code_provenance as collect_connector_provenance,
        )

        connector_provenance = collect_connector_provenance()
    except Exception:  # noqa: BLE001
        pass
    return {
        "algorithm": "aawm-code-object-sha256-v1",
        "available": True,
        "functions": functions,
        "connector_provenance": connector_provenance,
    }


def _cursor_observation_encoded_request_evidence(client: Any) -> dict[str, Any]:
    evidence = getattr(client, "_fresh_run_evidence", None)
    if not isinstance(evidence, Mapping):
        return {"fresh_encoded_request_omitted_unbounded": True}
    return {
        "fresh_encoded_request_sha256": evidence.get("encoded_request_sha256"),
        "fresh_encoded_request_bytes": evidence.get("encoded_request_bytes"),
        "fresh_encoded_request_omitted_unbounded": False,
    }


def _cursor_replay_safe_diagnostic_keys(
    value: Any,
) -> Optional[tuple[str, ...]]:
    if not isinstance(value, Mapping):
        return None
    try:
        raw_keys = list(value.keys())
    except Exception:  # noqa: BLE001
        return None
    safe_keys = {
        key
        for key in raw_keys
        if _cursor_replay_safe_diagnostic_token(key) is not None
    }
    return tuple(sorted(safe_keys)[:_CURSOR_REPLAY_DIAGNOSTIC_MAX_KEY_COUNT])


def _cursor_replay_bounded_diagnostic_index(value: Any) -> Optional[int]:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > _CURSOR_REPLAY_DIAGNOSTIC_MAX_INDEX
    ):
        return None
    return value


def _cursor_retained_history_diagnostic_type(
    value: Any,
    *,
    non_object: bool = False,
) -> str:
    if non_object:
        return "non_object"
    return (
        value
        if isinstance(value, str)
        and value in _CURSOR_RETAINED_HISTORY_DIAGNOSTIC_TYPES
        else "other"
    )


def _cursor_retained_history_diagnostic_keys(
    value: Any,
) -> Optional[tuple[str, ...]]:
    if not isinstance(value, Mapping):
        return None
    safe_keys: set[str] = set()
    try:
        for raw_key in value.keys():
            if (
                isinstance(raw_key, str)
                and raw_key in _CURSOR_RETAINED_HISTORY_DIAGNOSTIC_KEYS
            ):
                safe_keys.add(raw_key)
            else:
                safe_keys.add("<other>")
            if len(safe_keys) >= _CURSOR_REPLAY_DIAGNOSTIC_MAX_KEY_COUNT:
                break
    except Exception:  # noqa: BLE001
        return None
    return tuple(sorted(safe_keys)[:_CURSOR_REPLAY_DIAGNOSTIC_MAX_KEY_COUNT])


def _cursor_retained_history_diagnostic_key_list(
    value: Any,
) -> Optional[list[str]]:
    if not isinstance(value, (list, tuple)):
        return None
    safe_keys: set[str] = set()
    for raw_key in list(value)[:_CURSOR_REPLAY_DIAGNOSTIC_MAX_KEY_COUNT]:
        if (
            isinstance(raw_key, str)
            and raw_key in _CURSOR_RETAINED_HISTORY_DIAGNOSTIC_KEYS
        ):
            safe_keys.add(raw_key)
        else:
            safe_keys.add("<other>")
    return sorted(safe_keys)[:_CURSOR_REPLAY_DIAGNOSTIC_MAX_KEY_COUNT]


def _cursor_retained_history_diagnostic_reason(
    value: Any,
    *,
    fallback: str,
) -> str:
    if (
        isinstance(value, str)
        and value in _CURSOR_REPLAY_FRESH_DISPATCH_REJECTION_REASONS
    ):
        return value
    return fallback


def _cursor_retained_history_rejection_diagnostic(
    *,
    item_present: bool,
    item_index: Any = None,
    item: Any = None,
    validator_reason: Any,
) -> dict[str, Any]:
    diagnostic: dict[str, Any] = {
        "item_type": (
            _cursor_retained_history_diagnostic_type(
                item.get("type") if isinstance(item, Mapping) else None,
                non_object=item_present and not isinstance(item, Mapping),
            )
            if item_present
            else "other"
        ),
        "validator_reason": _cursor_retained_history_diagnostic_reason(
            validator_reason,
            fallback="item_type",
        ),
    }
    if item_present:
        bounded_index = _cursor_replay_bounded_diagnostic_index(item_index)
        if bounded_index is not None:
            diagnostic["item_index"] = bounded_index
        item_keys = _cursor_retained_history_diagnostic_keys(item)
        if item_keys:
            diagnostic["item_keys"] = list(item_keys)
    return diagnostic


def _cursor_retained_history_rejection_error(
    *,
    item_present: bool,
    item_index: Any = None,
    item: Any = None,
    validator_reason: Any,
) -> Exception:
    from litellm.llms.cursor_agent.connect import CursorConnectError

    exc = CursorConnectError(
        "Cursor Agent retained continuation requires valid complete tool history.",
        status_code=409,
    )
    try:
        diagnostic = _cursor_retained_history_rejection_diagnostic(
            item_present=item_present,
            item_index=item_index,
            item=item,
            validator_reason=validator_reason,
        )
        setattr(exc, _CURSOR_RETAINED_HISTORY_REJECTION_FIELD, diagnostic)
    except Exception:
        # Diagnostic construction must never replace the original 409.
        pass
    return exc


def _cursor_retained_history_correlation_id(request: Any) -> Optional[str]:
    request_state = getattr(request, "state", None)
    return _cursor_replay_safe_diagnostic_token(
        getattr(request_state, "aawm_alias_request_litellm_call_id", None)
    )


def _emit_cursor_retained_history_rejection_diagnostic(
    *,
    request: Any,
    diagnostic: Any,
) -> None:
    try:
        if not isinstance(diagnostic, Mapping):
            return
        raw_item_type = diagnostic.get("item_type")
        sanitized: dict[str, Any] = {
            "item_type": _cursor_retained_history_diagnostic_type(
                raw_item_type,
                non_object=raw_item_type == "non_object",
            ),
            "validator_reason": _cursor_retained_history_diagnostic_reason(
                diagnostic.get("validator_reason"),
                fallback="item_type",
            ),
        }
        bounded_index = _cursor_replay_bounded_diagnostic_index(
            diagnostic.get("item_index")
        )
        if bounded_index is not None:
            sanitized["item_index"] = bounded_index
        item_keys = _cursor_retained_history_diagnostic_key_list(
            diagnostic.get("item_keys")
        )
        if item_keys:
            sanitized["item_keys"] = item_keys
        payload: dict[str, Any] = {
            "event": "cursor_retained_history_rejection",
            "diagnostic": sanitized,
        }
        correlation_id = _cursor_retained_history_correlation_id(request)
        if correlation_id is not None:
            payload["litellm_call_id"] = correlation_id
        verbose_aawm_route_logger.warning(
            "AAWM_CURSOR_RETAINED_HISTORY_REJECTION: %s",
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
        )
    except Exception:
        # Observability must never alter the retained-continuation outcome.
        return


def _cursor_request_schema_safe_keys(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Mapping):
        return ()
    try:
        raw_keys = value.keys()
    except Exception:  # noqa: BLE001
        return ()
    return tuple(
        sorted(
            {
                key
                for key in raw_keys
                if isinstance(key, str)
                and key in _CURSOR_REQUEST_SCHEMA_SAFE_KEYS
            }
        )
    )


def _cursor_replay_rejection(
    stage: str,
    reason: str,
    *,
    item_index: Any = None,
    tool_index: Any = None,
    item: Any = None,
    tool: Any = None,
) -> _CursorReplayFreshDispatchReject:
    item_type = (
        _cursor_replay_safe_diagnostic_token(item.get("type"))
        if isinstance(item, Mapping)
        else None
    )
    tool_type = (
        _cursor_replay_safe_diagnostic_token(tool.get("type"))
        if isinstance(tool, Mapping)
        else None
    )
    return _CursorReplayFreshDispatchReject(
        stage=stage,
        reason=reason,
        item_index=_cursor_replay_bounded_diagnostic_index(item_index),
        tool_index=_cursor_replay_bounded_diagnostic_index(tool_index),
        item_type=item_type,
        tool_type=tool_type,
        item_keys=_cursor_replay_safe_diagnostic_keys(item),
        tool_keys=_cursor_replay_safe_diagnostic_keys(tool),
    )


def _cursor_replay_rejected(
    stage: str,
    reason: str,
    *,
    item_index: Any = None,
    tool_index: Any = None,
    item: Any = None,
    tool: Any = None,
) -> _CursorReplayValidationResult:
    return _CursorReplayValidationResult(
        value=None,
        rejection=_cursor_replay_rejection(
            stage,
            reason,
            item_index=item_index,
            tool_index=tool_index,
            item=item,
            tool=tool,
        ),
    )


def _cursor_replay_build_rejected(
    stage: str,
    reason: str,
    *,
    item_index: Any = None,
    tool_index: Any = None,
    item: Any = None,
    tool: Any = None,
) -> _CursorReplayFreshDispatchBuildResult:
    return _CursorReplayFreshDispatchBuildResult(
        body=None,
        rejection=_cursor_replay_rejection(
            stage,
            reason,
            item_index=item_index,
            tool_index=tool_index,
            item=item,
            tool=tool,
        ),
    )


def _cursor_replay_body_identity_fingerprint(body: Any) -> Optional[str]:
    if not isinstance(body, dict):
        return None
    try:
        encoded = json.dumps(
            body,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded).hexdigest()


def _cursor_replay_receipt_matches_body(
    receipt: Optional[_CursorReplayRequestReceipt],
    body: Any,
) -> bool:
    if receipt is None or not isinstance(body, dict):
        return False
    if receipt.body_ref is not body or receipt.body_id != id(body):
        return False
    fingerprint = _cursor_replay_body_identity_fingerprint(body)
    return fingerprint is not None and receipt.body_fingerprint == fingerprint


def _get_cursor_replay_request_receipt(
    body: Any,
) -> Optional[_CursorReplayRequestReceipt]:
    receipt = _CURSOR_REPLAY_REQUEST_RECEIPT.get()
    if not _cursor_replay_receipt_matches_body(receipt, body):
        return None
    return receipt


def _bind_cursor_replay_request_receipt(
    body: Any,
    *,
    history: Any,
    tools: Any,
    call_graph: Any,
) -> Optional[_CursorReplayRequestReceipt]:
    if not isinstance(body, dict):
        _CURSOR_REPLAY_REQUEST_RECEIPT.set(None)
        return None
    fingerprint = _cursor_replay_body_identity_fingerprint(body)
    if fingerprint is None:
        _CURSOR_REPLAY_REQUEST_RECEIPT.set(None)
        return None
    receipt = _CursorReplayRequestReceipt(
        body_ref=body,
        body_id=id(body),
        body_fingerprint=fingerprint,
        history=history,
        tools=tools,
        call_graph=call_graph,
        opaque_state_rejected=True,
    )
    _CURSOR_REPLAY_REQUEST_RECEIPT.set(receipt)
    return receipt


def _invalidate_cursor_replay_request_receipt(body: Any = None) -> None:
    receipt = _CURSOR_REPLAY_REQUEST_RECEIPT.get()
    if receipt is None:
        return
    if body is None or receipt.body_ref is body:
        _CURSOR_REPLAY_REQUEST_RECEIPT.set(None)


def _adopt_cursor_replay_request_receipt(
    source_body: Any,
    dest_body: Any,
) -> Optional[_CursorReplayRequestReceipt]:
    source_receipt = _get_cursor_replay_request_receipt(source_body)
    if source_receipt is None:
        return None
    return _bind_cursor_replay_request_receipt(
        dest_body,
        history=source_receipt.history,
        tools=source_receipt.tools,
        call_graph=source_receipt.call_graph,
    )


def _cursor_replay_fresh_dispatch_reject_for_replay_safety(
    replay_safety: Any,
) -> Optional[dict[str, Any]]:
    if getattr(replay_safety, "safe", False):
        return None
    classification = getattr(replay_safety, "classification", None)
    if classification not in {
        "previous_response_id",
        "id_only_reasoning_reference",
        "explicit_item_reference",
        "invalid_body_shape",
    }:
        classification = "replay_safety_rejected"
    return _CursorReplayFreshDispatchReject(
        stage="rebuilt_body_replay_unsafe",
        reason=classification,
    ).to_dict()


def _sanitize_cursor_proto_structure_for_telemetry(
    body: Any,
) -> Optional[dict[str, Any]]:
    """Copy only the bounded, value-free Cursor protobuf wire structure."""
    if not isinstance(body, dict):
        return None
    raw_fields = body.get("fields")
    if not isinstance(raw_fields, list):
        return None

    item_count = 0

    def _sanitize_fields(
        fields: Any,
        *,
        depth: int,
    ) -> Optional[list[dict[str, Any]]]:
        nonlocal item_count
        if not isinstance(fields, list) or depth > _CURSOR_PROTO_STRUCTURE_MAX_DEPTH:
            return None

        sanitized_fields: list[dict[str, Any]] = []
        for raw_field in fields:
            if (
                item_count >= _CURSOR_PROTO_STRUCTURE_MAX_ITEMS
                or not isinstance(raw_field, dict)
            ):
                return None
            field_number = raw_field.get("field_number")
            wire_type = raw_field.get("wire_type")
            payload_length = raw_field.get("payload_length")
            if (
                isinstance(field_number, bool)
                or not isinstance(field_number, int)
                or field_number <= 0
                or isinstance(wire_type, bool)
                or not isinstance(wire_type, int)
                or not 0 <= wire_type <= 7
                or isinstance(payload_length, bool)
                or not isinstance(payload_length, int)
                or payload_length < 0
            ):
                return None

            item_count += 1
            sanitized_field: dict[str, Any] = {
                "field_number": field_number,
                "wire_type": wire_type,
                "payload_length": payload_length,
            }
            nested_fields = raw_field.get("nested_fields")
            if nested_fields is not None:
                if depth >= _CURSOR_PROTO_STRUCTURE_MAX_DEPTH:
                    return None
                sanitized_nested_fields = _sanitize_fields(
                    nested_fields,
                    depth=depth + 1,
                )
                if sanitized_nested_fields is None:
                    return None
                sanitized_field["nested_fields"] = sanitized_nested_fields
            sanitized_fields.append(sanitized_field)
        return sanitized_fields

    sanitized_fields = _sanitize_fields(raw_fields, depth=0)
    if sanitized_fields is None:
        return None
    return {"fields": sanitized_fields}


def _cursor_replay_json_payload_bytes(value: Any) -> Optional[int]:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return len(encoded)


def _cursor_replay_entry_payload_bytes(
    *,
    messages: Any,
    tools: Any,
    pending_call_ids: Any,
    continuation_outcome: Any,
    owner_scope: Any,
) -> Optional[int]:
    return _cursor_replay_json_payload_bytes(
        {
            "messages": messages,
            "tools": tools,
            "pending_call_ids": pending_call_ids,
            "continuation_outcome": continuation_outcome,
            "owner_scope": owner_scope,
        }
    )


def _cursor_replay_registry_total_bytes() -> int:
    return _CURSOR_REPLAY_TOTAL_BYTES


def _cursor_replay_account_registry_bytes(delta: int) -> None:
    global _CURSOR_REPLAY_TOTAL_BYTES
    _CURSOR_REPLAY_TOTAL_BYTES = max(0, _CURSOR_REPLAY_TOTAL_BYTES + delta)


def _cursor_replay_forget_disposal_task(task: asyncio.Task[Any]) -> None:
    _CURSOR_REPLAY_DISPOSAL_TASKS.discard(task)


def _cursor_replay_track_disposal_task(task: asyncio.Task[Any]) -> None:
    _CURSOR_REPLAY_DISPOSAL_TASKS.add(task)
    task.add_done_callback(_cursor_replay_forget_disposal_task)


async def _aclose_cursor_retained_session(
    session: Any,
    *,
    timeout: float = _CURSOR_REPLAY_ACLOSE_TIMEOUT_SECONDS,
) -> None:
    if session is None:
        return
    aclose = getattr(session, "aclose", None)
    close = getattr(session, "close", None)
    closer = aclose if callable(aclose) else close
    if not callable(closer):
        return
    try:
        result = closer()
        if inspect.isawaitable(result):
            await asyncio.wait_for(result, timeout=max(0.0, timeout))
    except Exception:
        return


def _close_cursor_retained_session(state: Optional[dict[str, Any]]) -> None:
    if not isinstance(state, dict):
        return
    session = state.get("retained_session")
    state["retained_session"] = None
    if session is None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    aclose = getattr(session, "aclose", None)
    if loop is not None and not loop.is_closed() and callable(aclose):
        _cursor_replay_track_disposal_task(
            loop.create_task(_aclose_cursor_retained_session(session))
        )
        return
    close = getattr(session, "close", None)
    closer = close if callable(close) else aclose
    if not callable(closer):
        return
    try:
        result = closer()
        if inspect.isawaitable(result):
            result.close()
    except Exception:
        return


def _cancel_cursor_replay_expiry(state: Optional[dict[str, Any]]) -> None:
    if not isinstance(state, dict):
        return
    handle = state.get("expiry_handle")
    state["expiry_handle"] = None
    cancel = getattr(handle, "cancel", None)
    if callable(cancel):
        cancel()


def _unregister_cursor_replay_state(
    state: Optional[dict[str, Any]],
) -> None:
    if not isinstance(state, dict):
        return
    payload_bytes = state.get("payload_bytes")
    if isinstance(payload_bytes, int) and payload_bytes > 0:
        _cursor_replay_account_registry_bytes(-payload_bytes)
        state["payload_bytes"] = 0


def _dispose_cursor_replay_state(
    state: Optional[dict[str, Any]],
    *,
    close_retained_session: bool = True,
) -> None:
    _cancel_cursor_replay_expiry(state)
    _unregister_cursor_replay_state(state)
    if close_retained_session:
        _close_cursor_retained_session(state)


def _expire_cursor_replay_state(
    response_id: str,
    expected_state: dict[str, Any],
) -> None:
    current = _CURSOR_REPLAY_REGISTRY.get(response_id)
    if current is not expected_state:
        return
    _CURSOR_REPLAY_REGISTRY.pop(response_id, None)
    expected_state["expiry_handle"] = None
    _unregister_cursor_replay_state(expected_state)
    _close_cursor_retained_session(expected_state)


def _schedule_cursor_replay_expiry(
    response_id: str,
    state: dict[str, Any],
) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    delay = max(0.0, float(state["expires_at"]) - time.monotonic())
    state["expiry_handle"] = loop.call_later(
        delay,
        _expire_cursor_replay_state,
        response_id,
        state,
    )


def _prune_cursor_replay_registry(now: Optional[float] = None) -> None:
    current = time.monotonic() if now is None else now
    expired = [
        response_id
        for response_id, state in _CURSOR_REPLAY_REGISTRY.items()
        if float(state["expires_at"]) <= current
    ]
    for response_id in expired:
        state = _CURSOR_REPLAY_REGISTRY.pop(response_id, None)
        _dispose_cursor_replay_state(state)


def _cursor_replay_reject_uncommitted_session(
    *,
    retained_session: Any,
    previous: Optional[dict[str, Any]],
) -> None:
    if retained_session is None:
        return
    if (
        isinstance(previous, dict)
        and previous.get("retained_session") is retained_session
    ):
        return
    _close_cursor_retained_session({"retained_session": retained_session})


def _cursor_replay_restore_previous_entry(
    *,
    response_id: str,
    state: dict[str, Any],
    previous: Optional[dict[str, Any]],
    accounted_delta: int,
) -> None:
    if _CURSOR_REPLAY_REGISTRY.get(response_id) is not state:
        return
    if previous is not None:
        _CURSOR_REPLAY_REGISTRY[response_id] = previous
    else:
        _CURSOR_REPLAY_REGISTRY.pop(response_id, None)
    _cursor_replay_account_registry_bytes(-accounted_delta)
    _cancel_cursor_replay_expiry(state)


def _cursor_replay_evict_until_within_bounds(response_id: str) -> bool:
    while (
        len(_CURSOR_REPLAY_REGISTRY) > _CURSOR_REPLAY_MAX_SIZE
        or _CURSOR_REPLAY_TOTAL_BYTES > _CURSOR_REPLAY_MAX_TOTAL_BYTES
    ):
        if not _CURSOR_REPLAY_REGISTRY:
            return True
        evicted_id, evicted_state = next(iter(_CURSOR_REPLAY_REGISTRY.items()))
        if evicted_id == response_id:
            return False
        _CURSOR_REPLAY_REGISTRY.pop(evicted_id, None)
        _dispose_cursor_replay_state(evicted_state)
    return True


def _store_cursor_replay_state(
    response_id: str,
    *,
    messages: list[dict[str, Any]],
    tools: list[Any],
    retained_session: Any = None,
    owner_scope: Optional[tuple[str, str]] = None,
    pending_call_ids: Optional[list[str]] = None,
    continuation_outcome: Optional[str] = None,
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectError

    now = time.monotonic()
    _prune_cursor_replay_registry(now)
    copied_messages = copy.deepcopy(messages)
    copied_tools = copy.deepcopy(tools)
    copied_pending_call_ids = list(pending_call_ids or [])
    payload_bytes = _cursor_replay_entry_payload_bytes(
        messages=copied_messages,
        tools=copied_tools,
        pending_call_ids=copied_pending_call_ids,
        continuation_outcome=continuation_outcome,
        owner_scope=owner_scope,
    )
    previous = _CURSOR_REPLAY_REGISTRY.get(response_id)
    if (
        payload_bytes is None
        or payload_bytes > _CURSOR_REPLAY_MAX_ENTRY_BYTES
        or payload_bytes > _CURSOR_REPLAY_MAX_TOTAL_BYTES
    ):
        _cursor_replay_reject_uncommitted_session(
            retained_session=retained_session,
            previous=previous if isinstance(previous, dict) else None,
        )
        exc = CursorConnectError(
            "Cursor Agent continuation state exceeds the per-entry replay bound.",
            status_code=409,
        )
        setattr(
            exc,
            _CURSOR_REPLAY_STATE_BOUND_EXCEEDED_MARKER,
            True,
        )
        setattr(
            exc,
            _CURSOR_REPLAY_STATE_FIELD,
            {
                "messages": copied_messages,
                "tools": copied_tools,
                "continuation_outcome": continuation_outcome,
            },
        )
        raise exc
    previous_bytes = (
        int(previous.get("payload_bytes") or 0)
        if isinstance(previous, dict)
        else 0
    )
    accounted_delta = payload_bytes - previous_bytes
    state = {
        "expires_at": now + _CURSOR_REPLAY_TTL_SECONDS,
        "expiry_handle": None,
        "messages": copied_messages,
        "tools": copied_tools,
        "retained_session": retained_session,
        "owner_scope": owner_scope,
        "pending_call_ids": copied_pending_call_ids,
        "continuation_outcome": continuation_outcome,
        "payload_bytes": payload_bytes,
    }
    inserted = False
    accounted = False
    try:
        _CURSOR_REPLAY_REGISTRY[response_id] = state
        inserted = True
        _cursor_replay_account_registry_bytes(accounted_delta)
        accounted = True
        _schedule_cursor_replay_expiry(response_id, state)
        _CURSOR_REPLAY_REGISTRY.move_to_end(response_id)
        if not _cursor_replay_evict_until_within_bounds(response_id):
            _cursor_replay_restore_previous_entry(
                response_id=response_id,
                state=state,
                previous=previous,
                accounted_delta=accounted_delta,
            )
            _cursor_replay_reject_uncommitted_session(
                retained_session=retained_session,
                previous=previous if isinstance(previous, dict) else None,
            )
            exc = CursorConnectError(
                "Cursor Agent continuation registry is at capacity.",
                status_code=409,
            )
            raise exc
    except CursorConnectError:
        raise
    except Exception:
        if inserted and _CURSOR_REPLAY_REGISTRY.get(response_id) is state:
            if accounted:
                _cursor_replay_restore_previous_entry(
                    response_id=response_id,
                    state=state,
                    previous=previous,
                    accounted_delta=accounted_delta,
                )
            elif previous is not None:
                _CURSOR_REPLAY_REGISTRY[response_id] = previous
            else:
                _CURSOR_REPLAY_REGISTRY.pop(response_id, None)
            _cancel_cursor_replay_expiry(state)
        raise
    if previous is not None:
        previous["payload_bytes"] = 0
        _dispose_cursor_replay_state(previous)


def _record_cursor_replay_outcome(
    response_id: str,
    state: dict[str, Any],
    outcome: str,
) -> None:
    # Reuse the registry's existing lifetime/count bounds without retaining the
    # socket. An unavailable claimed or consumed generation is not replay loss.
    _store_cursor_replay_state(
        response_id,
        messages=state["messages"],
        tools=state["tools"],
        owner_scope=state.get("owner_scope"),
        pending_call_ids=state.get("pending_call_ids"),
        continuation_outcome=outcome,
    )


def _reject_cursor_replay_outcome(state: dict[str, Any]) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectError

    if state.get("continuation_outcome") is not None:
        raise CursorConnectError(
            "Cursor Agent continuation generation is already claimed or consumed.",
            status_code=409,
        )


def _peek_cursor_replay_state(response_id: str) -> dict[str, Any]:
    from litellm.llms.cursor_agent.connect import CursorConnectError

    now = time.monotonic()
    state = _CURSOR_REPLAY_REGISTRY.get(response_id)
    if state is None:
        _prune_cursor_replay_registry(now)
        raise CursorConnectError(
            "Cursor Agent continuation state is missing for previous_response_id.",
            status_code=409,
        )
    if float(state["expires_at"]) <= now:
        _CURSOR_REPLAY_REGISTRY.pop(response_id, None)
        _dispose_cursor_replay_state(state)
        _prune_cursor_replay_registry(now)
        raise CursorConnectError(
            "Cursor Agent continuation state expired for previous_response_id.",
            status_code=409,
        )
    _prune_cursor_replay_registry(now)
    _CURSOR_REPLAY_REGISTRY.move_to_end(response_id)
    _reject_cursor_replay_outcome(state)
    return state


def _consume_cursor_replay_state(
    response_id: str,
    *,
    expected_state: Optional[dict[str, Any]] = None,
    close_retained_session: bool = True,
) -> None:
    current = _CURSOR_REPLAY_REGISTRY.get(response_id)
    if expected_state is not None and current is not expected_state:
        return
    state = _CURSOR_REPLAY_REGISTRY.pop(response_id, None)
    _dispose_cursor_replay_state(
        state,
        close_retained_session=close_retained_session,
    )


def _take_cursor_replay_state(response_id: str) -> dict[str, Any]:
    state = _peek_cursor_replay_state(response_id)
    _consume_cursor_replay_state(response_id, expected_state=state)
    return state


def _cursor_replay_state_snapshot(
    state: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    if not isinstance(state, dict):
        return None
    try:
        return {
            "messages": copy.deepcopy(state.get("messages")),
            "tools": copy.deepcopy(state.get("tools")),
            "retained_session": state.get("retained_session"),
            "continuation_outcome": state.get("continuation_outcome"),
        }
    except Exception:  # noqa: BLE001
        return None


_CURSOR_CONTINUATION_MARKER_PRODUCERS = frozenset(
    {
        "tool_output_without_retained_session",
        "tool_output_without_continuation_identity",
    }
)


def _cursor_has_continuation_identity(
    *,
    previous_response_id: Optional[str] = None,
    replay_state: Optional[dict[str, Any]] = None,
) -> bool:
    """True when this request is a Cursor tool-output continuation, not a fresh turn."""

    if isinstance(previous_response_id, str) and previous_response_id.strip():
        return True
    return isinstance(replay_state, dict)


def _cursor_continuation_unavailable_origin(
    *,
    previous_response_id: Optional[str] = None,
    replay_state: Optional[dict[str, Any]] = None,
) -> dict[str, bool | str]:
    """Boolean origin of the continuation-failure marker. No session ids."""

    has_replay_state = isinstance(replay_state, dict)
    retained_session = (
        replay_state.get("retained_session") if has_replay_state else None
    )
    has_previous = bool(
        isinstance(previous_response_id, str) and previous_response_id.strip()
    )
    producer = (
        "tool_output_without_retained_session"
        if has_previous or has_replay_state
        else "tool_output_without_continuation_identity"
    )
    return {
        "producer": producer,
        "has_previous_response_id": has_previous,
        "has_replay_state": has_replay_state,
        "retained_session_present": retained_session is not None,
        "registry_consumed": bool(previous_response_id and has_replay_state),
    }


def _maybe_raise_cursor_tool_output_without_retained_session(
    *,
    cursor_tool_outputs: list[tuple[str, str]],
    previous_response_id: Optional[str] = None,
    replay_state: Optional[dict[str, Any]] = None,
    retained_session: Any = None,
) -> None:
    """Fail closed only for a real continuation whose retained session is missing.

    Live leftover CURSOR-047 raised this 409 for Ohmypi tool-output turns that
    had no ``previous_response_id`` and no replay state. Those are not Cursor
    retained-session continuations; marking them ineligible blocked the alias
    before a fresh Connect Run. Keep the 409 when continuation identity exists
    and the live session is gone.
    """

    if not cursor_tool_outputs or retained_session is not None:
        return
    if not _cursor_has_continuation_identity(
        previous_response_id=previous_response_id,
        replay_state=replay_state,
    ):
        origin = _cursor_continuation_unavailable_origin(
            previous_response_id=previous_response_id,
            replay_state=replay_state,
        )
        _log_cursor_continuation_marker_origin(origin)
        return
    _raise_cursor_session_continuation_unavailable(
        previous_response_id=previous_response_id,
        replay_state=replay_state,
    )


def _log_cursor_continuation_marker_origin(
    origin: Mapping[str, Any],
) -> None:
    producer = str(origin.get("producer") or "")
    if producer not in _CURSOR_CONTINUATION_MARKER_PRODUCERS:
        producer = "unknown"
    # Identity-less Ohmypi tool-output turns are not a 409. That origin is
    # healthy-route noise unless AAWM_ALIAS_ROUTE_LOG_HEALTHY=1. Missing
    # retained-session continuations still warn: those raise 409.
    if (
        producer == "tool_output_without_continuation_identity"
        and not _aawm_alias_route_healthy_json_enabled()
    ):
        return
    verbose_aawm_route_logger.warning(
        "cursor_continuation_marker_origin producer=%s "
        "has_previous_response_id=%s has_replay_state=%s "
        "retained_session_present=%s registry_consumed=%s",
        producer,
        "true" if origin.get("has_previous_response_id") else "false",
        "true" if origin.get("has_replay_state") else "false",
        "true" if origin.get("retained_session_present") else "false",
        "true" if origin.get("registry_consumed") else "false",
    )


def _raise_cursor_session_continuation_unavailable(
    *,
    previous_response_id: Optional[str] = None,
    replay_state: Optional[dict[str, Any]] = None,
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectError

    origin = _cursor_continuation_unavailable_origin(
        previous_response_id=previous_response_id,
        replay_state=replay_state,
    )
    _log_cursor_continuation_marker_origin(origin)
    exc = CursorConnectError(
        "Cursor Agent tool-output continuation cannot resume because its "
        "live retained session is unavailable.",
        status_code=409,
    )
    replay_snapshot = _cursor_replay_state_snapshot(replay_state)
    if replay_snapshot is not None:
        setattr(exc, _CURSOR_REPLAY_STATE_FIELD, replay_snapshot)
    if previous_response_id and replay_state is not None:
        _consume_cursor_replay_state(
            previous_response_id,
            expected_state=replay_state,
        )
    setattr(exc, _CURSOR_SESSION_CONTINUATION_FAILURE_MARKER, True)
    setattr(exc, "_cursor_continuation_marker_origin", dict(origin))
    raise exc


def _cursor_replay_failure_is_transient(
    exc: BaseException,
    *,
    transport_failure: bool = False,
) -> bool:
    raw_status = getattr(exc, "status_code", None)
    try:
        status_code = int(raw_status) if raw_status is not None else None
    except (TypeError, ValueError):
        status_code = None
    if status_code in _CURSOR_REPLAY_PRESERVED_STATUS_CODES:
        return True
    return transport_failure and status_code is None


def _mark_cursor_retained_transport_failure(
    exc: Exception,
    *,
    session: Any,
    replay_state: dict[str, Any],
    full_history: bool,
) -> None:
    from h2.exceptions import H2Error
    from httpx import TransportError

    from litellm.llms.cursor_agent.connect import (
        CursorConnectError,
        CursorConnectProtocolError,
    )

    is_transport_loss = (
        isinstance(exc, (OSError, TransportError, H2Error))
        or (
            isinstance(exc, CursorConnectError)
            and not isinstance(exc, CursorConnectProtocolError)
            and (
                getattr(exc, "status_code", None) in {408, 500, 502, 503, 504, 529}
                or str(exc)
                == "Cursor Agent retained continuation session is closed."
            )
        )
    )
    if not is_transport_loss:
        return
    evidence = getattr(session, "continuation_evidence", None)
    evidence = evidence if isinstance(evidence, Mapping) else {}
    setattr(
        exc,
        _CURSOR_CONTINUATION_EVIDENCE_FIELD,
        {
            "continuation_invoked": True,
            "result_bytes_written": (
                evidence.get("result_bytes_written")
                if isinstance(evidence.get("result_bytes_written"), bool)
                else None
            ),
            "provider_progress_observed": (
                evidence.get("provider_progress_observed")
                if isinstance(evidence.get("provider_progress_observed"), bool)
                else None
            ),
        },
    )
    if not full_history:
        snapshot = _cursor_replay_state_snapshot(replay_state)
        if snapshot is None:
            return
        snapshot["retained_session"] = None
        snapshot["continuation_outcome"] = None
        setattr(exc, _CURSOR_REPLAY_STATE_FIELD, snapshot)
    setattr(exc, _CURSOR_RETAINED_TRANSPORT_FAILURE_MARKER, True)


def _clear_cursor_replay_registry() -> None:
    global _CURSOR_REPLAY_TOTAL_BYTES
    global _CURSOR_REPLAY_SHUTDOWN_STARTED
    global _CURSOR_REPLAY_VALIDATION_RUN_COUNT
    global _CURSOR_REPLAY_RECEIPT_REUSE_COUNT
    states = list(_CURSOR_REPLAY_REGISTRY.values())
    _CURSOR_REPLAY_REGISTRY.clear()
    _CURSOR_REPLAY_TOTAL_BYTES = 0
    _CURSOR_REPLAY_SHUTDOWN_STARTED = False
    _CURSOR_REPLAY_VALIDATION_RUN_COUNT = 0
    _CURSOR_REPLAY_RECEIPT_REUSE_COUNT = 0
    _CURSOR_REPLAY_REQUEST_RECEIPT.set(None)
    for state in states:
        state["payload_bytes"] = 0
        _dispose_cursor_replay_state(state)


async def aclose_cursor_replay_registry(
    *,
    timeout: float = _CURSOR_REPLAY_SHUTDOWN_TIMEOUT_SECONDS,
) -> None:
    """Dispose remaining replay sessions during process teardown."""
    global _CURSOR_REPLAY_SHUTDOWN_STARTED
    global _CURSOR_REPLAY_TOTAL_BYTES
    if _CURSOR_REPLAY_SHUTDOWN_STARTED:
        return
    _CURSOR_REPLAY_SHUTDOWN_STARTED = True
    sessions: list[Any] = []
    states = list(_CURSOR_REPLAY_REGISTRY.values())
    _CURSOR_REPLAY_REGISTRY.clear()
    _CURSOR_REPLAY_TOTAL_BYTES = 0
    for state in states:
        _cancel_cursor_replay_expiry(state)
        state["payload_bytes"] = 0
        session = state.get("retained_session") if isinstance(state, dict) else None
        if isinstance(state, dict):
            state["retained_session"] = None
        if session is not None:
            sessions.append(session)
    pending = list(_CURSOR_REPLAY_DISPOSAL_TASKS)
    _CURSOR_REPLAY_DISPOSAL_TASKS.clear()
    close_timeout = max(0.0, timeout)
    try:
        if sessions:
            await asyncio.wait_for(
                asyncio.gather(
                    *[
                        _aclose_cursor_retained_session(
                            session,
                            timeout=close_timeout,
                        )
                        for session in sessions
                    ],
                    return_exceptions=True,
                ),
                timeout=close_timeout,
            )
        if pending:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True),
                timeout=close_timeout,
            )
    except Exception:
        return


async def _await_cursor_replay_disposal_tasks() -> None:
    pending = list(_CURSOR_REPLAY_DISPOSAL_TASKS)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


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


if TYPE_CHECKING:
    import httpx
    import litellm as litellm
    from fastapi.responses import Response, StreamingResponse
    from starlette.requests import Request

    from litellm.llms.alibaba_token_plan.adapters import (
        adapter as _alibaba_token_plan_adapters,
    )
    from litellm.llms.kimi_code.adapters import adapter as _kimi_code_adapters
    from litellm.llms.zai_coding_plan.adapters import (
        adapter as _zai_coding_plan_adapters,
    )
    from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

    from ..aawm_alias_routing import adapter_config as _aawm_adapter_config
    from ..aawm_alias_routing import adapter_driver as _aawm_adapter_driver
    from ..aawm_alias_routing import streaming as _aawm_alias_streaming
    from ..aawm_alias_routing.types import Payload

    _anthropic_opencode_zen_normalization: Any

    # Host-global classes / helpers (bound via install())
    class BaseOpenAIPassThroughHandler:
        @staticmethod
        def _assemble_headers(**kwargs: Any) -> dict[str, Any]: ...
        @staticmethod
        def _assemble_xai_oauth_headers(**kwargs: Any) -> dict[str, Any]: ...
        @staticmethod
        def _normalize_endpoint_for_target(**kwargs: Any) -> str: ...
        @staticmethod
        def _join_url_paths(*args: Any) -> Any: ...
        @staticmethod
        async def _prepare_openai_grok_native_oauth_context(**kwargs: Any) -> Any: ...
        @staticmethod
        async def _prepare_openai_oa_xai_context(**kwargs: Any) -> Any: ...

    class HttpPassThroughEndpointHelpers:
        @staticmethod
        def validate_outgoing_egress(**kwargs: Any) -> None: ...

    class ProxyException(Exception):
        message: str
        def __init__(self, *, message: str, type: str, param: str, code: int) -> None: ...

    async def pass_through_request(**kwargs: Any) -> Response: ...

    # Host-global constants
    _AAWM_ALIAS_CANDIDATE_RETRYABLE_UPSTREAM_STATUS_CODES: list[int]
    _AAWM_ALIAS_CANDIDATE_RETRYABLE_UPSTREAM_STATUS_CODES_DEFAULT: list[int]
    _AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES: int
    _AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS: int
    _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER: str
    _CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER: str
    _CODEX_AUTO_AGENT_COHERE_PROVIDER: str
    _CODEX_AUTO_AGENT_NOUS_PROVIDER: str
    _CODEX_AUTO_AGENT_NVIDIA_PROVIDER: str
    _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER: str
    _CODEX_AUTO_AGENT_OPENCODE_PROVIDER: str
    _CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER: str
    _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER: str
    _CODEX_AUTO_AGENT_XAI_PROVIDER: str

    # Host-global functions
    def _adapt_codex_custom_tools_to_functions_from_request_body(body: Any) -> tuple[Any, Any]: ...
    def _adapt_codex_namespace_tools_to_functions_from_request_body(body: Any) -> tuple[Any, Any]: ...
    def _add_route_family_logging_metadata(body: Any, family: str) -> Any: ...
    def _annotate_request_scope_for_adapted_access_log(request: Request, url: Any) -> None: ...
    def _apply_codex_tool_description_patches_to_request_body(body: Any) -> tuple[Any, Any]: ...
    def _apply_openrouter_completion_message_sanitization(**kwargs: Any) -> tuple[Any, Any, Any]: ...
    def _build_adapted_route_rollup_kwargs(metadata: Any) -> dict[str, Any]: ...
    def _build_langfuse_span_descriptor(**kwargs: Any) -> Any: ...
    def _build_malformed_tool_call_intake_context(*args: Any, **kwargs: Any) -> Any: ...
    def _build_openrouter_default_headers() -> dict[str, str]: ...
    def _build_responses_response_from_adapter_response(
        response_obj: Any,
        *,
        request_body: Any = None,
    ) -> Response: ...
    def _codex_nvidia_completion_adapter_response(**kwargs: Any) -> Response: ...
    def _codex_native_openai_candidate_unavailable_detail(
        exc: Any,
        **kwargs: Any,
    ) -> Optional[str]: ...
    async def _collect_responses_response_from_stream(response: Any, **kwargs: Any) -> dict[str, Any]: ...
    def _decode_http_response_body(body: Any) -> str: ...
    async def _dispatch_auto_agent_alias_candidate_request(**kwargs: Any) -> Response: ...
    def _set_alias_candidate_dispatch_active(request: Request, active: bool) -> None: ...
    def _drop_tool_choice_without_tools_from_request_body(body: Any) -> tuple[Any, Any]: ...
    def _drop_unsupported_codex_hosted_tools_from_request_body(body: Any) -> tuple[Any, Any]: ...
    def _drop_unsupported_codex_input_items_from_request_body(body: Any) -> tuple[Any, Any]: ...
    def _drop_unsupported_codex_request_params_from_request_body(body: Any) -> tuple[Any, Any]: ...
    def _emit_adapted_route_access_log(**kwargs: Any) -> None: ...
    def _get_anthropic_opencode_zen_normalization_runtime() -> Any: ...
    def _get_opencode_zen_target_base() -> str: ...
    def _get_opencode_go_target_base() -> str: ...
    def _get_openrouter_api_key() -> Optional[str]: ...
    def _get_openrouter_completion_adapter_upstream_model(model: str) -> Optional[str]: ...
    def _get_openrouter_target_base() -> str: ...
    def _get_proxy_shared_aiohttp_session() -> Optional[Any]: ...
    def _grok_native_candidate_unavailable_detail(exc: Exception) -> Optional[str]: ...
    def _is_codex_auto_agent_empty_success_responses_body(body: Any) -> bool: ...
    def _is_codex_auto_agent_malformed_tool_call_text_output(body: Any) -> bool: ...
    def _is_failed_responses_body(body: Any) -> bool: ...
    def _is_responses_shaped_body(body: Any, **kwargs: Any) -> bool: ...
    def _responses_body_is_unsuccessful(body: Any, **kwargs: Any) -> bool: ...
    def _join_opencode_zen_passthrough_url(base_target_url: str, endpoint: str) -> str: ...
    async def _load_opencode_zen_api_key_for_candidate(**kwargs: Any) -> str: ...
    def _merge_litellm_metadata(body: Any, **kwargs: Any) -> Any: ...
    def _opencode_zen_candidate_unavailable_detail(exc: Exception) -> Optional[str]: ...
    async def _perform_openrouter_adapter_pass_through_request(**kwargs: Any) -> Any: ...
    async def _perform_openrouter_completion_adapter_operation(**kwargs: Any) -> Any: ...
    def _classify_codex_auto_agent_retryable_exhaustion(exc: Any) -> Optional[str]: ...
    def _extract_adapter_upstream_headers(exc: Any) -> dict[str, Any]: ...
    def _parse_retry_after_seconds_from_headers(headers: dict[str, Any]) -> Optional[float]: ...
    def _raise_codex_auto_agent_empty_success_response(**kwargs: Any) -> Any: ...
    def _raise_codex_auto_agent_failed_responses_payload(**kwargs: Any) -> Any: ...
    def _raise_codex_auto_agent_invalid_responses_shape(**kwargs: Any) -> Any: ...
    def _raise_codex_auto_agent_malformed_tool_call_text_payload(**kwargs: Any) -> Any: ...
    def _raise_codex_native_openai_auto_agent_candidate_unavailable(
        exc: Exception,
        **kwargs: Any,
    ) -> Any: ...
    def _raise_grok_native_auto_agent_candidate_unavailable(exc: Exception) -> Any: ...
    def _raise_opencode_zen_auto_agent_candidate_unavailable(exc: Exception) -> Any: ...
    def _raise_xai_oauth_auto_agent_candidate_unavailable(exc: Exception) -> Any: ...
    def _record_adapted_completed_route_rollup_after_stream(response: Any, rollup: Any, **kwargs: Any) -> Any: ...
    def _record_adapted_completed_route_rollup_turn(rollup: Any, **kwargs: Any) -> None: ...
    def _record_opencode_go_provider_rejection_evidence(
        request: Any, evidence: dict[str, Any]
    ) -> dict[str, Any]: ...
    def _restore_adapted_custom_tool_calls_in_response_body(
        response_body: dict[str, Any],
        *,
        request_body: Any = None,
        adapter_model: str = "",
    ) -> tuple: ...
    def _restore_adapted_namespace_tool_calls_in_response_body(
        response_body: dict[str, Any],
        *,
        request_body: Any = None,
        adapter_model: str = "",
    ) -> tuple: ...
    def _responses_sse_from_iterator(iterator: Any, **kwargs: Any) -> Any: ...
    def _responses_sse_from_repaired_response_body(
        response_body: dict[str, Any],
        *,
        request_body: Any = None,
    ) -> Any: ...
    def _serialize_responses_adapter_response(response_obj: Any) -> str: ...
    def _responses_body_for_fake_stream(responses_api_response: Any) -> dict[str, Any]: ...
    async def _validate_codex_auto_agent_responses_payload(response: Any, **kwargs: Any) -> Any: ...
    def _xai_oauth_candidate_unavailable_detail(exc: Exception) -> Optional[str]: ...
    def _build_opencode_go_provider_rejection_evidence(**kwargs: Any) -> dict[str, Any]: ...


# ── Host-global function names (bound via install()) ────────────────

_HOST_FUNCTION_NAMES = (
    # Top-level candidate dispatcher
    "_perform_codex_auto_agent_alias_candidate_request",
    # Provider-specific candidate requests
    "_perform_codex_auto_agent_native_openai_request",
    "_muse_code_alias_tool_activity_stream",
    "_perform_codex_auto_agent_muse_code_responses_request",
    "_perform_codex_auto_agent_grok_native_responses_request",
    "_perform_codex_auto_agent_oa_xai_responses_request",
    "_maybe_wrap_xai_passthrough_responses_stream",
    "_bind_xai_responses_wire_stream",
    "_bind_responses_wire_stream",
    "_abort_xai_responses_prefetch",
    "_bind_responses_stream_timeout_terminalizer",
    "_validate_codex_auto_agent_openrouter_responses_stream",
    "_perform_codex_auto_agent_openrouter_responses_request",
    "_perform_codex_auto_agent_openrouter_completion_request",
    # Kimi
    "_prepare_codex_kimi_chat_completions_adapter_route",
    "_perform_codex_kimi_chat_completions_adapter_call",
    "_handle_codex_kimi_chat_completions_adapter_route",
    # Alibaba
    "_prepare_codex_alibaba_token_plan_adapter_route",
    "_run_codex_alibaba_ciphertext_generations",
    "_perform_codex_alibaba_token_plan_adapter_call",
    "_handle_codex_alibaba_token_plan_adapter_route",
    # Z.AI Coding Plan
    "_prepare_codex_zai_coding_plan_adapter_route",
    "_mark_zai_coding_plan_provider_response",
    "_perform_codex_zai_coding_plan_adapter_call",
    "_handle_codex_zai_coding_plan_adapter_route",
    # OpenCode
    "_handle_codex_opencode_zen_adapter_route",
    "_handle_codex_opencode_go_adapter_route",
    "_stream_opencode_go_chat_completions_response",
    "_prepare_opencode_go_preflight_egress",
    "_build_opencode_go_egress_headers",
    "_build_opencode_go_egress_plan",
    "_emit_opencode_go_plan_access_log",
    "_opencode_go_completion_call_kwargs",
    "_build_opencode_go_provider_rejection_evidence",
    "_record_opencode_go_provider_rejection_evidence",
    "_raise_opencode_go_alias_candidate_upstream_timeout",
    "_build_nous_candidate_preflight_diagnostic",
    "_emit_nous_candidate_preflight_diagnostic",
    "_nous_catalog_capability_info",
    "_nous_alias_probe_unsupported_capabilities",
    "_raise_nous_alias_probe_contract_incompatible",
    "_raise_nous_direct_dispatch_unsupported",
    "_handle_codex_nous_chat_completions_adapter_route",
    "_consume_opencode_zen_tools_mode_header",
    "_build_opencode_zen_completion_call_kwargs",
    "_perform_opencode_zen_completion_call",
    "_build_opencode_zen_streaming_iterator",
    "_return_opencode_zen_alias_stream_after_first_event",
    "_build_opencode_zen_direct_stream_response",
    "_prepare_opencode_zen_direct_observability_metadata",
    "_prepare_opencode_zen_known_free_logging",
    "_opencode_zen_callback_headers",
    # D1-574 OpenCode direct 429
    "_maybe_raise_opencode_zen_direct_rate_limit",
    "_opencode_zen_direct_stream_terminal_error",
    "_record_opencode_zen_direct_stream_failure_rollup",
    "_terminalize_opencode_zen_direct_sse",
    "_opencode_zen_alias_stream_error",
    "_OPENCODE_ZEN_DIRECT_PEEK_MAX_BYTES",
    # CFG-004 encrypted reasoning detection
    "_is_fernet_encrypted_token",
    "_responses_output_contains_encrypted_reasoning_arguments",
    "_FERNET_TOKEN_PREFIX",
    "_FERNET_MIN_TOKEN_LENGTH",
    "_ALIBABA_ENCRYPTED_REASONING_MAX_RETRIES",
)

_COHERE_FUNCTION_NAMES = (
    "_build_codex_cohere_adapter_request_body",
    "_strip_strict_from_cohere_completion_tools",
    "_prepare_codex_cohere_chat_completions_adapter_route",
    "_perform_codex_cohere_chat_completions_adapter_call",
    "_handle_codex_cohere_chat_completions_adapter_route",
)

_NVIDIA_FUNCTION_NAMES = (
    "_build_codex_nvidia_adapter_request_body",
    "_prepare_codex_nvidia_completion_adapter_route",
    "_perform_codex_nvidia_completion_adapter_call",
    "_handle_codex_nvidia_completion_adapter_route",
    "_codex_nvidia_completion_adapter_response",
    "_responses_body_for_fake_stream",
)


def install(
    host_globals: dict[str, Any],
    *,
    publish_to_module: bool = False,
) -> None:
    """Rebind moved functions to host_globals for live lookup.

    Each named function's __globals__ is replaced with the host module's
    live namespace dict, preserving monkeypatch compatibility. Production
    installation may also publish the rebound object to this module; secondary
    hosts receive isolated rebound copies without replacing the canonical
    production facade.
    """
    _mod = globals()
    host_globals.setdefault("asyncio", asyncio)
    host_globals.setdefault("_emit_aawm_terminal_error", _emit_aawm_terminal_error)
    host_globals.setdefault(
        "stamp_pc16_server_validation_marker",
        stamp_pc16_server_validation_marker,
    )
    host_globals.setdefault(
        "place_pc16_reduced_server_context",
        place_pc16_reduced_server_context,
    )
    host_globals.setdefault(
        "stamp_grok_native_pc16_validation",
        stamp_grok_native_pc16_validation,
    )
    host_globals.setdefault(
        "_cohere_proxy_server_request",
        _cohere_proxy_server_request,
    )
    host_globals.setdefault(
        "_headers_without_pc16_validation",
        _headers_without_pc16_validation,
    )
    host_globals.setdefault(
        "_completion_adapter_proxy_server_request",
        _completion_adapter_proxy_server_request,
    )
    for _name in (
        "_perform_codex_auto_agent_cursor_agent_request",
        "_refine_codex_collaboration_wait_timeout_schema",
        "_raise_cursor_agent_alias_error",
        "_raise_codex_auto_agent_missing_credential_preflight",
        "_load_codex_auto_agent_opencode_zen_api_key",
        "raise_opencode_go_preflight",
        "classify_opencode_go_credential_preflight_reason",
        "_raise_codex_alibaba_auto_review_validation_error",
        "_validate_codex_alibaba_auto_review_completion_or_raise",
        "_validate_codex_alibaba_auto_review_response_body_or_raise",
        "_begin_alibaba_ciphertext_subattempt",
        "_finish_alibaba_ciphertext_subattempt",
        "_alibaba_ciphertext_repair_prohibited",
        "_mark_alibaba_downstream_response_committed",
        "_note_alibaba_ciphertext_repair_blocked",
        "_alibaba_adapter_response_request_body",
    ):
        host_globals.setdefault(_name, _mod[_name])
    from litellm.llms.alibaba_token_plan.adapters import (
        adapter as _alibaba_token_plan_adapters,
    )

    host_globals.setdefault(
        "_alibaba_token_plan_adapters",
        _alibaba_token_plan_adapters,
    )

    for _name in _HOST_FUNCTION_NAMES:
        _obj = _mod[_name]
        if not isinstance(_obj, FunctionType):
            host_globals[_name] = _obj
            continue
        _rebound = FunctionType(
            _obj.__code__,
            host_globals,
            _obj.__name__,
            _obj.__defaults__,
            _obj.__closure__,
        )
        _rebound.__kwdefaults__ = _obj.__kwdefaults__
        _rebound.__annotations__ = _obj.__annotations__
        _rebound.__doc__ = _obj.__doc__
        _rebound.__module__ = _obj.__module__
        _rebound.__qualname__ = _obj.__qualname__
        if _obj.__dict__:
            _rebound.__dict__.update(_obj.__dict__)
        if publish_to_module:
            _mod[_name] = _rebound
        host_globals[_name] = _rebound

    for _name in (*_COHERE_FUNCTION_NAMES, *_NVIDIA_FUNCTION_NAMES):
        _obj = _mod.get(_name)
        if not isinstance(_obj, FunctionType):
            continue
        _rebound = FunctionType(
            _obj.__code__,
            host_globals,
            _obj.__name__,
            _obj.__defaults__,
            _obj.__closure__,
        )
        _rebound.__kwdefaults__ = _obj.__kwdefaults__
        _rebound.__annotations__ = _obj.__annotations__
        _rebound.__doc__ = _obj.__doc__
        _rebound.__module__ = _obj.__module__
        _rebound.__qualname__ = _obj.__qualname__
        if _obj.__dict__:
            _rebound.__dict__.update(_obj.__dict__)
        if publish_to_module:
            _mod[_name] = _rebound
        host_globals[_name] = _rebound
    # Runtime imports this module through the adapter package, so the Go
    # loader is bound here rather than at module import.
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _load_opencode_go_api_key,
    )

    _mod["_load_opencode_go_api_key"] = _load_opencode_go_api_key
    # Rebound Cohere preparation and its failure callback resolve these names
    # from the host namespace, not from this module.
    for _name, _value in (
        (
            "capture_cohere_attempt_credential_sentinel",
            capture_cohere_attempt_credential_sentinel,
        ),
        (
            "clear_cohere_attempt_credential_sentinel",
            clear_cohere_attempt_credential_sentinel,
        ),
        (
            "stamp_cohere_attempt_credential_sentinel",
            stamp_cohere_attempt_credential_sentinel,
        ),
    ):
        host_globals.setdefault(_name, _value)
    for _name, _value in (
        (
            "prepare_cohere_v2_strict_completion_kwargs",
            prepare_cohere_v2_strict_completion_kwargs,
        ),
        (
            "restore_cohere_responses_function_parameters",
            restore_cohere_responses_function_parameters,
        ),
        (
            "shield_cohere_responses_function_parameters",
            shield_cohere_responses_function_parameters,
        ),
        ("apply_request_watermark_egress", apply_request_watermark_egress),
        ("load_text_watermark_config", load_text_watermark_config),
        ("_get_runtime_text_watermark_config", _get_runtime_text_watermark_config),
        ("_watermark_endpoint_from_path", _watermark_endpoint_from_path),
        ("_opencode_go_tool_type", _opencode_go_tool_type),
        ("_opencode_go_tool_types", _opencode_go_tool_types),
        ("_extract_opencode_go_offending_tool_index", _extract_opencode_go_offending_tool_index),
        ("_sanitize_opencode_go_error_text", _sanitize_opencode_go_error_text),
        (
            "_reject_opencode_go_lossy_capability_adaptation_if_needed",
            _reject_opencode_go_lossy_capability_adaptation_if_needed,
        ),
        ("_OPENCODE_GO_CHAT_COMPLETIONS_ROUTE", _OPENCODE_GO_CHAT_COMPLETIONS_ROUTE),
        ("_OPENCODE_GO_INNER_COMPLETION_RETRY_KWARGS", _OPENCODE_GO_INNER_COMPLETION_RETRY_KWARGS),
        ("_OPENCODE_GO_AUTH_HEADER_NAMES", _OPENCODE_GO_AUTH_HEADER_NAMES),
        ("_OPENCODE_GO_RESPONSES_IDENTITY_HEADERS", _OPENCODE_GO_RESPONSES_IDENTITY_HEADERS),
        ("_OPENCODE_GO_BLOCKED_FORWARD_HEADERS", _OPENCODE_GO_BLOCKED_FORWARD_HEADERS),
        ("OpenCodeGoRetryTimeoutPolicy", OpenCodeGoRetryTimeoutPolicy),
        ("OpenCodeGoEgressPlan", OpenCodeGoEgressPlan),
        ("_OPENCODE_GO_TOOLS_INDEX_RE", _OPENCODE_GO_TOOLS_INDEX_RE),
        ("_OPENCODE_GO_NONSEMANTIC_TOOL_CHOICE", _OPENCODE_GO_NONSEMANTIC_TOOL_CHOICE),
        ("_NOUS_TOOL_CHOICE_ENUMS", _NOUS_TOOL_CHOICE_ENUMS),
        ("_OPENCODE_ZEN_CREDENTIAL_FAMILY", _OPENCODE_ZEN_CREDENTIAL_FAMILY),
        ("_OPENCODE_ZEN_TARGET_FAMILY", _OPENCODE_ZEN_TARGET_FAMILY),
        ("_OPENCODE_GO_CREDENTIAL_FAMILY", _OPENCODE_GO_CREDENTIAL_FAMILY),
        ("_OPENCODE_GO_TARGET_FAMILY", _OPENCODE_GO_TARGET_FAMILY),
        ("_load_opencode_go_api_key", _load_opencode_go_api_key),
        (
            "_parse_encrypted_reasoning_arguments",
            _parse_encrypted_reasoning_arguments,
        ),
        (
            "_scan_encrypted_reasoning_argument_tree",
            _scan_encrypted_reasoning_argument_tree,
        ),
        (
            "_encrypted_reasoning_argument_finding",
            _encrypted_reasoning_argument_finding,
        ),
        (
            "_join_encrypted_reasoning_argument_path",
            _join_encrypted_reasoning_argument_path,
        ),
        (
            "_ENCRYPTED_REASONING_ARGUMENT_MAX_DEPTH",
            _ENCRYPTED_REASONING_ARGUMENT_MAX_DEPTH,
        ),
        (
            "_ENCRYPTED_REASONING_ARGUMENT_MAX_NODES",
            _ENCRYPTED_REASONING_ARGUMENT_MAX_NODES,
        ),
        (
            "_ENCRYPTED_REASONING_ARGUMENT_MAX_BYTES",
            _ENCRYPTED_REASONING_ARGUMENT_MAX_BYTES,
        ),
    ):
        host_globals.setdefault(_name, _value)


# ── Extracted functions ─────────────────────────────────────────────


def _strip_strict_from_cohere_completion_tools(
    completion_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Preserve requested strictness for the Cohere V2 transformer.

    Mixed strictness fails before completion. All-strict flags stay in place so
    the transformer can set ``strict_tools``. All-nonstrict OpenAI flags are
    removed without mutating caller-owned tools.
    """
    return prepare_cohere_v2_strict_completion_kwargs(completion_kwargs)


def _maybe_wrap_xai_passthrough_responses_stream(
    response: Response,
    *,
    request: Request,
    request_body: dict[str, Any],
    route_family: str,
    resolved_model: Any = None,
    egress_credential_family: str = XAI_OAUTH_CREDENTIAL_FAMILY,
) -> Response:
    """Live-forward CFG-025 wrap for xAI alias Responses SSE."""
    from fastapi.responses import StreamingResponse
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_generated_send_message_gate import (
        CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.repetitive_output import (
        inherit_or_wrap_passthrough_streaming_response,
        maybe_wrap_passthrough_responses_stream,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.output_guard_config import (
        output_guard_context_from_passthrough,
    )

    if not isinstance(response, StreamingResponse):
        return response
    output_gate = getattr(response, CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR, None)
    output_gate_applied = getattr(
        response,
        f"{CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR}_applied",
        False,
    )

    def _preserve_output_gate(target: Response) -> Response:
        if output_gate is not None:
            setattr(target, CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR, output_gate)
            setattr(
                target,
                f"{CODEX_SEND_MESSAGE_OUTPUT_GATE_ATTR}_applied",
                output_gate_applied,
            )
        return target

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.payload_validation import (
        prepare_responses_prefetch_lifecycle,
    )

    prepare_responses_prefetch_lifecycle(
        response,
        create_wire_trace=True,
    )
    request_context = output_guard_context_from_passthrough(
        ingress_path=str(getattr(getattr(request, "url", None), "path", "") or ""),
        method=str(getattr(request, "method", None) or "POST"),
        custom_llm_provider=litellm.LlmProviders.XAI.value,
        egress_credential_family=egress_credential_family,
        route_family=route_family,
        resolved_model=resolved_model,
        request_body=request_body,
    )
    wrapped_iter = maybe_wrap_passthrough_responses_stream(
        response.body_iterator,
        request_context=request_context,
    )
    if wrapped_iter is response.body_iterator:
        return _preserve_output_gate(
            inherit_or_wrap_passthrough_streaming_response(
                response,
                request_context=request_context,
            )
        )
    reconstructed = StreamingResponse(
        wrapped_iter,
        headers=dict(response.headers),
        status_code=response.status_code,
        media_type=response.media_type or "text/event-stream",
    )
    return _preserve_output_gate(
        inherit_or_wrap_passthrough_streaming_response(
            reconstructed,
            source_response=response,
            request_context=request_context,
        )
    )


def _bind_xai_responses_wire_stream(
    response: StreamingResponse,
    *,
    request: Request,
    adapter_model: str,
) -> StreamingResponse:
    return _bind_responses_wire_stream(
        response, request=request, adapter_model=adapter_model
    )


def _bind_responses_wire_stream(
    response: StreamingResponse,
    *,
    request: Optional[Request],
    adapter_model: str,
) -> StreamingResponse:
    """Bind validated Responses to the shared ASGI-aware terminal coordinator."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesStreamingResponse,
        bind_openai_responses_wire_trace_to_request,
        wrap_openai_responses_stream,
    )

    if getattr(response, "_aawm_responses_wire_coordinator_installed", False):
        return response

    source = getattr(response, "body_iterator", None)
    if source is None:
        return response
    upstream_response = getattr(response, "_aawm_upstream_response", None)
    if upstream_response is None:
        upstream_response = response
    original_pre_terminal_validation = getattr(
        response,
        "_aawm_responses_pre_terminal_validation",
        None,
    )
    if not callable(original_pre_terminal_validation):
        original_pre_terminal_validation = None
    on_disposition = getattr(response, "_on_disposition", None)
    trace = getattr(response, "wire_trace", None)
    response_holder: dict[str, Any] = {}

    async def _pre_terminal_validation(
        block: bytes,
        event_type: str,
        payload: Optional[dict[str, Any]],
        disposition: Any,
    ) -> None:
        try:
            if original_pre_terminal_validation is not None:
                await original_pre_terminal_validation(
                    block,
                    event_type,
                    payload,
                    disposition,
                )
        finally:
            final_response = response_holder.get("response")
            state = getattr(response, "_aawm_responses_validation_state", None)
            if final_response is not None and isinstance(state, dict):
                setattr(final_response, "_aawm_responses_validation_state", state)
                setattr(
                    final_response,
                    "_aawm_responses_validation_complete",
                    bool(state.get("complete")),
                )
                setattr(
                    final_response,
                    "_aawm_responses_validation_valid",
                    bool(state.get("valid")),
                )

    processed_chunks, wire_trace = wrap_openai_responses_stream(
        source,
        upstream_response=upstream_response,
        on_disposition=on_disposition
        if callable(on_disposition)
        else None,
        pre_terminal_validation=(
            _pre_terminal_validation
            if original_pre_terminal_validation is not None
            else None
        ),
        trace=trace,
        model=adapter_model,
        allow_response_done=True,
    )
    background_owner = getattr(
        response,
        "_aawm_responses_background_owner",
        None,
    )
    wire_trace.register_background_owner(background_owner)
    if request is not None:
        bind_openai_responses_wire_trace_to_request(request, wire_trace)
    wire_response = OpenAIResponsesStreamingResponse(
        processed_chunks,
        wire_trace=wire_trace,
        on_disposition=on_disposition
        if callable(on_disposition)
        else None,
        headers=dict(response.headers),
        status_code=response.status_code,
        media_type=response.media_type or "text/event-stream",
        background=getattr(response, "background", None),
    )
    for name, value in vars(response).items():
        if name.startswith("_aawm_") or name == "_on_disposition":
            setattr(wire_response, name, value)
    wire_response.wire_trace = wire_trace
    response_holder["response"] = wire_response
    setattr(
        wire_response,
        "_aawm_responses_wire_coordinator_installed",
        True,
    )
    return wire_response


async def _abort_xai_responses_prefetch(
    response: Any,
    disposition: Any,
) -> None:
    """Join the response-local pre-ASGI abort owner when validation fails."""
    abort_owner = getattr(response, "_aawm_responses_prefetch_abort", None)
    if not callable(abort_owner):
        return
    try:
        await abort_owner(disposition)
    except BaseException:
        # Preserve the original validation/cancellation cause. The owner
        # shields and records cleanup/background failures independently.
        return


# ── CFG-004: encrypted reasoning detection ─────────────────────────

_FERNET_TOKEN_PREFIX = "gAAAA"
_FERNET_MIN_TOKEN_LENGTH = 64
_ALIBABA_ENCRYPTED_REASONING_MAX_RETRIES = 1
# Tool-argument walks stay bounded so nested ciphertext cannot hide past a
# top-level key scan, and so a pathological document cannot exhaust the
# process. Exceeding any bound fail-closes without copying argument text.
_ENCRYPTED_REASONING_ARGUMENT_MAX_DEPTH = 16
_ENCRYPTED_REASONING_ARGUMENT_MAX_NODES = 256
_ENCRYPTED_REASONING_ARGUMENT_MAX_BYTES = 1_048_576


def _is_fernet_encrypted_token(value: str) -> bool:
    """Detect Fernet-encrypted reasoning tokens by their version prefix.

    Fernet tokens are base64url-encoded and begin with a fixed version
    byte (0x80) that encodes to ``gAAAA...`` in base64.  Legitimate tool
    call argument values do not start with this prefix at this length.
    """
    stripped = value.strip()
    return (
        len(stripped) >= _FERNET_MIN_TOKEN_LENGTH
        and stripped.startswith(_FERNET_TOKEN_PREFIX)
    )


def _encrypted_reasoning_argument_finding(
    *,
    name: str,
    call_id: str,
    argument_key: str,
    bound: Optional[str] = None,
) -> dict[str, Any]:
    """Diagnostic for one leaked token or one exceeded walk bound.

    The dict never carries argument text, so ciphertext cannot leave this
    scanner through the finding itself.
    """
    finding: dict[str, Any] = {
        "name": name,
        "argument_key": argument_key,
        "call_id": call_id,
    }
    if bound is not None:
        finding["bound"] = bound
    return finding


def _join_encrypted_reasoning_argument_path(parent: str, segment: str) -> str:
    if not parent:
        return segment
    if segment.startswith("["):
        return f"{parent}{segment}"
    return f"{parent}.{segment}"


def _scan_encrypted_reasoning_argument_tree(
    value: Any,
    *,
    name: str,
    call_id: str,
    path: str,
    depth: int,
    state: dict[str, int],
    findings: list[dict[str, Any]],
) -> bool:
    """Walk one parsed argument node. Return True when the walk must stop.

    Objects, arrays, and list roots are all visited. String leaves are
    classified by the Fernet prefix only, so a long plaintext value stays
    valid. Depth, node, and byte overruns append one bound finding and stop
    without reading further argument text.
    """
    state["nodes"] += 1
    if state["nodes"] > _ENCRYPTED_REASONING_ARGUMENT_MAX_NODES:
        findings.append(
            _encrypted_reasoning_argument_finding(
                name=name,
                call_id=call_id,
                argument_key=path,
                bound="nodes",
            )
        )
        return True
    if depth > _ENCRYPTED_REASONING_ARGUMENT_MAX_DEPTH:
        findings.append(
            _encrypted_reasoning_argument_finding(
                name=name,
                call_id=call_id,
                argument_key=path,
                bound="depth",
            )
        )
        return True

    if isinstance(value, str):
        # Prefix classification does not depend on string length. A long
        # plaintext value stays valid; only a Fernet token is a finding.
        # Its bytes are not charged so a clean argument cannot trip the
        # structural byte bound.
        if _is_fernet_encrypted_token(value):
            findings.append(
                _encrypted_reasoning_argument_finding(
                    name=name,
                    call_id=call_id,
                    argument_key=path or "$",
                )
            )
        return False

    if isinstance(value, dict):
        for key, child in value.items():
            key_text = key if isinstance(key, str) else str(key)
            remaining_bytes = (
                _ENCRYPTED_REASONING_ARGUMENT_MAX_BYTES - state["bytes"]
            )
            # Size the key before encoding it. A key past the budget never
            # becomes a bytes object.
            key_bytes = _structural_utf8_bytes(key_text, remaining_bytes)
            if key_bytes is None:
                findings.append(
                    _encrypted_reasoning_argument_finding(
                        name=name,
                        call_id=call_id,
                        argument_key=path,
                        bound="bytes",
                    )
                )
                return True
            state["bytes"] += key_bytes
            if _scan_encrypted_reasoning_argument_tree(
                child,
                name=name,
                call_id=call_id,
                path=_join_encrypted_reasoning_argument_path(path, key_text),
                depth=depth + 1,
                state=state,
                findings=findings,
            ):
                return True
        return False

    if isinstance(value, list):
        for index, child in enumerate(value):
            if _scan_encrypted_reasoning_argument_tree(
                child,
                name=name,
                call_id=call_id,
                path=_join_encrypted_reasoning_argument_path(path, f"[{index}]"),
                depth=depth + 1,
                state=state,
                findings=findings,
            ):
                return True
        return False

    return False


def _utf8_size(codepoint: int) -> int:
    if codepoint < 0x80:
        return 1
    if codepoint < 0x800:
        return 2
    if codepoint < 0x10000:
        return 3
    return 4


def _structural_utf8_bytes(text: str, limit: int) -> Optional[int]:
    """Return the UTF-8 size of ``text`` when it fits in ``limit``.

    Counting stops at the first code point past ``limit`` and does not
    allocate ``text.encode(...)``.
    """
    if limit < 0:
        return None
    total = 0
    for char in text:
        total += _utf8_size(ord(char))
        if total > limit:
            return None
    return total


_JSON_WS = " \t\r\n"
_JSON_SIMPLE_ESCAPES = {'"', "\\", "/", "b", "f", "n", "r", "t"}


def _charge_structural_byte(state: dict[str, Any], path: str) -> bool:
    """Count one ASCII structural byte. Return False when the budget is spent."""
    if state["bytes"] >= _ENCRYPTED_REASONING_ARGUMENT_MAX_BYTES:
        state["bound_path"] = path
        return False
    state["bytes"] += 1
    return True


def _skip_json_ws(
    text: str,
    index: int,
    state: dict[str, Any],
    path: str,
) -> tuple[int, Optional[str]]:
    """Skip whitespace, charging each character against the structural budget."""
    length = len(text)
    while index < length and text[index] in _JSON_WS:
        if not _charge_structural_byte(state, path):
            return index, "bytes"
        index += 1
    return index, None


def _read_json_hex_codepoint(text: str, index: int) -> tuple[Optional[int], int]:
    """Read a ``\\u`` escape body. ``index`` points at the first hex digit."""
    if index + 4 > len(text):
        return None, index
    try:
        codepoint = int(text[index : index + 4], 16)
    except ValueError:
        return None, index
    index += 4
    if (
        0xD800 <= codepoint <= 0xDBFF
        and index + 6 <= len(text)
        and text[index : index + 2] == "\\u"
    ):
        try:
            low = int(text[index + 2 : index + 6], 16)
        except ValueError:
            return codepoint, index
        if 0xDC00 <= low <= 0xDFFF:
            codepoint = 0x10000 + ((codepoint - 0xD800) << 10) + (low - 0xDC00)
            index += 6
    return codepoint, index


def _measure_json_string(
    text: str,
    index: int,
    byte_limit: Optional[int],
) -> tuple[int, Optional[str], int]:
    """Measure one JSON string without building it.

    ``index`` points at the opening quote. String values pass ``byte_limit``
    of None so a long plaintext value is not charged and is not classified.
    Object keys pass the remaining structural budget. A key past that budget
    returns ``bytes`` at the overflowing code point and leaves the rest of
    the document unread.
    """
    length = len(text)
    index += 1
    size = 0
    while index < length:
        char = text[index]
        if char == '"':
            return index + 1, None, size
        if char == "\\":
            if index + 1 >= length:
                return index, "invalid", size
            escape = text[index + 1]
            if escape in _JSON_SIMPLE_ESCAPES:
                addition = 1
                index += 2
            elif escape == "u":
                codepoint, index = _read_json_hex_codepoint(text, index + 2)
                if codepoint is None:
                    return index, "invalid", size
                addition = _utf8_size(codepoint)
            else:
                return index, "invalid", size
        elif ord(char) < 0x20:
            return index, "invalid", size
        else:
            addition = _utf8_size(ord(char))
            index += 1
        if byte_limit is None:
            continue
        size += addition
        if size > byte_limit:
            return index, "bytes", size
    return index, "invalid", size


def _decode_json_string(text: str, index: int) -> Optional[str]:
    """Decode a JSON string already known to fit in the structural budget."""
    length = len(text)
    index += 1
    chars: list[str] = []
    while index < length:
        char = text[index]
        if char == '"':
            return "".join(chars)
        if char == "\\":
            if index + 1 >= length:
                return None
            escape = text[index + 1]
            mapped = {
                '"': '"',
                "\\": "\\",
                "/": "/",
                "b": "\b",
                "f": "\f",
                "n": "\n",
                "r": "\r",
                "t": "\t",
            }.get(escape)
            if mapped is not None:
                chars.append(mapped)
                index += 2
                continue
            if escape != "u":
                return None
            codepoint, index = _read_json_hex_codepoint(text, index + 2)
            if codepoint is None:
                return None
            chars.append(chr(codepoint))
            continue
        if ord(char) < 0x20:
            return None
        chars.append(char)
        index += 1
    return None


def _match_json_literal(
    text: str,
    index: int,
    literal: str,
    state: dict[str, Any],
) -> tuple[int, Optional[str]]:
    if text.startswith(literal, index):
        return index + len(literal), None
    state["invalid"] = True
    return index, None


def _consume_numeric_literal(
    text: str,
    index: int,
    literal: str,
    state: dict[str, Any],
    path: str,
) -> tuple[int, Optional[str]]:
    """Charge a decoder numeric literal and stop when the byte budget is spent."""
    if not text.startswith(literal, index):
        state["invalid"] = True
        return index, None
    for _char in literal:
        if not _charge_structural_byte(state, path):
            return index, "bytes"
        index += 1
    return index, None


def _scan_json_number(
    text: str,
    index: int,
    state: dict[str, Any],
    path: str,
) -> tuple[int, Optional[str]]:
    """Charge a numeric lexeme. Stop at the first byte past the budget."""
    length = len(text)

    def _take() -> Optional[str]:
        nonlocal index
        if not _charge_structural_byte(state, path):
            return "bytes"
        index += 1
        return None

    if text[index] == "-":
        bound = _take()
        if bound is not None:
            return index, bound
    digit_start = index
    while index < length and text[index].isdigit():
        bound = _take()
        if bound is not None:
            return index, bound
    if index == digit_start:
        state["invalid"] = True
        return index, None
    if index < length and text[index] == ".":
        bound = _take()
        if bound is not None:
            return index, bound
        fraction = index
        while index < length and text[index].isdigit():
            bound = _take()
            if bound is not None:
                return index, bound
        if index == fraction:
            state["invalid"] = True
            return index, None
    if index < length and text[index] in "eE":
        bound = _take()
        if bound is not None:
            return index, bound
        if index < length and text[index] in "+-":
            bound = _take()
            if bound is not None:
                return index, bound
        exponent = index
        while index < length and text[index].isdigit():
            bound = _take()
            if bound is not None:
                return index, bound
        if index == exponent:
            state["invalid"] = True
            return index, None
    return index, None


def _prescan_json_value(
    text: str,
    index: int,
    depth: int,
    path: str,
    state: dict[str, Any],
) -> tuple[int, Optional[str]]:
    """Count one JSON value. Return a bound name without building it."""
    index, bound = _skip_json_ws(text, index, state, path)
    if bound is not None:
        return index, bound
    if index >= len(text):
        state["invalid"] = True
        return index, None
    state["nodes"] += 1
    if state["nodes"] > _ENCRYPTED_REASONING_ARGUMENT_MAX_NODES:
        state["bound_path"] = path
        return index, "nodes"
    if depth > _ENCRYPTED_REASONING_ARGUMENT_MAX_DEPTH:
        state["bound_path"] = path
        return index, "depth"
    char = text[index]
    if char == "{":
        return _prescan_json_object(text, index, depth, path, state)
    if char == "[":
        return _prescan_json_array(text, index, depth, path, state)
    if char == '"':
        end, error, _size = _measure_json_string(text, index, None)
        if error is not None:
            state["invalid"] = True
            return end, None
        return end, None
    if char == "t":
        return _match_json_literal(text, index, "true", state)
    if char == "f":
        return _match_json_literal(text, index, "false", state)
    if char == "n":
        return _match_json_literal(text, index, "null", state)
    if char == "N":
        return _consume_numeric_literal(text, index, "NaN", state, path)
    if char == "I":
        return _consume_numeric_literal(text, index, "Infinity", state, path)
    if char == "-":
        if text.startswith("-Infinity", index):
            return _consume_numeric_literal(text, index, "-Infinity", state, path)
        return _scan_json_number(text, index, state, path)
    if char.isdigit():
        return _scan_json_number(text, index, state, path)
    state["invalid"] = True
    return index, None


def _prescan_json_object(
    text: str,
    index: int,
    depth: int,
    path: str,
    state: dict[str, Any],
) -> tuple[int, Optional[str]]:
    index, bound = _skip_json_ws(text, index + 1, state, path)
    if bound is not None:
        return index, bound
    if index < len(text) and text[index] == "}":
        return index + 1, None
    while index < len(text):
        if text[index] != '"':
            state["invalid"] = True
            return index, None
        remaining = _ENCRYPTED_REASONING_ARGUMENT_MAX_BYTES - state["bytes"]
        end, error, key_bytes = _measure_json_string(text, index, remaining)
        if error == "bytes":
            state["bound_path"] = path
            return end, "bytes"
        if error is not None:
            state["invalid"] = True
            return end, None
        decoded = _decode_json_string(text, index)
        if decoded is None:
            state["invalid"] = True
            return end, None
        state["bytes"] += key_bytes
        index, bound = _skip_json_ws(text, end, state, path)
        if bound is not None:
            return index, bound
        if index >= len(text) or text[index] != ":":
            state["invalid"] = True
            return index, None
        child_path = _join_encrypted_reasoning_argument_path(path, decoded)
        index, bound = _prescan_json_value(
            text,
            index + 1,
            depth + 1,
            child_path,
            state,
        )
        if bound is not None or state["invalid"]:
            return index, bound
        index, bound = _skip_json_ws(text, index, state, path)
        if bound is not None:
            return index, bound
        if index < len(text) and text[index] == "}":
            return index + 1, None
        if index >= len(text) or text[index] != ",":
            state["invalid"] = True
            return index, None
        index, bound = _skip_json_ws(text, index + 1, state, path)
        if bound is not None:
            return index, bound
        if index < len(text) and text[index] == "}":
            state["invalid"] = True
            return index, None
    state["invalid"] = True
    return index, None


def _prescan_json_array(
    text: str,
    index: int,
    depth: int,
    path: str,
    state: dict[str, Any],
) -> tuple[int, Optional[str]]:
    index, bound = _skip_json_ws(text, index + 1, state, path)
    if bound is not None:
        return index, bound
    if index < len(text) and text[index] == "]":
        return index + 1, None
    element = 0
    while index < len(text):
        child_path = _join_encrypted_reasoning_argument_path(path, f"[{element}]")
        index, bound = _prescan_json_value(
            text,
            index,
            depth + 1,
            child_path,
            state,
        )
        if bound is not None or state["invalid"]:
            return index, bound
        element += 1
        index, bound = _skip_json_ws(text, index, state, path)
        if bound is not None:
            return index, bound
        if index < len(text) and text[index] == "]":
            return index + 1, None
        if index >= len(text) or text[index] != ",":
            state["invalid"] = True
            return index, None
        index, bound = _skip_json_ws(text, index + 1, state, path)
        if bound is not None:
            return index, bound
        if index < len(text) and text[index] == "]":
            state["invalid"] = True
            return index, None
    state["invalid"] = True
    return index, None


_PRESCAN_INVALID = object()


def _prescan_encrypted_reasoning_json(
    text: str,
) -> Union[tuple[str, str], object, None]:
    """Return a bound, an invalid sentinel, or None when the text may be decoded.

    None is only a document that stayed inside the depth, node, and byte
    budgets, including decoder ``NaN`` / ``Infinity`` literals. An invalid
    scan is not None, so the caller must not pass it to ``json.loads``.
    """
    state: dict[str, Any] = {
        "nodes": 0,
        "bytes": 0,
        "invalid": False,
        "bound_path": "",
    }
    _index, bound = _prescan_json_value(text, 0, 0, "", state)
    if bound is not None:
        return bound, str(state.get("bound_path") or "")
    if state["invalid"]:
        return _PRESCAN_INVALID
    end, bound = _skip_json_ws(text, _index, state, "")
    if bound is not None:
        return bound, str(state.get("bound_path") or "")
    if end != len(text):
        return _PRESCAN_INVALID
    return None


def _parse_encrypted_reasoning_arguments(
    arguments: Any,
) -> tuple[Any, Optional[str], str]:
    """Return a JSON object, array, or bare string ready for the walk.

    Structural depth, node, and byte budgets are applied to JSON text before
    ``json.loads``. Numeric lexemes and structural whitespace count toward
    the byte budget. An overrun returns ``(None, bound, path)`` and does not
    materialize the document. A failed prescan is not treated as success, so
    it is not decoded. List roots and nested containers stay structured once
    they fit. A non-JSON string is scanned as itself so a bare Fernet token
    is not treated as absent. Other scalars are ignored.
    """
    if isinstance(arguments, (dict, list)):
        return arguments, None, ""
    if not isinstance(arguments, str) or not arguments:
        return None, None, ""
    overrun = _prescan_encrypted_reasoning_json(arguments)
    if overrun is _PRESCAN_INVALID:
        return arguments, None, ""
    if isinstance(overrun, tuple):
        bound, path = overrun
        return None, bound, path
    try:
        parsed = json.loads(arguments)
    except (json.JSONDecodeError, TypeError, ValueError):
        return arguments, None, ""
    if isinstance(parsed, (dict, list, str)):
        return parsed, None, ""
    return None, None, ""


def _responses_output_contains_encrypted_reasoning_arguments(
    responses_api_response: Any,
) -> list[dict[str, Any]]:
    """Detect Fernet-encrypted reasoning tokens in function_call arguments.

    Upstream chat-completion models may leak encrypted reasoning content
    into tool call argument values, including nested objects, nested arrays,
    and list-root argument documents.  Returns diagnostic dicts naming each
    affected tool call so the caller can fail closed via the bounded
    malformed-tool-call path instead of dispatching ciphertext.

    Returns an empty list when no encrypted tokens are found and the
    argument documents stay inside the depth, node, and byte bounds.
    """
    output = getattr(responses_api_response, "output", None)
    if not isinstance(output, list):
        return []

    findings: list[dict[str, Any]] = []
    for item in output:
        if getattr(item, "type", None) != "function_call":
            continue
        name = getattr(item, "name", None) or ""
        call_id = getattr(item, "call_id", None) or ""
        parsed, bound, bound_path = _parse_encrypted_reasoning_arguments(
            getattr(item, "arguments", None)
        )
        if bound is not None:
            findings.append(
                _encrypted_reasoning_argument_finding(
                    name=name,
                    call_id=call_id,
                    argument_key=bound_path,
                    bound=bound,
                )
            )
            continue
        if parsed is None:
            continue
        _scan_encrypted_reasoning_argument_tree(
            parsed,
            name=name,
            call_id=call_id,
            path="",
            depth=0,
            state={"nodes": 0, "bytes": 0},
            findings=findings,
        )

    return findings


async def _perform_codex_auto_agent_alias_candidate_request(  # noqa: PLR0915
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    candidate: dict[str, Any],
    candidate_body: dict[str, Any],
    target_url: str,
    api_key: Optional[str],
    forward_headers: bool,
) -> Response:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_oauth import (
        _bind_codex_oauth_candidate_to_request,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.xai_oauth import (
        bind_xai_oauth_candidate_to_request,
    )

    _bind_codex_oauth_candidate_to_request(request, candidate)
    bind_xai_oauth_candidate_to_request(request, candidate)
    if isinstance(candidate_body, dict):
        # Native OpenAI candidates are compiled below. Other adapter routes
        # still need the protocol-owned sidecar removal before their provider
        # translators run, but must not recursively inspect user/tool data.
        if str(candidate.get("provider") or "").strip().lower() != "openai":
            from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_body import (
                sanitize_wire_envelope,
            )

            sanitized_candidate_body, _ = sanitize_wire_envelope(
                candidate_body,
                preserve_top_level_keys=("litellm_metadata",),
            )
            if (
                sanitized_candidate_body is not candidate_body
                and isinstance(sanitized_candidate_body, dict)
            ):
                candidate_body.clear()
                candidate_body.update(sanitized_candidate_body)
    adapter_model = candidate["model"]
    cohere_provider = globals().get("_CODEX_AUTO_AGENT_COHERE_PROVIDER", "cohere")
    zai_coding_plan_provider = globals().get(
        "_CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER", "zai_coding_plan"
    )
    cursor_agent_provider = globals().get(
        "_CODEX_AUTO_AGENT_CURSOR_AGENT_PROVIDER", "cursor_agent"
    )
    nvidia_provider = globals().get("_CODEX_AUTO_AGENT_NVIDIA_PROVIDER", "nvidia")

    async def _openrouter_completion() -> Response:
        return await _perform_codex_auto_agent_openrouter_completion_request(
            request=request,
            adapter_model=adapter_model,
            request_body=candidate_body,
            use_alias_candidate_probe=True,
        )

    async def _openrouter_responses() -> Response:
        return await _perform_codex_auto_agent_openrouter_responses_request(
            endpoint=endpoint,
            request=request,
            user_api_key_dict=user_api_key_dict,
            adapter_model=adapter_model,
            request_body=candidate_body,
            use_alias_candidate_probe=True,
        )

    async def _xai_oauth() -> Response:
        return await _perform_codex_auto_agent_oa_xai_responses_request(
            endpoint=endpoint,
            request=request,
            user_api_key_dict=user_api_key_dict,
            request_body=candidate_body,
        )

    async def _grok_native() -> Response:
        return await _perform_codex_auto_agent_grok_native_responses_request(
            endpoint=endpoint,
            request=request,
            user_api_key_dict=user_api_key_dict,
            request_body=candidate_body,
        )

    async def _muse_code() -> Response:
        return await _perform_codex_auto_agent_muse_code_responses_request(
            request=request,
            candidate=candidate,
            request_body=candidate_body,
            user_api_key_dict=user_api_key_dict,
        )

    from functools import partial

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.alias_candidate_dispatch import (
        _reject_openrouter_alias_route_family,
        _reject_xai_alias_route_family,
        _set_alias_candidate_dispatch_active,
    )

    async def _opencode() -> Response:
        return await _handle_codex_opencode_zen_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    opencode_go_provider = globals().get(
        "_CODEX_AUTO_AGENT_OPENCODE_GO_PROVIDER", "opencode_go"
    )

    async def _opencode_go() -> Response:
        if candidate.get("route_family") != "codex_opencode_go_adapter":
            raise ValueError(
                "OpenCode Go alias candidates require "
                "codex_opencode_go_adapter."
            )
        return await _handle_codex_opencode_go_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    nous_provider = globals().get("_CODEX_AUTO_AGENT_NOUS_PROVIDER", "nous")

    async def _nous() -> Response:
        if candidate.get("route_family") != "codex_nous_chat_completions_adapter":
            raise ValueError(
                "Nous alias candidates require "
                "codex_nous_chat_completions_adapter."
            )
        return await _handle_codex_nous_chat_completions_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    async def _kimi_code() -> Response:
        return await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    async def _alibaba_token_plan() -> Response:
        return await _handle_codex_alibaba_token_plan_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    async def _zai_coding_plan() -> Response:
        return await _handle_codex_zai_coding_plan_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    async def _cohere() -> Response:
        if (
            candidate.get("route_family")
            != "codex_cohere_chat_completions_adapter"
        ):
            raise ValueError(
                "Cohere alias candidates require "
                "codex_cohere_chat_completions_adapter."
            )
        return await _handle_codex_cohere_chat_completions_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    async def _cursor_agent() -> Response:
        try:
            return await _perform_codex_auto_agent_cursor_agent_request(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                candidate=candidate,
                candidate_body=candidate_body,
                target_url=target_url,
                api_key=api_key,
                forward_headers=forward_headers,
            )
        except Exception as exc:
            from litellm.proxy._types import ProxyException

            if isinstance(exc, ProxyException):
                raise
            _raise_cursor_agent_alias_error(
                exc=exc,
                candidate=candidate,
            )

    async def _nvidia() -> Response:
        if candidate.get("route_family") != "codex_nvidia_completion_adapter":
            raise ValueError(
                "NVIDIA alias candidates require "
                "codex_nvidia_completion_adapter."
            )
        return await _handle_codex_nvidia_completion_adapter_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=candidate_body,
            adapter_model=adapter_model,
            use_alias_candidate_probe=True,
        )

    async def _native() -> Response:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_oauth import (
            _codex_oauth_responses_target_url,
            _load_bound_codex_oauth_auth,
        )

        selected_auth = await _load_bound_codex_oauth_auth(request)
        try:
            _set_alias_candidate_dispatch_active(request, active=True)
            return await _perform_codex_auto_agent_native_openai_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                target_url=_codex_oauth_responses_target_url(),
                api_key=None,
                forward_headers=False,
                request_body=candidate_body,
                custom_headers=selected_auth.headers,
            )
        finally:
            _set_alias_candidate_dispatch_active(request, active=False)

    return await _dispatch_auto_agent_alias_candidate_request(
        candidate=candidate,
        provider_handlers={
            _CODEX_AUTO_AGENT_OPENCODE_PROVIDER: _opencode,
            opencode_go_provider: _opencode_go,
            nous_provider: _nous,
            _CODEX_AUTO_AGENT_KIMI_CODE_PROVIDER: _kimi_code,
            _CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER: _alibaba_token_plan,
            zai_coding_plan_provider: _zai_coding_plan,
            cohere_provider: _cohere,
            cursor_agent_provider: _cursor_agent,
            nvidia_provider: _nvidia,
            "muse_code": _muse_code,
        },
        route_family_handlers={
            _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER: {
                "codex_openrouter_completion_adapter": _openrouter_completion,
                CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY: _openrouter_responses,
            },
            _CODEX_AUTO_AGENT_XAI_PROVIDER: {
                "codex_xai_oauth_responses_adapter": _xai_oauth,
                "codex_grok_native_responses_adapter": _grok_native,
            },
        },
        unsupported_route_family_handlers={
            _CODEX_AUTO_AGENT_OPENROUTER_PROVIDER: partial(
                _reject_openrouter_alias_route_family,
                candidate=candidate,
                ingress="codex",
            ),
            _CODEX_AUTO_AGENT_XAI_PROVIDER: partial(
                _reject_xai_alias_route_family,
                candidate=candidate,
                ingress="codex",
            ),
        },
        default_handler=_native,
    )


def _raise_cursor_agent_alias_not_implemented(
    *,
    ingress: str,
    candidate: dict[str, Any],
) -> None:
    """Fail closed for Cursor Agent alias dispatch in this catalog wave.

    Catalog/alias selection may compile ``cursor_agent`` candidates, but the
    Codex/Anthropic aiserver adapter is not implemented yet. Do not fall
    through to Cloud Agents ``cursor`` or native Codex/OpenAI credentials.
    """
    from litellm.proxy._types import ProxyException

    model = str(candidate.get("model") or "")
    route_family = str(candidate.get("route_family") or "")
    message = (
        "aawm_codex_auto_agent_candidate_unavailable: "
        "cursor_agent alias dispatch is not implemented for this wave; "
        f"ingress={ingress} model={model} route_family={route_family}. "
        "Do not route through Cloud Agents cursor."
    )
    exc = ProxyException(
        message=message,
        type="rate_limit_error",
        param="model",
        code=429,
    )
    setattr(
        exc,
        "detail",
        {
            "error": {
                "message": message,
                "code": "aawm_codex_auto_agent_candidate_unavailable",
            }
        },
    )
    raise exc


def _cursor_as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _cursor_response_content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "input_text", "output_text"):
            nested = value.get(key)
            if isinstance(nested, str):
                return nested
            if isinstance(nested, dict):
                text = _cursor_response_content_text(nested)
                if text:
                    return text
        return ""
    if isinstance(value, list):
        return "".join(_cursor_response_content_text(item) for item in value)
    return ""


def _cursor_function_call_arguments(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, int, float, bool)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return "{}"


def _cursor_call_id(item: dict[str, Any]) -> str:
    return str(
        item.get("call_id")
        or item.get("callId")
        or item.get("id")
        or ""
    )


def _cursor_function_name(item: dict[str, Any]) -> str:
    function = _cursor_as_mapping(item.get("function"))
    return str(item.get("name") or function.get("name") or "")


def _cursor_auto_review_alias_from_request_body(
    request_body: Mapping[str, Any],
) -> Optional[str]:
    """Return the canonical auto-review alias retained in route metadata."""
    metadata = request_body.get("litellm_metadata")
    if not isinstance(metadata, Mapping):
        return None
    alias = metadata.get("codex_auto_agent_alias")
    if not isinstance(alias, str):
        return None
    normalized = alias.strip().casefold()
    if normalized not in _CURSOR_AUTO_REVIEW_ALIASES:
        return None
    return normalized


def _cursor_auto_review_response_schema(
    request_body: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """Return the caller-supplied schema for canonical Cursor reviews."""
    if (
        _cursor_auto_review_alias_from_request_body(request_body)
        != _CURSOR_AUTO_REVIEW_CANONICAL_ALIAS
    ):
        return None
    text_param = request_body.get("text")
    if not isinstance(text_param, Mapping):
        return None
    format_param = text_param.get("format")
    if not isinstance(format_param, Mapping):
        return None
    if format_param.get("type") != "json_schema":
        return None
    schema = format_param.get("schema")
    return dict(schema) if isinstance(schema, dict) else None


def _cursor_auto_review_schema_instruction(schema: Mapping[str, Any]) -> str:
    return (
        "Return exactly one complete JSON object matching this JSON Schema. "
        "Do not use Markdown fences or add commentary:\n"
        f"{json.dumps(schema, ensure_ascii=False, sort_keys=True)}"
    )


def _cursor_auto_review_active_user_instruction(
    schema: Mapping[str, Any],
) -> str:
    return (
        "This is a decision-only approval review. Do not call tools or perform "
        "actions. "
        f"{_cursor_auto_review_schema_instruction(schema)}"
    )


def _append_cursor_auto_review_schema_instruction(
    request_body: dict[str, Any],
    *,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Copy review input and append the exact caller-supplied output schema."""
    schema_instruction = _cursor_auto_review_schema_instruction(schema)
    existing_instructions = request_body.get("instructions")
    if isinstance(existing_instructions, str):
        if schema_instruction in existing_instructions:
            return request_body
        existing_text = existing_instructions.strip()
        instructions = (
            schema_instruction
            if not existing_text
            else f"{existing_instructions}\n\n{schema_instruction}"
        )
    elif "instructions" not in request_body or existing_instructions is None:
        instructions = schema_instruction
    else:
        return request_body

    updated_body = dict(request_body)
    updated_body["instructions"] = instructions
    return updated_body


def _append_cursor_auto_review_active_user_instruction(
    messages: list[dict[str, Any]],
    instruction: str,
) -> None:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            return
        if instruction in content:
            return
        separator = "\n\n" if content.strip() else ""
        message["content"] = f"{content}{separator}{instruction}"
        return


def _cursor_auto_review_json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, list):
        return "array"
    return "other"


def _cursor_auto_review_request_schema_diagnostic(
    request_body: Mapping[str, Any],
) -> dict[str, Any]:
    text_present = "text" in request_body
    text_param = request_body.get("text")
    format_present = isinstance(text_param, Mapping) and "format" in text_param
    format_param = (
        text_param.get("format") if isinstance(text_param, Mapping) else None
    )
    schema_present = isinstance(format_param, Mapping) and "schema" in format_param
    schema = format_param.get("schema") if isinstance(format_param, Mapping) else None

    diagnostic: dict[str, Any] = {
        "text_present": text_present,
        "text_type": (
            _cursor_auto_review_json_type(text_param)
            if text_present
            else "absent"
        ),
        "format_present": format_present,
        "format_type": (
            _cursor_auto_review_json_type(format_param)
            if format_present
            else "absent"
        ),
        "schema_present": schema_present,
        "schema_type": (
            _cursor_auto_review_json_type(schema)
            if schema_present
            else "absent"
        ),
        "schema_category": "absent",
    }
    if schema_present:
        format_kind = (
            format_param.get("type") if isinstance(format_param, Mapping) else None
        )
        if format_kind == "json_schema":
            diagnostic["schema_category"] = "json_schema"
        elif isinstance(format_kind, str):
            diagnostic["schema_category"] = "other"
        else:
            diagnostic["schema_category"] = "unknown"
    return diagnostic


def _cursor_auto_review_event_diagnostic(
    events: Any,
) -> dict[str, Any]:
    diagnostic: dict[str, Any] = {
        "event_count": 0,
        "sampled_event_count": 0,
        "events_truncated": False,
        "unknown_event_count": 0,
    }
    for _key, field in _CURSOR_AUTO_REVIEW_DIAGNOSTIC_EVENT_FIELDS:
        diagnostic.setdefault(field, 0)
    if not isinstance(events, list):
        diagnostic.update(
            {
                "saw_interaction_update": False,
                "saw_text_delta": False,
                "saw_turn_ended": False,
                "saw_exec_server_message": False,
                "saw_tool_event": False,
                "saw_mcp_tool_event": False,
                "saw_unknown_event": False,
            }
        )
        return diagnostic

    diagnostic["event_count"] = len(events)
    sampled_events = events[:_CURSOR_AUTO_REVIEW_DIAGNOSTIC_MAX_EVENTS]
    diagnostic["sampled_event_count"] = len(sampled_events)
    diagnostic["events_truncated"] = len(events) > len(sampled_events)

    for event in sampled_events:
        if not isinstance(event, Mapping):
            diagnostic["unknown_event_count"] += 1
            continue
        mappings: tuple[Mapping[str, Any], ...] = (event,)
        interaction_update = event.get("interactionUpdate")
        if isinstance(interaction_update, Mapping):
            mappings = (event, interaction_update)

        recognized = False
        for mapping in mappings:
            for key, field in _CURSOR_AUTO_REVIEW_DIAGNOSTIC_EVENT_FIELDS:
                if key in mapping:
                    diagnostic[field] += 1
                    recognized = True
        if not recognized:
            diagnostic["unknown_event_count"] += 1

    diagnostic.update(
        {
            "saw_interaction_update": diagnostic["interaction_update_count"] > 0,
            "saw_text_delta": diagnostic["text_delta_count"] > 0,
            "saw_turn_ended": diagnostic["turn_ended_count"] > 0,
            "saw_exec_server_message": (
                diagnostic["exec_server_message_count"] > 0
            ),
            "saw_tool_event": diagnostic["tool_event_count"] > 0,
            "saw_mcp_tool_event": diagnostic["mcp_tool_event_count"] > 0,
            "saw_unknown_event": diagnostic["unknown_event_count"] > 0,
        }
    )
    return diagnostic


def _cursor_auto_review_bounded_result_bytes(
    text: str,
) -> tuple[bytes, bool]:
    bounded = bytearray()
    for character in text:
        encoded = character.encode("utf-8", errors="replace")
        remaining = _CURSOR_AUTO_REVIEW_DIAGNOSTIC_MAX_RESULT_BYTES - len(bounded)
        if len(encoded) > remaining:
            bounded.extend(encoded[:remaining])
            return bytes(bounded), True
        bounded.extend(encoded)
    return bytes(bounded), False


def _cursor_auto_review_result_diagnostic(
    *,
    request_body: Mapping[str, Any],
    result: Any,
) -> dict[str, Any]:
    text = getattr(result, "text", "")
    if not isinstance(text, str):
        text = ""

    encoded_text, text_truncated = _cursor_auto_review_bounded_result_bytes(text)
    result_text_sha256 = (
        hashlib.sha256(encoded_text).hexdigest() if encoded_text else None
    )
    json_parse_status = "empty"
    json_top_level_type: Optional[str] = None
    json_parse_error_offset: Optional[int] = None
    if text:
        if text_truncated:
            json_parse_status = "truncated"
        else:
            try:
                parsed = json.loads(encoded_text.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                json_parse_status = "invalid"
                json_parse_error_offset = max(0, int(exc.pos))
            else:
                json_parse_status = "valid"
                json_top_level_type = _cursor_auto_review_json_type(parsed)

    tool_calls = getattr(result, "tool_calls", [])
    if not isinstance(tool_calls, list):
        tool_calls = []
    exec_server_messages = getattr(result, "exec_server_messages", [])
    if not isinstance(exec_server_messages, list):
        exec_server_messages = []

    diagnostic = _cursor_auto_review_request_schema_diagnostic(request_body)
    diagnostic.update(
        {
            "result_text_length": len(text),
            "result_text_utf8_bytes": len(encoded_text),
            "result_text_truncated": text_truncated,
            "result_text_sha256": result_text_sha256,
            "result_text_sha256_truncated": text_truncated,
            "json_parse_status": json_parse_status,
            "json_top_level_type": json_top_level_type,
            "json_parse_error_offset": json_parse_error_offset,
            "turn_ended": bool(getattr(result, "turn_ended", False)),
            "end_stream": bool(getattr(result, "end_stream", False)),
            "tool_calls_present": bool(tool_calls),
            "tool_call_count": len(tool_calls),
            "exec_server_message_count": len(exec_server_messages),
            "retained_session_present": (
                getattr(result, "retained_session", None) is not None
            ),
        }
    )
    diagnostic["events"] = _cursor_auto_review_event_diagnostic(
        getattr(result, "events", None)
    )
    return diagnostic


def _emit_cursor_auto_review_result_diagnostic(
    *,
    request: Any,
    request_body: Mapping[str, Any],
    result: Any,
) -> None:
    """Emit bounded post-Run review evidence without retaining response text."""
    try:
        if (
            os.getenv("AAWM_CURSOR_AUTO_REVIEW_DIAGNOSTICS", "").strip()
            != _CURSOR_AUTO_REVIEW_DIAGNOSTIC_SWITCH
        ):
            return
        if (
            os.getenv("AAWM_LITELLM_ENVIRONMENT", "").strip()
            != _CURSOR_AUTO_REVIEW_DIAGNOSTIC_ENVIRONMENT
        ):
            return
        alias = _cursor_auto_review_alias_from_request_body(request_body)
        if alias is None:
            return
        payload: dict[str, Any] = {
            "event": "cursor_auto_review_result",
            "alias": _cursor_replay_safe_diagnostic_token(alias) or "unknown",
            "diagnostic": _cursor_auto_review_result_diagnostic(
                request_body=request_body,
                result=result,
            ),
        }
        correlation_id = _cursor_retained_history_correlation_id(request)
        if correlation_id is not None:
            payload["litellm_call_id"] = correlation_id
        verbose_aawm_route_logger.info(
            "AAWM_CURSOR_AUTO_REVIEW_RESULT: %s",
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
        )
    except Exception:
        # Diagnostic logging must never alter the review result or fallback.
        return


def _capture_cursor_auto_review_native_result(
    *,
    request: Any,
    request_body: Mapping[str, Any],
    result: Any,
    cursor_url: str,
    cursor_request: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> None:
    """Persist bounded native review text only under explicit raw-capture gates."""
    try:
        if (
            os.getenv("AAWM_CURSOR_AUTO_REVIEW_DIAGNOSTICS", "").strip()
            != _CURSOR_AUTO_REVIEW_DIAGNOSTIC_SWITCH
            or os.getenv("AAWM_LITELLM_ENVIRONMENT", "").strip()
            != _CURSOR_AUTO_REVIEW_DIAGNOSTIC_ENVIRONMENT
        ):
            return
        alias = _cursor_auto_review_alias_from_request_body(request_body)
        if alias != _CURSOR_AUTO_REVIEW_CANONICAL_ALIAS:
            return

        from litellm.integrations.aawm_passthrough_shape_capture import (
            _truncate_to_byte_limit_with_counts,
            capture_passthrough_shape,
            passthrough_full_payload_capture_enabled,
        )

        if not passthrough_full_payload_capture_enabled():
            return

        result_text = getattr(result, "text", "")
        if not isinstance(result_text, str):
            result_text = ""
        bounded_text, stored_text_bytes, original_text_bytes = (
            _truncate_to_byte_limit_with_counts(
                result_text,
                _CURSOR_AUTO_REVIEW_DIAGNOSTIC_MAX_RESULT_BYTES,
            )
        )
        text_truncated = stored_text_bytes < original_text_bytes
        bounded_text_bytes = bounded_text.encode("utf-8", errors="replace")
        result_payload: dict[str, Any] = {
            "text": bounded_text,
            "text_utf8_bytes": original_text_bytes,
            "text_stored_utf8_bytes": stored_text_bytes,
            "text_truncated": text_truncated,
            "text_sha256": hashlib.sha256(
                bounded_text_bytes
            ).hexdigest(),
            "text_sha256_truncated": text_truncated,
            "turn_ended": bool(getattr(result, "turn_ended", False)),
            "end_stream": bool(getattr(result, "end_stream", False)),
            "tool_call_count": len(
                getattr(result, "tool_calls", [])
                if isinstance(getattr(result, "tool_calls", []), list)
                else []
            ),
            "exec_server_message_count": len(
                getattr(result, "exec_server_messages", [])
                if isinstance(getattr(result, "exec_server_messages", []), list)
                else []
            ),
        }
        run_request = _cursor_as_mapping(cursor_request.get("runRequest"))
        action = _cursor_as_mapping(run_request.get("action"))
        user_message_action = _cursor_as_mapping(
            action.get("userMessageAction")
        )
        native_capture: dict[str, Any] = {}
        if "userMessage" in user_message_action:
            native_capture["userMessage"] = user_message_action["userMessage"]
        if "conversationHistory" in user_message_action:
            native_capture["conversationHistory"] = user_message_action[
                "conversationHistory"
            ]

        original_request_capture: dict[str, Any] = {}
        if "instructions" in request_body:
            original_request_capture["instructions"] = request_body["instructions"]
        text_param = request_body.get("text")
        format_param = (
            text_param.get("format")
            if isinstance(text_param, Mapping)
            else None
        )
        if isinstance(format_param, Mapping) and "schema" in format_param:
            original_request_capture["text"] = {
                "format": {"schema": format_param["schema"]}
            }
        capture_request = {
            "native_user_message_action": native_capture,
            "original_request": original_request_capture,
        }

        correlation_id = _cursor_retained_history_correlation_id(request)
        capture_passthrough_shape(
            mode="nonstream",
            provider=str(candidate.get("provider") or "cursor_agent"),
            endpoint_type="cursor_agent",
            url_route=cursor_url,
            request_body=capture_request,
            response_body={"native_result": result_payload},
            litellm_call_id=correlation_id,
            extra_metadata={
                "cursor_auto_review_alias": alias,
                "cursor_capture_scope": "native_result_and_native_request",
                "cursor_route_family": str(candidate.get("route_family") or ""),
                "cursor_result_text_truncated": text_truncated,
            },
        )
    except Exception:
        # Raw diagnostics must never alter the provider result or fallback.
        return


def _cursor_function_call_message(
    item: dict[str, Any],
    function_calls: dict[str, str],
    *,
    item_index: Optional[int] = None,
) -> dict[str, Any]:
    call_id = _cursor_call_id(item)
    name = _cursor_function_name(item)
    function = _cursor_as_mapping(item.get("function"))
    arguments = item.get("arguments")
    if arguments is None:
        arguments = function.get("arguments")
    if not call_id or not name:
        raise _CursorRequestSchemaError(
            "Cursor Agent continuation requires function_call call_id and name.",
            reason="function_call_fields",
            category="tool_schema",
            object_type="function_call",
            item_index=item_index,
            item=item,
        )
    function_calls[call_id] = name
    message: dict[str, Any] = {
        "role": "assistant",
        "content": _cursor_response_content_text(item.get("content")),
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": _cursor_function_call_arguments(arguments),
                },
            }
        ],
    }
    namespace = item.get("namespace", function.get("namespace"))
    if namespace is not None:
        message["tool_calls"][0]["namespace"] = namespace
    return message


def _validate_cursor_returned_tool_calls(tool_calls: list[Any]) -> None:
    for tool_call in tool_calls:
        item = _cursor_as_mapping(tool_call)
        if not item.get("call_id") or not item.get("name"):
            raise _CursorPostEgressOutputError(
                "Cursor Agent returned a malformed function call; "
                "call_id and name are required."
            )


def _cursor_tool_result_message(
    item: dict[str, Any],
    function_calls: dict[str, str],
    *,
    item_index: Optional[int] = None,
) -> dict[str, Any]:
    call_id = _cursor_call_id(item)
    if not call_id or call_id not in function_calls:
        raise _CursorRequestSchemaError(
            "Cursor Agent continuation requires a matching "
            "function_call for every function_call_output.",
            reason="unresolved_call_id",
            category="tool_schema",
            object_type="function_call_output",
            item_index=item_index,
            item=item,
        )
    output = item.get("output")
    if output is None:
        output = item.get("content")
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": _cursor_response_content_text(output),
    }


def _remember_cursor_message_tool_calls(
    tool_calls: Any,
    function_calls: dict[str, str],
) -> None:
    if not isinstance(tool_calls, list):
        return
    for tool_call in tool_calls:
        call_mapping = _cursor_as_mapping(tool_call)
        call_id = _cursor_call_id(call_mapping)
        name = _cursor_function_name(call_mapping)
        if call_id and name:
            function_calls[call_id] = name


def _cursor_replay_stock_agent_message_item(
    raw_item: Mapping[str, Any],
    *,
    item_index: Optional[int] = None,
) -> _CursorReplayValidationResult:
    item = raw_item
    content = item.get("content")
    author = item.get("author")
    recipient = item.get("recipient")
    identity_invalid = (
        (author is None) != (recipient is None)
        or (
            author is not None
            and (
                not isinstance(author, str)
                or not author.strip()
                or not isinstance(recipient, str)
                or not recipient.strip()
            )
        )
    )
    if set(item) - {
        "type",
        "id",
        "author",
        "recipient",
        "content",
        "internal_chat_message_metadata_passthrough",
    }:
        reason = "item_key_set"
    elif identity_invalid:
        reason = "agent_message_identity"
    elif not isinstance(content, list) or not content:
        reason = "content_container"
    else:
        reason = None
        for part in content:
            if not isinstance(part, dict):
                reason = "content_part_container"
                break
            if set(part) != {"type", "text"}:
                reason = "content_part_keys"
                break
            if part.get("type") not in ("input_text", "text"):
                reason = "content_part_type"
                break
            if not isinstance(part.get("text"), str):
                reason = "content_part_text_type"
                break
    if reason is not None:
        return _cursor_replay_rejected(
            "stock_full_history",
            reason,
            item_index=item_index,
            item=item,
        )

    text = "\n".join(part["text"] for part in content)
    if not text.strip():
        return _cursor_replay_rejected(
            "stock_full_history",
            "empty_user_text",
            item_index=item_index,
            item=item,
        )
    # Project only the Cursor chat view; keep the stock input item intact.
    return _CursorReplayValidationResult(
        value={"role": "user", "content": text}
    )


def _cursor_message_input_item(
    item: dict[str, Any],
    function_calls: dict[str, str],
) -> Optional[dict[str, Any]]:
    item_type = str(item.get("type") or "")
    if item_type == "agent_message":
        validated = _cursor_replay_stock_agent_message_item(item)
        return validated.value if validated.rejection is None else None
    if item_type == "input_text":
        return {
            "role": "user",
            "content": _cursor_response_content_text(item.get("text")),
        }
    role = str(item.get("role") or "")
    if role not in {"user", "assistant", "system", "developer"} and item_type != "message":
        return None
    message_role = role or "user"
    if message_role == "developer":
        message_role = "system"
    message: dict[str, Any] = {
        "role": message_role,
        "content": _cursor_response_content_text(item.get("content")),
    }
    if message_role == "assistant":
        tool_calls = item.get("tool_calls") or item.get("toolCalls")
        if isinstance(tool_calls, list):
            message["tool_calls"] = tool_calls
            _remember_cursor_message_tool_calls(tool_calls, function_calls)
    return message


def _cursor_response_input_items(request_body: dict[str, Any]) -> list[Any]:
    raw_input = request_body.get("input", "")
    if isinstance(raw_input, list):
        return raw_input
    if raw_input is None:
        return []
    return [raw_input]


def _cursor_function_call_outputs(
    request_body: dict[str, Any],
) -> list[tuple[str, str]]:
    outputs: list[tuple[str, str]] = []
    for raw_item in _cursor_response_input_items(request_body):
        item = _cursor_as_mapping(raw_item)
        if not item:
            continue
        item_type = str(item.get("type") or "")
        if item_type not in {"function_call_output", "mcp_call_output"} and (
            item.get("role") != "tool"
        ):
            continue
        call_id = _cursor_call_id(item)
        output = item.get("output")
        if output is None:
            output = item.get("content")
        outputs.append((call_id, _cursor_response_content_text(output)))
    return outputs


def _cursor_retained_owner_scope(request: Any) -> Optional[tuple[str, str]]:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
        get_request_session_owner_lease,
    )

    lease = get_request_session_owner_lease(request)
    if (
        lease is None
        or lease.released
        or not lease.cache_key
        or not lease.owner_id
    ):
        return None
    return lease.cache_key, lease.owner_id


def _validate_cursor_retained_history_items(input_items: list[Any]) -> None:
    # Live continuation validates the trusted prefix, not the bounded
    # call-graph grammar used to authorize a provider-neutral fallback.
    for item_index, item in enumerate(input_items):
        item_type = item.get("type") if isinstance(item, Mapping) else None
        ohmypi_item = None
        if isinstance(item, Mapping) and (
            ("type" not in item and set(item) == {"role", "content"})
            or (item_type == "function_call" and "id" not in item)
        ):
            if "type" not in item:
                ohmypi_item = (
                    _cursor_replay_retained_ohmypi_untyped_message_item(item)
                )
            else:
                ohmypi_item = _cursor_replay_ohmypi_client_history_item(item)
        if ohmypi_item is not None:
            validated = ohmypi_item
        elif item_type == "message":
            validated = _cursor_replay_stock_codex_message_item(
                item, allow_missing_metadata=True
            )
        elif item_type == "agent_message":
            validated = _cursor_replay_stock_agent_message_item(
                item,
                item_index=item_index,
            )
        elif item_type == "function_call":
            validated = _cursor_replay_stock_codex_function_call_item(
                item, allow_missing_metadata=True
            )
        elif item_type == "function_call_output":
            validated = _cursor_replay_function_call_output_items(
                {"input": [item]}, allow_missing_metadata=True
            )
        else:
            validated = None
        if validated is None or validated.rejection is not None:
            rejection_reason = (
                validated.rejection.reason
                if validated is not None and validated.rejection is not None
                else (
                    "item_not_object"
                    if not isinstance(item, Mapping)
                    else "item_type"
                )
            )
            raise _cursor_retained_history_rejection_error(
                item_present=True,
                item_index=item_index,
                item=item,
                validator_reason=rejection_reason,
            )


def _find_cursor_full_history_retained_state(
    request_body: dict[str, Any],
    *,
    owner_scope: Optional[tuple[str, str]],
) -> Optional[tuple[str, dict[str, Any], list[tuple[str, str]]]]:
    from litellm.llms.cursor_agent.connect import CursorConnectError

    if owner_scope is None:
        return None
    _prune_cursor_replay_registry()
    states = [
        (response_id, state)
        for response_id, state in _CURSOR_REPLAY_REGISTRY.items()
        if state.get("owner_scope") == owner_scope
        and (
            state.get("retained_session") is not None
            or state.get("continuation_outcome") is not None
        )
    ]
    if not states:
        return None

    input_items = request_body.get("input")
    if not isinstance(input_items, list):
        raise _cursor_retained_history_rejection_error(
            item_present=False,
            validator_reason="input_container",
        )
    _validate_cursor_retained_history_items(input_items)
    messages = _responses_input_to_cursor_messages(request_body)
    if messages and messages[-1].get(_CURSOR_TOOL_CONTINUATION_CUE_MARKER):
        messages.pop()
    # Stock Codex resends completed exchanges when a new user turn starts.
    # Keep the prior call and output in history, without claiming it again.
    new_turn = (
        bool(input_items)
        and input_items[-1].get("type") == "message"
        and input_items[-1].get("role") == "user"
        and bool(messages[-1]["content"].strip())
        and all(state.get("continuation_outcome") == "consumed" for _, state in states)
    )
    matches = []
    for response_id, state in states:
        pending_ids = set(state.get("pending_call_ids") or [])
        prior = state.get("messages")
        if not pending_ids or not isinstance(prior, list):
            continue
        if messages[:len(prior)] != prior:
            continue
        tail = messages[len(prior):]
        if new_turn:
            following = tail[len(pending_ids):]
            if len(following) not in (2, 3):
                continue
            roles = [message["role"] for message in following]
            if roles not in (["assistant", "user"], ["assistant", "system", "user"]):
                continue
            terminal = input_items[-len(following)]
            if terminal.get("type") != "message" or terminal.get("status") != "completed":
                continue
            tail = tail[:len(pending_ids)]
        if (
            len(tail) != len(pending_ids)
            or any(message.get("role") != "tool" for message in tail)
            or {message.get("tool_call_id") for message in tail} != pending_ids
            or (
                isinstance(request_body.get("tools"), list)
                and request_body["tools"] != state.get("tools")
            )
        ):
            continue
        outputs = [
            (message["tool_call_id"], message["content"])
            for message in tail
        ]
        matches.append((response_id, state, outputs))
    if len(matches) != 1:
        raise CursorConnectError(
            "Cursor Agent retained continuation does not uniquely match its "
            "guarded owner, unchanged assignment, tools, and pending calls.",
            status_code=409,
        )
    if new_turn:
        return None
    _reject_cursor_replay_outcome(matches[0][1])
    return matches[0]


def _cursor_replay_function_call_output_items(
    request_body: dict[str, Any],
    *,
    allow_missing_metadata: bool = False,
) -> _CursorReplayValidationResult:
    input_items = _cursor_response_input_items(request_body)
    if not input_items:
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "output_container",
        )

    outputs: list[dict[str, Any]] = []
    seen_item_ids: set[str] = set()
    for item_index, raw_item in enumerate(input_items):
        if not isinstance(raw_item, Mapping):
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "item_not_object",
                item_index=item_index,
                item=raw_item,
            )
        item = dict(raw_item)
        if item.get("type") != "function_call_output":
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "item_type",
                item_index=item_index,
                item=item,
            )
        if set(item) - {
            "type",
            "id",
            "call_id",
            "callId",
            "output",
            "internal_chat_message_metadata_passthrough",
        }:
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "item_key_set",
                item_index=item_index,
                item=item,
            )
        item_id = item.get("id")
        if item_id is not None:
            if not isinstance(item_id, str) or not item_id.startswith("fco_"):
                return _cursor_replay_rejected(
                    "fresh_body_copy",
                    "id_shape",
                    item_index=item_index,
                    item=item,
                )
            try:
                canonical_item_uuid = str(uuid.UUID(item_id.removeprefix("fco_")))
            except (AttributeError, ValueError):
                return _cursor_replay_rejected(
                    "fresh_body_copy",
                    "id_shape",
                    item_index=item_index,
                    item=item,
                )
            if item_id != f"fco_{canonical_item_uuid}" or item_id in seen_item_ids:
                return _cursor_replay_rejected(
                    "fresh_body_copy",
                    "id_shape",
                    item_index=item_index,
                    item=item,
                )
            seen_item_ids.add(item_id)
        metadata_present = "internal_chat_message_metadata_passthrough" in item
        metadata = item.get("internal_chat_message_metadata_passthrough")
        if metadata is not None:
            if (
                not isinstance(metadata, Mapping)
                or set(metadata) != {"turn_id", "create_time"}
            ):
                return _cursor_replay_rejected(
                    "fresh_body_copy",
                    "metadata_key_set"
                    if isinstance(metadata, Mapping)
                    else "metadata_shape",
                    item_index=item_index,
                    item=item,
                )
            turn_id = metadata.get("turn_id")
            create_time = metadata.get("create_time")
            try:
                canonical_turn_id = (
                    str(uuid.UUID(turn_id)) if isinstance(turn_id, str) else None
                )
            except (AttributeError, ValueError):
                return _cursor_replay_rejected(
                    "fresh_body_copy",
                    "id_shape",
                    item_index=item_index,
                    item=item,
                )
            if (
                not isinstance(turn_id, str)
                or turn_id != canonical_turn_id
                or isinstance(create_time, bool)
                or not isinstance(create_time, float)
                or not math.isfinite(create_time)
            ):
                return _cursor_replay_rejected(
                    "fresh_body_copy",
                    "metadata_value_type",
                    item_index=item_index,
                    item=item,
                )
        if allow_missing_metadata:
            # Retained full history may omit Codex id and metadata together.
            # A present metadata key that is None is still malformed.
            if metadata_present and metadata is None:
                return _cursor_replay_rejected(
                    "fresh_body_copy",
                    "metadata_shape",
                    item_index=item_index,
                    item=item,
                )
        elif (item_id is None) != (metadata is None):
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "metadata_shape",
                item_index=item_index,
                item=item,
            )
        snake_call_id = item.get("call_id")
        camel_call_id = item.get("callId")
        if snake_call_id is not None and (
            not isinstance(snake_call_id, str) or not snake_call_id.strip()
        ):
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "call_id_shape",
                item_index=item_index,
                item=item,
            )
        if camel_call_id is not None and (
            not isinstance(camel_call_id, str) or not camel_call_id.strip()
        ):
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "call_id_shape",
                item_index=item_index,
                item=item,
            )
        normalized_snake_call_id = (
            snake_call_id.strip() if isinstance(snake_call_id, str) else None
        )
        normalized_camel_call_id = (
            camel_call_id.strip() if isinstance(camel_call_id, str) else None
        )
        if (
            normalized_snake_call_id is not None
            and normalized_camel_call_id is not None
            and normalized_snake_call_id != normalized_camel_call_id
        ):
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "call_id_alias_mismatch",
                item_index=item_index,
                item=item,
            )
        call_id = normalized_snake_call_id or normalized_camel_call_id
        if call_id is None:
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "call_id_shape",
                item_index=item_index,
                item=item,
            )
        if "output" not in item:
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "output_not_string",
                item_index=item_index,
                item=item,
            )
        output = item["output"]
        if not isinstance(output, str):
            return _cursor_replay_rejected(
                "fresh_body_copy",
                "output_not_string",
                item_index=item_index,
                item=item,
            )
        outputs.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": output,
            }
        )
    return _CursorReplayValidationResult(value=outputs)


def _cursor_replay_is_canonical_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return value == str(uuid.UUID(value))
    except (AttributeError, ValueError):
        return False


def _cursor_replay_stock_codex_message_item(
    raw_item: Mapping[str, Any],
    *,
    allow_missing_metadata: bool = False,
) -> _CursorReplayValidationResult:
    item = dict(raw_item)
    metadata_key = "internal_chat_message_metadata_passthrough"
    expected_item_keys = {
        "type",
        "id",
        "role",
        "content",
        metadata_key,
    }
    if "status" in item:
        if item["status"] != "completed" or item.get("role") != "assistant":
            return _cursor_replay_rejected(
                "stock_full_history",
                "item_key_set",
                item=item,
            )
        expected_item_keys.add("status")
    if set(item) != expected_item_keys and not (
        allow_missing_metadata and set(item) == expected_item_keys - {metadata_key}
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "item_key_set",
            item=item,
        )
    role = item.get("role")
    if role not in {"developer", "user", "assistant"}:
        return _cursor_replay_rejected(
            "stock_full_history",
            "message_role",
            item=item,
        )

    item_id = item.get("id")
    if not isinstance(item_id, str):
        return _cursor_replay_rejected(
            "stock_full_history",
            "id_shape",
            item=item,
        )
    if role == "assistant":
        if re.fullmatch(r"msg_resp_[0-9a-f]{32}", item_id) is None:
            return _cursor_replay_rejected(
                "stock_full_history",
                "id_shape",
                item=item,
            )
    elif not item_id.startswith("msg_") or not _cursor_replay_is_canonical_uuid(
        item_id.removeprefix("msg_")
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "id_shape",
            item=item,
        )

    metadata_present = "internal_chat_message_metadata_passthrough" in item
    metadata = item.get("internal_chat_message_metadata_passthrough")
    expected_metadata_keys = (
        {"turn_id", "content_item_kinds"}
        if role == "assistant"
        else {"turn_id", "create_time", "content_item_kinds"}
    )
    if metadata is None and (not allow_missing_metadata or metadata_present):
        return _cursor_replay_rejected(
            "stock_full_history",
            "metadata_shape",
            item=item,
        )
    if metadata is not None and (
        not isinstance(metadata, Mapping) or set(metadata) != expected_metadata_keys
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "metadata_key_set"
            if isinstance(metadata, Mapping)
            else "metadata_shape",
            item=item,
        )
    if metadata is not None and not _cursor_replay_is_canonical_uuid(
        metadata.get("turn_id")
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "id_shape",
            item=item,
        )
    create_time = metadata.get("create_time") if metadata is not None else None
    if metadata is not None and role != "assistant" and (
        isinstance(create_time, bool)
        or not isinstance(create_time, float)
        or not math.isfinite(create_time)
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "metadata_value_type",
            item=item,
        )
    content_item_kinds = (
        metadata.get("content_item_kinds") if metadata is not None else None
    )
    if metadata is not None and (
        not isinstance(content_item_kinds, list)
        or not content_item_kinds
        or any(
            not isinstance(kind, str)
            or not kind
            or kind != kind.strip()
            or re.fullmatch(r"[a-z][a-z0-9_.-]*", kind) is None
            for kind in content_item_kinds
        )
        or len(content_item_kinds) != len(set(content_item_kinds))
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "metadata_value_type",
            item=item,
        )

    content = item.get("content")
    expected_content_type = "output_text" if role == "assistant" else "input_text"
    if not isinstance(content, list) or not content:
        return _cursor_replay_rejected(
            "stock_full_history",
            "content_container",
            item=item,
        )
    canonical_content_parts: list[str] = []
    for raw_part in content:
        if not isinstance(raw_part, Mapping):
            return _cursor_replay_rejected(
                "stock_full_history",
                "content_part_container",
                item=item,
            )
        part = dict(raw_part)
        allowed_part_keys = {"type", "text"}
        if (
            role == "assistant"
            and part.get("type") == "output_text"
            and part.get("annotations") == []
        ):
            allowed_part_keys.add("annotations")
        if (
            set(part) != allowed_part_keys
            or part.get("type") != expected_content_type
            or not isinstance(part.get("text"), str)
        ):
            if set(part) != allowed_part_keys:
                reason = "content_part_keys"
            elif part.get("type") != expected_content_type:
                reason = "content_part_type"
            else:
                reason = "content_part_text_type"
            return _cursor_replay_rejected(
                "stock_full_history",
                reason,
                item=item,
            )
        canonical_content_parts.append(part["text"])
    return _CursorReplayValidationResult(
        value={
            "role": role,
            "content": "".join(canonical_content_parts),
        }
    )


def _cursor_replay_stock_codex_function_call_item(
    raw_item: Mapping[str, Any],
    *,
    allow_missing_metadata: bool = False,
) -> _CursorReplayValidationResult:
    item = dict(raw_item)
    metadata_key = "internal_chat_message_metadata_passthrough"
    expected_item_keys = {
        "type",
        "id",
        "name",
        "arguments",
        "call_id",
        metadata_key,
    }
    if "namespace" in item:
        expected_item_keys.add("namespace")
    if "status" in item:
        expected_item_keys.add("status")
        if item["status"] != "completed":
            return _cursor_replay_rejected(
                "stock_full_history",
                "item_key_set",
                item=item,
            )
    if set(item) != expected_item_keys and not (
        allow_missing_metadata and set(item) == expected_item_keys - {metadata_key}
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "item_key_set",
            item=item,
        )

    item_id = item.get("id")
    call_id = item.get("call_id")
    call_id_is_valid = (
        isinstance(call_id, str)
        and bool(call_id)
        and call_id == call_id.strip()
    )
    item_id_match = (
        re.fullmatch(
            r"fc_([0-9a-f-]{36})(?:_(?:0|[1-9][0-9]*))?",
            item_id,
        )
        if isinstance(item_id, str)
        else None
    )
    canonical_item_id = (
        item_id_match is not None
        and _cursor_replay_is_canonical_uuid(item_id_match.group(1))
    )
    # Cursor tool events may preserve their opaque provider id in both fields.
    producer_coupled_item_id = (
        call_id_is_valid
        and isinstance(item_id, str)
        and item_id == f"fc_{call_id}"
    )
    if not canonical_item_id and not producer_coupled_item_id:
        return _cursor_replay_rejected(
            "stock_full_history",
            "id_shape",
            item=item,
        )

    metadata_present = "internal_chat_message_metadata_passthrough" in item
    metadata = item.get("internal_chat_message_metadata_passthrough")
    if metadata is None and (not allow_missing_metadata or metadata_present):
        return _cursor_replay_rejected(
            "stock_full_history",
            "metadata_shape",
            item=item,
        )
    if metadata is not None and (
        not isinstance(metadata, Mapping)
        or set(metadata) != {"turn_id"}
        or not _cursor_replay_is_canonical_uuid(metadata.get("turn_id"))
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "metadata_key_set"
            if isinstance(metadata, Mapping)
            else "metadata_shape",
            item=item,
        )

    name = item.get("name")
    namespace = item.get("namespace")
    if "namespace" in item and (
        not isinstance(namespace, str)
        or not namespace
        or namespace != namespace.strip()
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "function_namespace",
            item=item,
        )
    arguments = item.get("arguments")
    if (
        not isinstance(call_id, str)
        or not call_id
        or call_id != call_id.strip()
        or not isinstance(name, str)
        or not name
        or name != name.strip()
        or not isinstance(arguments, str)
    ):
        if not isinstance(call_id, str) or not call_id or call_id != call_id.strip():
            reason = "call_id_shape"
        elif not isinstance(name, str) or not name or name != name.strip():
            reason = "function_name"
        else:
            reason = "arguments_not_object"
        return _cursor_replay_rejected(
            "stock_full_history",
            reason,
            item=item,
        )
    try:
        parsed_arguments = json.loads(arguments)
    except (TypeError, ValueError):
        return _cursor_replay_rejected(
            "stock_full_history",
            "arguments_not_object",
            item=item,
        )
    if not isinstance(parsed_arguments, dict):
        return _cursor_replay_rejected(
            "stock_full_history",
            "arguments_not_object",
            item=item,
        )
    canonical_item = {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }
    if namespace is not None:
        canonical_item["namespace"] = namespace
    return _CursorReplayValidationResult(value=canonical_item)


def _cursor_replay_ohmypi_client_history_item(
    raw_item: Mapping[str, Any],
) -> Optional[_CursorReplayValidationResult]:
    """Accept Ohmypi client-managed history that Codex stock grammar rejects.

    Live Ohmypi tool continuations send ``{role, content}`` chat items and
    extra ``aawm_route_identity`` on typed function items, often without
    Codex ``id`` fields. After a Cursor tool turn the client also replays a
    ``type=reasoning`` blob with ``encrypted_content``. That ciphertext is
    Cursor-owned and must not go to native xAI; drop it and keep the
    self-contained call graph so the next in-alias candidate can resume.
    Unknown extras and provider-owned item types stay rejected.
    """

    item = dict(raw_item)
    keys = set(item)
    extras = keys & _OHMYPI_CLIENT_HISTORY_EXTRA_KEYS
    core = keys - extras
    item_type = item.get("type")
    message_core = core - {"status"}
    looks_like_message = message_core in (
        {"role", "content"},
        {"type", "role", "content"},
    ) and (
        "type" not in message_core or item_type == "message"
    )
    looks_like_function_call = (
        item_type == "function_call"
        and {"name", "arguments", "call_id"} <= core
        and core <= {"type", "id", "name", "arguments", "call_id", "namespace"}
        and (extras or "id" not in core)
    )
    looks_like_function_output = (
        item_type == "function_call_output"
        and {"call_id", "output"} <= core
        and core <= {"type", "id", "call_id", "output"}
        and (extras or "id" not in core)
    )
    looks_like_cursor_reasoning = (
        item_type == "reasoning" and core <= _OHMYPI_CURSOR_REASONING_CORE_KEYS
    )
    if extras and not (
        looks_like_message
        or looks_like_function_call
        or looks_like_function_output
        or looks_like_cursor_reasoning
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "item_key_set",
            item=item,
        )
    if looks_like_message:
        role = item.get("role")
        status = item.get("status")
        if role not in _OHMYPI_CLIENT_HISTORY_MESSAGE_ROLES or (
            "status" in item
            and (
                not isinstance(status, str)
                or status not in _OHMYPI_CLIENT_HISTORY_MESSAGE_STATUSES
            )
        ):
            return _cursor_replay_rejected(
                "stock_full_history",
                "message_role" if role not in _OHMYPI_CLIENT_HISTORY_MESSAGE_ROLES else "item_key_set",
                item=item,
            )
        content_text = _cursor_response_content_text(item.get("content"))
        if role == "user" and not content_text.strip():
            return _cursor_replay_rejected(
                "stock_full_history",
                "empty_user_text",
                item=item,
            )
        if not isinstance(item.get("content"), (str, list)) and not content_text:
            return _cursor_replay_rejected(
                "stock_full_history",
                "content_part_text_type",
                item=item,
            )
        return _CursorReplayValidationResult(
            value={"role": role, "content": content_text}
        )
    if looks_like_function_call:
        name = item.get("name")
        call_id = item.get("call_id")
        arguments = item.get("arguments")
        namespace = item.get("namespace")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(call_id, str)
            or not call_id.strip()
        ):
            return _cursor_replay_rejected(
                "stock_full_history",
                "function_call_fields",
                item=item,
            )
        if "namespace" in item and (
            not isinstance(namespace, str)
            or not namespace
            or namespace != namespace.strip()
        ):
            return _cursor_replay_rejected(
                "stock_full_history",
                "function_namespace",
                item=item,
            )
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        if not isinstance(arguments, str):
            return _cursor_replay_rejected(
                "stock_full_history",
                "arguments_not_object",
                item=item,
            )
        try:
            parsed_arguments = json.loads(arguments)
        except (TypeError, ValueError):
            return _cursor_replay_rejected(
                "stock_full_history",
                "arguments_not_object",
                item=item,
            )
        if not isinstance(parsed_arguments, dict):
            return _cursor_replay_rejected(
                "stock_full_history",
                "arguments_not_object",
                item=item,
            )
        canonical_item = {
            "type": "function_call",
            "call_id": call_id.strip(),
            "name": name.strip(),
            "arguments": arguments,
        }
        if namespace is not None:
            canonical_item["namespace"] = namespace
        return _CursorReplayValidationResult(value=canonical_item)
    if looks_like_function_output:
        call_id = item.get("call_id")
        output = item.get("output")
        if not isinstance(call_id, str) or not call_id.strip():
            return _cursor_replay_rejected(
                "stock_full_history",
                "call_id_shape",
                item=item,
            )
        if not isinstance(output, str):
            return _cursor_replay_rejected(
                "stock_full_history",
                "output_not_string",
                item=item,
            )
        return _CursorReplayValidationResult(
            value={
                "type": "function_call_output",
                "call_id": call_id.strip(),
                "output": output,
            }
        )
    if looks_like_cursor_reasoning:
        encrypted_content = item.get("encrypted_content")
        if not isinstance(encrypted_content, str) or not encrypted_content.strip():
            return _cursor_replay_rejected(
                "stock_full_history",
                "item_type",
                item=item,
            )
        summary = item.get("summary")
        if "summary" in item and not isinstance(summary, (list, str)):
            return _cursor_replay_rejected(
                "stock_full_history",
                "item_type",
                item=item,
            )
        item_id = item.get("id")
        if "id" in item and (
            not isinstance(item_id, str) or not item_id.strip()
        ):
            return _cursor_replay_rejected(
                "stock_full_history",
                "id_shape",
                item=item,
            )
        if isinstance(item_id, str) and item_id.strip().casefold().startswith(
            "rs_"
        ):
            return _cursor_replay_rejected(
                "stock_full_history",
                "item_type",
                item=item,
            )
        # Cursor-owned ciphertext cannot resume on native xAI. Drop it.
        return _CursorReplayValidationResult(value=_OHMYPI_SKIP_HISTORY_ITEM)
    return None


def _cursor_replay_retained_ohmypi_untyped_message_item(
    raw_item: Mapping[str, Any],
) -> _CursorReplayValidationResult:
    """Validate retained OMP role/content messages before text projection."""
    item = dict(raw_item)
    content = item.get("content")
    if isinstance(content, list):
        if not content:
            return _cursor_replay_rejected(
                "stock_full_history",
                "content_container",
                item=item,
            )
        expected_text_type = (
            "output_text" if item.get("role") == "assistant" else "input_text"
        )
        for part in content:
            if not isinstance(part, Mapping):
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "content_part_container",
                    item=item,
                )
            if set(part) != {"type", "text"}:
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "content_part_keys",
                    item=item,
                )
            part_type = part.get("type")
            if not isinstance(part_type, str) or part_type not in {
                expected_text_type,
                "text",
            }:
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "content_part_type",
                    item=item,
                )
            if not isinstance(part.get("text"), str):
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "content_part_text_type",
                    item=item,
                )
    elif not isinstance(content, str):
        return _cursor_replay_rejected(
            "stock_full_history",
            "content_container",
            item=item,
        )

    validated = _cursor_replay_ohmypi_client_history_item(item)
    if validated is None:
        return _cursor_replay_rejected(
            "stock_full_history",
            "item_type",
            item=item,
        )
    return validated


def _cursor_replay_stock_codex_full_history_input(  # noqa: PLR0915
    request_body: dict[str, Any],
) -> _CursorReplayValidationResult:
    """Accept only the bounded stock full-history replay grammar.

    The supported shape is one user-bearing history plus a bounded ordered
    set of known ``function_call`` items and matching completed
    ``function_call_output`` items with unique call IDs. The single-pair
    trailing call/output form remains accepted. Other stock history
    variants fail closed.
    """
    input_items = request_body.get("input")
    continuation_rejection = _cursor_replay_continuation_identifier_rejection(
        input_items,
        stage="stock_full_history",
    )
    if continuation_rejection is not None:
        return _CursorReplayValidationResult(
            value=None,
            rejection=continuation_rejection,
        )
    if not isinstance(input_items, list):
        return _cursor_replay_rejected(
            "stock_full_history",
            "input_container",
        )
    if (
        len(input_items) < 3
        or len(input_items) > _CURSOR_REPLAY_MAX_STOCK_INPUT_ITEMS
    ):
        return _cursor_replay_rejected(
            "stock_full_history",
            "input_item_count",
        )

    replayed_input: list[dict[str, Any]] = []
    saw_nonempty_user_message = False
    function_call_count = 0
    output_count = 0
    for item_index, raw_item in enumerate(input_items):
        if not isinstance(raw_item, Mapping):
            return _cursor_replay_rejected(
                "stock_full_history",
                "item_not_object",
                item_index=item_index,
                item=raw_item,
            )
        ohmypi_item = _cursor_replay_ohmypi_client_history_item(raw_item)
        if ohmypi_item is not None:
            if ohmypi_item.rejection is not None:
                rejection = ohmypi_item.rejection
                return _CursorReplayValidationResult(
                    value=None,
                    rejection=_cursor_replay_rejection(
                        "stock_full_history",
                        rejection.reason,
                        item_index=item_index,
                        item=raw_item,
                    ),
                )
            canonical_item = ohmypi_item.value
            if canonical_item is _OHMYPI_SKIP_HISTORY_ITEM:
                continue
            if not isinstance(canonical_item, dict):
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "item_not_object",
                    item_index=item_index,
                    item=raw_item,
                )
            canonical_type = canonical_item.get("type")
            if canonical_type is None and canonical_item.get("role") == "user":
                if bool(str(canonical_item.get("content") or "").strip()):
                    saw_nonempty_user_message = True
            elif canonical_type == "function_call":
                if function_call_count >= _CURSOR_REPLAY_MAX_STOCK_FUNCTION_CALLS:
                    return _cursor_replay_rejected(
                        "stock_full_history",
                        "function_call_count",
                        item_index=item_index,
                        item=raw_item,
                    )
                function_call_count += 1
            elif canonical_type == "function_call_output":
                output_count += 1
            replayed_input.append(canonical_item)
            continue
        item_type = raw_item.get("type")
        if item_type == "message":
            message_result = _cursor_replay_stock_codex_message_item(
                raw_item,
                allow_missing_metadata=True,
            )
            if message_result.rejection is not None:
                rejection = message_result.rejection
                return _CursorReplayValidationResult(
                    value=None,
                    rejection=_cursor_replay_rejection(
                        "stock_full_history",
                        rejection.reason,
                        item_index=item_index,
                        item=raw_item,
                    ),
                )
            message_item = message_result.value
            if message_item["role"] == "user" and bool(
                _cursor_response_content_text(message_item["content"]).strip()
            ):
                saw_nonempty_user_message = True
            replayed_input.append(message_item)
            continue
        if item_type == "function_call":
            if function_call_count >= _CURSOR_REPLAY_MAX_STOCK_FUNCTION_CALLS:
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "function_call_count",
                    item_index=item_index,
                    item=raw_item,
                )
            function_call_result = _cursor_replay_stock_codex_function_call_item(
                raw_item,
                allow_missing_metadata=True,
            )
            if function_call_result.rejection is not None:
                rejection = function_call_result.rejection
                return _CursorReplayValidationResult(
                    value=None,
                    rejection=_cursor_replay_rejection(
                        "stock_full_history",
                        rejection.reason,
                        item_index=item_index,
                        item=raw_item,
                    ),
                )
            function_call_item = function_call_result.value
            function_call_count += 1
            replayed_input.append(function_call_item)
            continue
        if item_type == "function_call_output":
            if set(raw_item) not in (
                {
                    "type",
                    "id",
                    "call_id",
                    "output",
                },
                {
                    "type",
                    "id",
                    "call_id",
                    "output",
                    "internal_chat_message_metadata_passthrough",
                },
            ):
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "item_key_set",
                    item_index=item_index,
                    item=raw_item,
                )
            output_result = _cursor_replay_function_call_output_items(
                {"input": [raw_item]},
                allow_missing_metadata=True,
            )
            if output_result.rejection is not None:
                rejection = output_result.rejection
                return _CursorReplayValidationResult(
                    value=None,
                    rejection=_cursor_replay_rejection(
                        "stock_full_history",
                        rejection.reason,
                        item_index=item_index,
                        item=raw_item,
                    ),
                )
            output_items = output_result.value
            if len(output_items) != 1:
                return _cursor_replay_rejected(
                    "stock_full_history",
                    "function_call_output_count",
                    item_index=item_index,
                    item=raw_item,
                )
            output_count += 1
            replayed_input.extend(output_items)
            continue
        return _cursor_replay_rejected(
            "stock_full_history",
            "item_type",
            item_index=item_index,
            item=raw_item,
        )

    if not saw_nonempty_user_message:
        return _cursor_replay_rejected(
            "stock_full_history",
            "empty_user_text",
        )
    if function_call_count < 1:
        return _cursor_replay_rejected(
            "stock_full_history",
            "function_call_count",
        )
    unresolved_result = _cursor_replay_unresolved_function_call_ids(
        replayed_input,
        stage="stock_full_history",
    )
    if unresolved_result.rejection is not None:
        return unresolved_result
    if unresolved_result.value != set():
        return _cursor_replay_rejected(
            "stock_full_history",
            "unresolved_call_id",
        )
    if output_count != function_call_count:
        return _cursor_replay_rejected(
            "stock_full_history",
            "function_call_output_count",
        )
    continuation_key = _cursor_replay_input_contains_cursor_continuation_identifier(
        replayed_input
    )
    if continuation_key is not None:
        return _cursor_replay_rejected(
            "stock_full_history",
            "cursor_continuation_identifier",
            item=continuation_key,
        )
    return _CursorReplayValidationResult(value=replayed_input)


def _cursor_replay_unresolved_function_call_ids(
    replayed_input: list[Any],
    *,
    stage: str = "stock_full_history",
) -> _CursorReplayValidationResult:
    seen_call_ids: set[str] = set()
    seen_output_ids: set[str] = set()
    unresolved_call_ids: set[str] = set()

    for item_index, item in enumerate(replayed_input):
        if not isinstance(item, dict):
            return _cursor_replay_rejected(
                stage,
                "item_not_object",
                item_index=item_index,
                item=item,
            )
        item_type = item.get("type")
        if item_type == "function_call":
            call_id = item.get("call_id")
            name = item.get("name")
            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or not isinstance(name, str)
                or not name.strip()
            ):
                return _cursor_replay_rejected(
                    stage,
                    "function_call_fields",
                    item_index=item_index,
                    item=item,
                )
            call_id = call_id.strip()
            if call_id in seen_call_ids:
                return _cursor_replay_rejected(
                    stage,
                    "call_graph",
                    item_index=item_index,
                    item=item,
                )
            item["call_id"] = call_id
            item["name"] = name.strip()
            seen_call_ids.add(call_id)
            unresolved_call_ids.add(call_id)
        elif item_type == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id.strip():
                return _cursor_replay_rejected(
                    stage,
                    "unresolved_call_id",
                    item_index=item_index,
                    item=item,
                )
            call_id = call_id.strip()
            if call_id in seen_output_ids or call_id not in unresolved_call_ids:
                return _cursor_replay_rejected(
                    stage,
                    "unresolved_call_id",
                    item_index=item_index,
                    item=item,
                )
            item["call_id"] = call_id
            seen_output_ids.add(call_id)
            unresolved_call_ids.remove(call_id)

    if not seen_call_ids:
        return _cursor_replay_rejected(stage, "function_call_count")
    if unresolved_call_ids:
        return _cursor_replay_rejected(stage, "unresolved_call_id")
    return _CursorReplayValidationResult(value=unresolved_call_ids)


def _cursor_replay_input_contains_cursor_continuation_identifier(
    value: Any,
    *,
    seen: Optional[set[int]] = None,
) -> Optional[str]:
    if seen is None:
        seen = set()
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in seen:
            return None
        seen.add(marker)
        continuation_fields = {
            field.casefold() for field in _CURSOR_CONTINUATION_FIELDS
        }
        for key, child in value.items():
            if (
                isinstance(key, str)
                and key.casefold() in continuation_fields
                and child is not None
            ):
                return key
            found = _cursor_replay_input_contains_cursor_continuation_identifier(
                child,
                seen=seen,
            )
            if found is not None:
                return found
        return None
    if isinstance(value, list):
        marker = id(value)
        if marker in seen:
            return None
        seen.add(marker)
        for child in value:
            found = _cursor_replay_input_contains_cursor_continuation_identifier(
                child,
                seen=seen,
            )
            if found is not None:
                return found
    return None


def _cursor_replay_continuation_identifier_rejection(
    value: Any,
    *,
    stage: str,
) -> Optional[_CursorReplayFreshDispatchReject]:
    continuation_key = _cursor_replay_input_contains_cursor_continuation_identifier(
        value
    )
    if continuation_key is None:
        return None
    return _cursor_replay_rejection(
        stage,
        "cursor_continuation_identifier",
        item={continuation_key: True},
    )


def _cursor_replay_canonicalize_stock_tool_search(
    tool: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    if set(tool) != {"description", "execution", "parameters", "type"}:
        return None
    if (
        tool.get("type") != "tool_search"
        or tool.get("execution") != "client"
        or not isinstance(tool.get("description"), str)
        or not tool["description"]
    ):
        return None

    parameters = tool.get("parameters")
    if not isinstance(parameters, Mapping):
        return None
    if set(parameters) != {
        "additionalProperties",
        "properties",
        "required",
        "type",
    }:
        return None
    if (
        parameters.get("type") != "object"
        or parameters.get("required") != ["query"]
        or parameters.get("additionalProperties") is not False
    ):
        return None

    properties = parameters.get("properties")
    if not isinstance(properties, Mapping) or set(properties) != {
        "limit",
        "query",
    }:
        return None
    for property_name, property_type in (
        ("query", "string"),
        ("limit", "number"),
    ):
        property_schema = properties.get(property_name)
        if (
            not isinstance(property_schema, Mapping)
            or set(property_schema) != {"description", "type"}
            or property_schema.get("type") != property_type
            or not isinstance(property_schema.get("description"), str)
            or not property_schema["description"]
        ):
            return None

    try:
        canonical_tool = json.loads(json.dumps(dict(tool)))
    except Exception:  # noqa: BLE001
        return None
    return (
        canonical_tool
        if isinstance(canonical_tool, dict) and canonical_tool == dict(tool)
        else None
    )


def _cursor_replay_canonicalize_stock_web_search(
    tool: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    if set(tool) != {"type", "external_web_access"}:
        return None
    if (
        tool.get("type") != "web_search"
        or not isinstance(tool.get("external_web_access"), bool)
    ):
        return None
    return dict(tool)


_CURSOR_REPLAY_NAMESPACE_ALLOWED_KEYS = frozenset(
    {"type", "name", "description", "tools"}
)
_CURSOR_REPLAY_NAMESPACE_CHILD_ALLOWED_KEYS = frozenset(
    {
        "type",
        "name",
        "description",
        "parameters",
        "strict",
        "defer_loading",
    }
)


def _cursor_replay_canonicalize_stock_namespace(
    tool: Mapping[str, Any],
    *,
    tool_adapter: Any,
) -> Optional[dict[str, Any]]:
    """Validate function namespaces when the SDK lacks a namespace variant."""
    if set(tool) - _CURSOR_REPLAY_NAMESPACE_ALLOWED_KEYS:
        return None
    if tool.get("type") != "namespace":
        return None

    raw_namespace_name = tool.get("name")
    if not isinstance(raw_namespace_name, str) or not raw_namespace_name.strip():
        return None

    description = tool.get("description")
    if description is not None and not isinstance(description, str):
        return None

    children = tool.get("tools")
    if not isinstance(children, list):
        return None

    seen_child_names: set[str] = set()
    for child in children:
        if not isinstance(child, Mapping):
            return None
        if set(child) - _CURSOR_REPLAY_NAMESPACE_CHILD_ALLOWED_KEYS:
            return None
        if child.get("type") != "function":
            return None

        raw_child_name = child.get("name")
        if not isinstance(raw_child_name, str) or not raw_child_name.strip():
            return None
        child_name = raw_child_name.strip()
        if child_name in seen_child_names:
            return None
        seen_child_names.add(child_name)

        if "defer_loading" in child and not isinstance(
            child["defer_loading"],
            bool,
        ):
            return None

        validation_child = dict(child)
        validation_child["name"] = child_name
        validation_child.pop("defer_loading", None)
        validation_child.setdefault("parameters", {})
        validation_child.setdefault("strict", None)
        try:
            validated_child = tool_adapter.validate_python(
                validation_child,
                strict=True,
            )
            canonical_child = json.loads(tool_adapter.dump_json(validated_child))
        except Exception:  # noqa: BLE001
            return None
        if canonical_child != validation_child:
            return None

    try:
        canonical_tool = json.loads(json.dumps(dict(tool)))
    except Exception:  # noqa: BLE001
        return None
    return (
        canonical_tool
        if isinstance(canonical_tool, dict) and canonical_tool == dict(tool)
        else None
    )


def _cursor_replay_provider_neutral_tools(
    replay_tools: Any,
) -> _CursorReplayValidationResult:
    if not isinstance(replay_tools, list):
        return _cursor_replay_rejected(
            "provider_neutral_tools",
            "tool_container",
        )

    try:
        from openai.types.responses.response_create_params import ToolParam
        from pydantic import TypeAdapter

        from litellm.llms.openai.responses.count_tokens.transformation import (
            OpenAICountTokensConfig,
        )

        tools = [
            dict(tool) if isinstance(tool, Mapping) else None
            for tool in replay_tools
        ]
        for tool_index, tool in enumerate(tools):
            if tool is None:
                return _cursor_replay_rejected(
                    "provider_neutral_tools",
                    "tool_item",
                    tool_index=tool_index,
                    tool=(
                        replay_tools[tool_index]
                        if tool_index < len(replay_tools)
                        else None
                    ),
                )
        transformed_tools = OpenAICountTokensConfig._transform_tools_for_responses_api(
            cast(list[dict[str, Any]], tools)
        )
        tool_adapter = TypeAdapter(ToolParam)
    except Exception:  # noqa: BLE001
        return _cursor_replay_rejected(
            "provider_neutral_tools",
            "tool_transform",
        )

    provider_neutral_tools: list[dict[str, Any]] = []
    for tool_index, (original_tool, transformed_tool) in enumerate(
        zip(tools, transformed_tools)
    ):
        original_tool_value = (
            replay_tools[tool_index]
            if tool_index < len(replay_tools)
            else original_tool
        )
        if not isinstance(original_tool, dict) or not isinstance(
            transformed_tool, dict
        ):
            return _cursor_replay_rejected(
                "provider_neutral_tools",
                "tool_item",
                tool_index=tool_index,
                tool=original_tool_value,
            )
        validation_tool = dict(transformed_tool)
        if validation_tool.get("type") == "function":
            function = original_tool.get("function")
            if function is not None:
                if (
                    set(original_tool) != {"type", "function"}
                    or not isinstance(function, Mapping)
                    or set(function)
                    - {"name", "description", "parameters", "strict"}
                ):
                    return _cursor_replay_rejected(
                        "provider_neutral_tools",
                        "tool_key_set",
                        tool_index=tool_index,
                        tool=original_tool,
                    )
            name = validation_tool.get("name")
            if not isinstance(name, str) or not name.strip():
                return _cursor_replay_rejected(
                    "provider_neutral_tools",
                    "tool_name",
                    tool_index=tool_index,
                    tool=original_tool,
                )
            validation_tool["name"] = name.strip()
            validation_tool.setdefault("parameters", {})
            validation_tool.setdefault("strict", None)
        if validation_tool.get("type") == "namespace":
            try:
                validated_tool = tool_adapter.validate_python(
                    validation_tool,
                    strict=True,
                )
                canonical_tool = json.loads(tool_adapter.dump_json(validated_tool))
            except Exception:  # noqa: BLE001
                canonical_tool = _cursor_replay_canonicalize_stock_namespace(
                    validation_tool,
                    tool_adapter=tool_adapter,
                )
                if canonical_tool is None:
                    return _cursor_replay_rejected(
                        "provider_neutral_tools",
                        "tool_validation",
                        tool_index=tool_index,
                        tool=original_tool,
                    )
        elif validation_tool.get("type") == "tool_search":
            canonical_tool = _cursor_replay_canonicalize_stock_tool_search(
                validation_tool
            )
            if canonical_tool is None:
                return _cursor_replay_rejected(
                    "provider_neutral_tools",
                    "tool_validation",
                    tool_index=tool_index,
                    tool=original_tool,
                )
        elif "external_web_access" in validation_tool:
            canonical_tool = _cursor_replay_canonicalize_stock_web_search(
                validation_tool
            )
            if canonical_tool is None:
                return _cursor_replay_rejected(
                    "provider_neutral_tools",
                    "tool_validation",
                    tool_index=tool_index,
                    tool=original_tool,
                )
        else:
            try:
                validated_tool = tool_adapter.validate_python(
                    validation_tool,
                    strict=True,
                )
                canonical_tool = json.loads(tool_adapter.dump_json(validated_tool))
            except Exception:  # noqa: BLE001
                reason = (
                    "tool_type_validation"
                    if not isinstance(validation_tool.get("type"), str)
                    or not validation_tool.get("type", "").strip()
                    else "tool_validation"
                )
                return _cursor_replay_rejected(
                    "provider_neutral_tools",
                    reason,
                    tool_index=tool_index,
                    tool=original_tool,
                )
        if canonical_tool != validation_tool:
            return _cursor_replay_rejected(
                "provider_neutral_tools",
                "tool_canonical_mismatch",
                tool_index=tool_index,
                tool=original_tool,
            )
        try:
            provider_neutral_tools.append(copy.deepcopy(original_tool))
        except Exception:  # noqa: BLE001
            return _cursor_replay_rejected(
                "provider_neutral_tools",
                "tool_copy_failure",
                tool_index=tool_index,
                tool=original_tool,
            )
    return _CursorReplayValidationResult(value=provider_neutral_tools)


def _cursor_replay_build_stored_history_input(
    replay_state: dict[str, Any],
    request_body: dict[str, Any],
) -> _CursorReplayValidationResult:
    messages = replay_state.get("messages")
    if not isinstance(messages, list):
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "messages_container",
        )
    messages_continuation_rejection = (
        _cursor_replay_continuation_identifier_rejection(
            messages,
            stage="fresh_body_copy",
        )
    )
    if messages_continuation_rejection is not None:
        return _CursorReplayValidationResult(
            value=None,
            rejection=messages_continuation_rejection,
        )
    if not messages:
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "messages_empty",
        )
    if any(
        str(_cursor_as_mapping(message).get("role") or "").strip().lower()
        not in {"system", "developer", "user", "assistant", "tool"}
        for message in messages
    ):
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "message_role",
        )
    if not any(
        str(_cursor_as_mapping(message).get("role") or "").strip().lower()
        == "user"
        and bool(
            _cursor_response_content_text(
                _cursor_as_mapping(message).get("content")
            ).strip()
        )
        for message in messages
    ):
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "empty_user_text",
        )
    try:
        from litellm.llms.openai.responses.count_tokens.transformation import (
            OpenAICountTokensConfig,
        )

        replayed_input, instructions = (
            OpenAICountTokensConfig.messages_to_responses_input(messages)
        )
    except Exception:  # noqa: BLE001
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "message_conversion",
        )
    if not isinstance(replayed_input, list):
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "replayed_input_container",
        )
    # The shared chat converter predates namespace tools. Restore the qualified
    # identity from the validated stored calls without changing that converter.
    namespaces = {
        call.get("id"): call["namespace"]
        for message in messages
        for call in message.get("tool_calls") or []
        if isinstance(call, dict) and "namespace" in call
    }
    if any(
        not isinstance(namespace, str)
        or not namespace
        or namespace != namespace.strip()
        for namespace in namespaces.values()
    ):
        return _cursor_replay_rejected(
            "fresh_body_copy",
            "function_namespace",
        )
    for item in replayed_input:
        if item.get("type") == "function_call" and item.get("call_id") in namespaces:
            item["namespace"] = namespaces[item["call_id"]]

    # Stored history can end with an unresolved call because the current
    # request carries its outputs. Merge those outputs before the sole
    # authoritative closed-graph check.
    output_result = _cursor_replay_function_call_output_items(request_body)
    if output_result.rejection is not None:
        return output_result
    combined_input = [*replayed_input, *output_result.value]
    graph_result = _cursor_replay_unresolved_function_call_ids(
        combined_input,
        stage="fresh_body_copy",
    )
    if graph_result.rejection is not None:
        return graph_result
    return _CursorReplayValidationResult(
        value={
            "input": combined_input,
            "instructions": instructions,
            "tools": replay_state.get("tools"),
        }
    )


def _build_cursor_replay_safe_fresh_dispatch_body_result(  # noqa: PLR0915
    request_body: Any,
    *,
    continuation_exc: Optional[BaseException] = None,
) -> _CursorReplayFreshDispatchBuildResult:
    global _CURSOR_REPLAY_VALIDATION_RUN_COUNT
    global _CURSOR_REPLAY_RECEIPT_REUSE_COUNT
    if not isinstance(request_body, dict):
        _invalidate_cursor_replay_request_receipt()
        return _cursor_replay_build_rejected(
            "fresh_body_copy",
            "request_body_shape",
        )
    existing_receipt = _get_cursor_replay_request_receipt(request_body)
    if existing_receipt is not None:
        _CURSOR_REPLAY_RECEIPT_REUSE_COUNT += 1
        return _CursorReplayFreshDispatchBuildResult(
            body=request_body,
            receipt=existing_receipt,
        )
    _CURSOR_REPLAY_VALIDATION_RUN_COUNT += 1

    input_continuation_rejection = (
        _cursor_replay_continuation_identifier_rejection(
            request_body.get("input"),
            stage="fresh_body_copy",
        )
    )
    if input_continuation_rejection is not None:
        return _CursorReplayFreshDispatchBuildResult(
            body=None,
            rejection=input_continuation_rejection,
        )

    replay_state = getattr(
        continuation_exc,
        _CURSOR_REPLAY_STATE_FIELD,
        None,
    )
    registry_state: Optional[dict[str, Any]] = None
    replayed_input: Optional[list[dict[str, Any]]] = None
    instructions: Optional[str] = None
    replay_tools_source: Any = None
    if not isinstance(replay_state, dict):
        previous_response_id = request_body.get("previous_response_id")
        if isinstance(previous_response_id, str) and previous_response_id:
            try:
                registry_state = _peek_cursor_replay_state(previous_response_id)
            except Exception:  # noqa: BLE001
                return _cursor_replay_build_rejected(
                    "fresh_body_copy",
                    "replay_state_lookup",
                )
            replay_state = _cursor_replay_state_snapshot(registry_state)
            if replay_state is None:
                return _cursor_replay_build_rejected(
                    "fresh_body_copy",
                    "replay_state_copy",
                )
        elif (
            previous_response_id is None
            and (
                getattr(
                    continuation_exc,
                    _CURSOR_SESSION_CONTINUATION_FAILURE_MARKER,
                    False,
                )
                or getattr(
                    continuation_exc,
                    _CURSOR_RETAINED_TRANSPORT_FAILURE_MARKER,
                    False,
                )
            )
        ):
            full_history_result = _cursor_replay_stock_codex_full_history_input(
                request_body
            )
            if full_history_result.rejection is not None:
                return _CursorReplayFreshDispatchBuildResult(
                    body=None,
                    rejection=full_history_result.rejection,
                )
            replayed_input = full_history_result.value
            replay_tools_source = request_body.get("tools")
        else:
            return _cursor_replay_build_rejected(
                "fresh_body_copy",
                "missing_replay_state",
            )
    if replayed_input is None:
        if not isinstance(replay_state, dict):
            return _cursor_replay_build_rejected(
                "fresh_body_copy",
                "invalid_replay_state",
            )
        if replay_state.get("retained_session") is not None:
            return _cursor_replay_build_rejected(
                "fresh_body_copy",
                "retained_session_present",
            )
        if replay_state.get("continuation_outcome") is not None:
            return _cursor_replay_build_rejected(
                "fresh_body_copy",
                "missing_replay_state",
            )

        stored_history_result = _cursor_replay_build_stored_history_input(
            replay_state,
            request_body,
        )
        if stored_history_result.rejection is not None:
            return _CursorReplayFreshDispatchBuildResult(
                body=None,
                rejection=stored_history_result.rejection,
            )
        stored_history = stored_history_result.value
        replayed_input = stored_history["input"]
        instructions = stored_history["instructions"]
        replay_tools_source = stored_history["tools"]

    final_graph_result = _cursor_replay_unresolved_function_call_ids(
        replayed_input or [],
        stage="fresh_body_copy",
    )
    if final_graph_result.rejection is not None:
        return _CursorReplayFreshDispatchBuildResult(
            body=None,
            rejection=final_graph_result.rejection,
        )

    replay_tools_result = _cursor_replay_provider_neutral_tools(replay_tools_source)
    if replay_tools_result.rejection is not None:
        return _CursorReplayFreshDispatchBuildResult(
            body=None,
            rejection=replay_tools_result.rejection,
        )
    replay_tools = replay_tools_result.value

    try:
        fresh_body = copy.deepcopy(request_body)
        fresh_body["input"] = replayed_input
        fresh_body["tools"] = replay_tools
    except Exception:  # noqa: BLE001
        return _cursor_replay_build_rejected(
            "fresh_body_copy",
            "copy_failure",
        )
    for field in _CURSOR_CONTINUATION_FIELDS:
        fresh_body.pop(field, None)
    if instructions is not None:
        fresh_body["instructions"] = instructions
    continuation_key = _cursor_replay_input_contains_cursor_continuation_identifier(
        fresh_body
    )
    if continuation_key is not None:
        return _cursor_replay_build_rejected(
            "fresh_body_copy",
            "cursor_continuation_identifier",
            item=continuation_key,
        )

    if registry_state is not None:
        previous_response_id = request_body.get("previous_response_id")
        if isinstance(previous_response_id, str) and previous_response_id:
            _consume_cursor_replay_state(
                previous_response_id,
                expected_state=registry_state,
                close_retained_session=False,
            )
    receipt = _bind_cursor_replay_request_receipt(
        fresh_body,
        history=replayed_input,
        tools=replay_tools,
        call_graph=final_graph_result.value,
    )
    return _CursorReplayFreshDispatchBuildResult(body=fresh_body, receipt=receipt)


def _build_cursor_replay_safe_fresh_dispatch_body(
    request_body: Any,
    *,
    continuation_exc: Optional[BaseException] = None,
    rejection_diagnostic_out: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    if rejection_diagnostic_out is not None:
        rejection_diagnostic_out.clear()
    result = _build_cursor_replay_safe_fresh_dispatch_body_result(
        request_body,
        continuation_exc=continuation_exc,
    )
    if (
        rejection_diagnostic_out is not None
        and result.rejection is not None
    ):
        rejection_diagnostic_out[
            _CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD
        ] = result.rejection.to_dict()
    return result.body


def _responses_input_to_cursor_messages(  # noqa: PLR0915
    request_body: dict[str, Any],
    *,
    prior_messages: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Translate one Responses request, including a tool continuation."""
    response_schema = _cursor_auto_review_response_schema(request_body)
    if response_schema is not None:
        request_body = _append_cursor_auto_review_schema_instruction(
            request_body,
            schema=response_schema,
        )
    messages = copy.deepcopy(prior_messages or [])
    instructions = request_body.get("instructions")
    if instructions and not prior_messages:
        messages.append(
            {
                "role": "system",
                "content": _cursor_response_content_text(instructions),
            }
        )

    function_calls: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "assistant":
            _remember_cursor_message_tool_calls(
                message.get("tool_calls") or message.get("toolCalls"),
                function_calls,
            )
    saw_function_call_output = False
    last_item_was_user = False
    input_items = _cursor_response_input_items(request_body)

    for item_index, raw_item in enumerate(input_items):
        if isinstance(raw_item, str):
            messages.append({"role": "user", "content": raw_item})
            last_item_was_user = bool(raw_item)
            continue
        item = _cursor_as_mapping(raw_item)
        if not item:
            raise _CursorRequestSchemaError(
                "Cursor Agent received an unsupported empty input item.",
                reason="item_not_object",
                category="request_shape",
                object_type="unknown",
                item_index=item_index,
                item=item,
            )
        item_type = str(item.get("type") or "")
        role = str(item.get("role") or "")

        if item_type in {"function_call", "mcp_call"}:
            messages.append(
                _cursor_function_call_message(
                    item,
                    function_calls,
                    item_index=item_index,
                )
            )
            last_item_was_user = False
            continue

        if item_type in {"function_call_output", "mcp_call_output"}:
            messages.append(
                _cursor_tool_result_message(
                    item,
                    function_calls,
                    item_index=item_index,
                )
            )
            saw_function_call_output = True
            last_item_was_user = False
            continue

        if role == "tool":
            messages.append(
                _cursor_tool_result_message(
                    item,
                    function_calls,
                    item_index=item_index,
                )
            )
            saw_function_call_output = True
            last_item_was_user = False
            continue

        if item_type in {"reasoning", "computer_call", "computer_call_output"}:
            last_item_was_user = False
            continue

        message = _cursor_message_input_item(item, function_calls)
        if message is not None:
            messages.append(message)
            last_item_was_user = message["role"] == "user" and bool(
                message["content"]
            )
            continue

        raise _CursorRequestSchemaError(
            f"Cursor Agent received unsupported Responses input type: {item_type or role or 'unknown'}.",
            reason="item_type",
            category="request_shape",
            object_type="object",
            item_index=item_index,
            item=item,
        )

    # A tool result is a continuation of the interrupted Cursor turn.
    if saw_function_call_output and not last_item_was_user:
        original_user_text = _cursor_original_user_text(messages)
        if not original_user_text:
            if str(request_body.get("previous_response_id") or "").strip():
                _raise_cursor_session_continuation_unavailable(
                    previous_response_id=str(
                        request_body.get("previous_response_id")
                    ),
                )
            _raise_cursor_session_continuation_unavailable()
        continuation_message = {
            "role": "user",
            "content": original_user_text,
            _CURSOR_TOOL_CONTINUATION_CUE_MARKER: True,
        }
        messages.append(continuation_message)
    if not messages:
        messages.append({"role": "user", "content": ""})
    if response_schema is not None and not prior_messages:
        _append_cursor_auto_review_active_user_instruction(
            messages,
            _cursor_auto_review_active_user_instruction(response_schema),
        )
    return messages


def _cursor_messages_with_result_tool_calls(
    messages: list[dict[str, Any]],
    tool_calls: list[Any],
    assistant_text: Any = None,
) -> list[dict[str, Any]]:
    replay_messages = copy.deepcopy(messages)
    _validate_cursor_returned_tool_calls(tool_calls)
    if replay_messages and replay_messages[-1].get(
        _CURSOR_TOOL_CONTINUATION_CUE_MARKER
    ):
        replay_messages.pop()
    function_calls: dict[str, str] = {}
    for message in replay_messages:
        if message.get("role") == "assistant":
            _remember_cursor_message_tool_calls(
                message.get("tool_calls") or message.get("toolCalls"),
                function_calls,
            )
    if isinstance(assistant_text, str) and assistant_text:
        replay_messages.append(
            {
                "role": "assistant",
                "content": assistant_text,
            }
        )
    for tool_call in tool_calls:
        replay_messages.append(
            _cursor_function_call_message(tool_call, function_calls)
        )
    return replay_messages


def _cursor_original_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        text = _cursor_response_content_text(message.get("content")).strip()
        if text:
            return text
    return ""


def _cursor_responses_response_body(
    *,
    model: str,
    result: Any,
) -> dict[str, Any]:
    response_id = f"resp_{uuid.uuid4().hex}"
    output: list[dict[str, Any]] = []
    if result.text:
        output.append(
            {
                "id": f"msg_{response_id}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": result.text,
                        "annotations": [],
                    }
                ],
            }
        )
    for tool_call in result.tool_calls:
        output.append(
            {
                "id": str(tool_call.get("id") or f"fc_{tool_call['call_id']}"),
                "type": "function_call",
                "status": "completed",
                "call_id": str(tool_call["call_id"]),
                "name": str(tool_call["name"]),
                "arguments": str(tool_call.get("arguments") or "{}"),
            }
        )
    body: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": model,
        "output": output,
        "output_text": result.text,
    }
    if result.usage:
        body["usage"] = dict(result.usage)
    if result.provider_metadata:
        body["provider_specific_fields"] = dict(result.provider_metadata)
    return body


def _responses_body_for_fake_stream(responses_api_response: Any) -> dict[str, Any]:
    serialize = globals().get("_serialize_responses_adapter_response")
    if callable(serialize):
        try:
            loaded = json.loads(serialize(responses_api_response))
        except (TypeError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            return loaded
    if isinstance(responses_api_response, dict):
        return dict(responses_api_response)
    dump = getattr(responses_api_response, "model_dump", None)
    payload = dump(mode="json") if callable(dump) else None
    return payload if isinstance(payload, dict) else {}


def _codex_nvidia_completion_adapter_response(
    *,
    completion_response: Any,
    upstream_model: str,
    custom_llm_provider: str,
    litellm_metadata: Payload,
    request_input: Any,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    prepared_request_body: Payload,
    client_requested_stream: bool,
    fake_stream: bool,
) -> Response:
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    if client_requested_stream:
        if fake_stream and getattr(completion_response, "choices", None) is not None:
            responses_api_response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                chat_completion_response=completion_response,
                request_input=request_input,
                responses_api_request=responses_api_request,
            )
            response_body = _responses_body_for_fake_stream(responses_api_response)
            fake_stream_body = (
                prepared_request_body
                if isinstance(prepared_request_body, dict)
                else (
                    {"litellm_metadata": litellm_metadata}
                    if isinstance(litellm_metadata, dict)
                    else None
                )
            )
            return StreamingResponse(
                _responses_sse_from_repaired_response_body(
                    response_body,
                    request_body=fake_stream_body,
                ),
                media_type="text/event-stream",
            )
        return StreamingResponse(
            _responses_sse_from_iterator(
                LiteLLMCompletionStreamingIterator(
                    model=upstream_model,
                    litellm_custom_stream_wrapper=completion_response,
                    request_input=request_input,
                    responses_api_request=responses_api_request,
                    custom_llm_provider=custom_llm_provider,
                    litellm_metadata=litellm_metadata,
                )
            ),
            media_type="text/event-stream",
        )

    responses_api_response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        chat_completion_response=completion_response,
        request_input=request_input,
        responses_api_request=responses_api_request,
    )
    return _build_responses_response_from_adapter_response(
        responses_api_response,
        request_body=(
            prepared_request_body
            if isinstance(prepared_request_body, dict)
            else (
                {"litellm_metadata": litellm_metadata}
                if isinstance(litellm_metadata, dict)
                else None
            )
        ),
    )


def _validate_cursor_result_and_consume_replay_state(
    *,
    result: Any,
    previous_response_id: Any,
    replay_state: Optional[dict[str, Any]],
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectError

    try:
        result.validate_terminal()
        if result.exec_server_messages and not (
            result.tool_calls or result.text or result.turn_ended
        ):
            raise CursorConnectError(
                "Cursor Agent returned execServerMessage without a replayable "
                "tool-call event; the bounded fresh-Run continuation bridge "
                "cannot represent that server message.",
                status_code=502,
            )
        if not result.tool_calls and not result.text and not result.turn_ended:
            raise CursorConnectError(
                "Cursor Agent Connect completed without text, a function call, or turnEnded.",
                status_code=502,
            )
    except Exception as exc:
        if (
            isinstance(previous_response_id, str)
            and replay_state is not None
            and not _cursor_replay_failure_is_transient(exc)
        ):
            _consume_cursor_replay_state(
                previous_response_id,
                expected_state=replay_state,
            )
        raise

    if isinstance(previous_response_id, str) and replay_state is not None:
        _consume_cursor_replay_state(
            previous_response_id,
            expected_state=replay_state,
        )


def _refine_codex_collaboration_wait_timeout_schema(
    request_body: dict[str, Any],
    *,
    adapter_model: str,
) -> None:
    """Refine a derived build/restoration body, never canonical replay input."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.tool_call_restore import (
        _advertised_namespace_tool_argument_schemas,
        _advertised_namespace_tool_function_adapter_map,
    )
    from litellm.proxy.pass_through_endpoints.aawm_request_policy.codex_tool_policy import (
        _catalog_namespace_adapter_key,
        _namespace_child_name_allowed,
    )

    namespace_by_name = _advertised_namespace_tool_function_adapter_map(
        request_body,
        adapter_model=adapter_model,
    )
    argument_schemas = _advertised_namespace_tool_argument_schemas(request_body)
    for (tool_name, key_namespace), advertised_namespace in namespace_by_name.items():
        # Cohere's explicit map stores wire names as values; the namespace is
        # still carried by the source identity key.
        namespace = (
            key_namespace if key_namespace is not None else advertised_namespace
        )
        if (
            _catalog_namespace_adapter_key(namespace) != "collaboration"
            or not _namespace_child_name_allowed(tool_name, {"wait_agent"})
        ):
            continue
        wait_schema = argument_schemas.get((tool_name, namespace), {})
        wait_properties = wait_schema.get("properties")
        if isinstance(wait_properties, dict):
            timeout_schema = wait_properties.get("timeout_ms")
            if (
                isinstance(timeout_schema, dict)
                and timeout_schema.get("type") == "number"
            ):
                # Stock Codex advertises number but deserializes this field as i64.
                timeout_schema["type"] = "integer"


async def _perform_codex_auto_agent_cursor_agent_request(  # noqa: PLR0915
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    candidate: dict[str, Any],
    candidate_body: dict[str, Any],
    target_url: str,
    api_key: Optional[str],
    forward_headers: bool,
) -> Response:
    """Execute a Codex Responses request through Cursor Agent Connect."""
    _ = (
        endpoint,
        fastapi_response,
        user_api_key_dict,
        target_url,
        api_key,
        forward_headers,
    )
    from datetime import UTC, datetime

    from fastapi.responses import Response, StreamingResponse

    from litellm.llms.cursor_agent.common_utils import (
        build_run_request,
        run_url,
    )
    from litellm.llms.cursor_agent.connect import (
        CursorAgentConnectClient,
        CursorConnectError,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
        _responses_sse_from_repaired_response_body,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.anthropic_adapter_calls import (
        _build_adapted_route_rollup_kwargs,
        _emit_adapted_route_access_log,
        _record_adapted_completed_route_rollup_turn,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.tool_call_restore import (
        _restore_adapted_namespace_tool_calls_in_response_body,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
        close_retained_session_once,
        transfer_or_close_retained_session,
    )
    from litellm.proxy.pass_through_endpoints.aawm_request_policy.codex_tool_policy import (
        _adapt_codex_namespace_tools_to_functions_from_request_body,
    )

    if candidate.get("route_family") != "codex_cursor_agent_aiserver_adapter":
        raise ValueError(
            "Cursor Agent Codex candidates require "
            "codex_cursor_agent_aiserver_adapter."
        )

    started_at = datetime.now(UTC)
    request_body = dict(candidate_body)
    cursor_observation_enabled = _cursor_observation_enabled(
        request=request,
        request_body=request_body,
    )
    cursor_auto_review_alias = _cursor_auto_review_alias_from_request_body(request_body)
    litellm_metadata = request_body.get("litellm_metadata")
    rollup_kwargs = _build_adapted_route_rollup_kwargs(
        litellm_metadata if isinstance(litellm_metadata, dict) else {}
    )

    async def record_cursor_result(body: dict[str, Any]) -> None:
        # Connect returns a completed Responses body even when the client
        # requested SSE. Report it once, before rendering either wire format.
        from litellm.integrations.aawm_session_history.waits import claim_request_call_id
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.request_metadata import (
            _extract_auto_agent_alias_session_id,
        )

        metadata = dict(rollup_kwargs["litellm_params"]["metadata"])
        metadata["passthrough_route_family"] = candidate["route_family"]
        session_id = _extract_auto_agent_alias_session_id(request, request_body)
        if session_id:
            metadata["session_id"] = session_id
        proxy_request = _completion_adapter_proxy_server_request(
            request=request,
            body=request_body,
            litellm_metadata=metadata,
        )
        call_id = claim_request_call_id(str(uuid.uuid4()))
        kwargs = {
            "model": body["model"],
            "custom_llm_provider": "cursor_agent",
            "call_type": "pass_through_endpoint",
            "litellm_call_id": call_id,
            "litellm_trace_id": metadata.get("trace_id") or call_id,
            "litellm_params": {
                "custom_llm_provider": "cursor_agent",
                "metadata": metadata,
                "proxy_server_request": proxy_request,
            },
        }
        logging_obj = Logging(
            model=body["model"],
            messages=messages,
            stream=False,
            call_type="pass_through_endpoint",
            start_time=started_at,
            litellm_call_id=call_id,
            function_id="cursor_agent",
            kwargs=kwargs,
        )
        logging_obj.model_call_details.update(kwargs)
        await logging_obj.async_success_handler(
            result=body,
            start_time=started_at,
            end_time=datetime.now(UTC),
            cache_hit=False,
        )

    candidate_api_base = candidate.get("api_base")
    cursor_url = run_url(
        str(candidate_api_base)
        if isinstance(candidate_api_base, str) and candidate_api_base.strip()
        else None
    )
    _emit_adapted_route_access_log(
        request=request,
        target_url=cursor_url,
        request_body=request_body,
        rollup_kwargs=rollup_kwargs,
        adapter_label="Cursor Agent",
    )
    input_continuation_key = (
        _cursor_replay_input_contains_cursor_continuation_identifier(
            request_body.get("input")
        )
    )
    if input_continuation_key is not None:
        raise _CursorRequestSchemaError(
            (
                "Cursor Agent request input contains unsupported nested "
                f"continuation identifier {input_continuation_key!r}."
            ),
            reason="cursor_continuation_identifier",
            category="request_shape",
            object_type="object",
            item={input_continuation_key: True},
        )
    replay_state: Optional[dict[str, Any]] = None
    owner_scope = _cursor_retained_owner_scope(request)
    cursor_tool_outputs = _cursor_function_call_outputs(request_body)
    full_history_continuation = False
    previous_response_id = request_body.get("previous_response_id")
    if isinstance(previous_response_id, str) and previous_response_id:
        replay_state = _peek_cursor_replay_state(previous_response_id)
        stored_scope = replay_state.get("owner_scope")
        if stored_scope is not None and stored_scope != owner_scope:
            raise CursorConnectError(
                "Cursor Agent retained continuation owner does not match.",
                status_code=409,
            )
    elif previous_response_id is None and cursor_tool_outputs:
        try:
            matched = _find_cursor_full_history_retained_state(
                request_body,
                owner_scope=owner_scope,
            )
        except CursorConnectError as exc:
            _emit_cursor_retained_history_rejection_diagnostic(
                request=request,
                diagnostic=getattr(
                    exc,
                    _CURSOR_RETAINED_HISTORY_REJECTION_FIELD,
                    None,
                ),
            )
            raise
        if matched is not None:
            previous_response_id, replay_state, cursor_tool_outputs = matched
            full_history_continuation = True
    stored_messages = (
        replay_state.get("messages")
        if isinstance(replay_state, dict)
        else None
    )
    stored_messages_continuation_key = (
        _cursor_replay_input_contains_cursor_continuation_identifier(
            stored_messages
        )
    )
    if stored_messages_continuation_key is not None:
        raise _CursorRequestSchemaError(
            (
                "Cursor Agent stored messages contain unsupported nested "
                f"continuation identifier {stored_messages_continuation_key!r}."
            ),
            reason="cursor_continuation_identifier",
            category="request_shape",
            object_type="object",
            item={stored_messages_continuation_key: True},
        )
    request_tools = request_body.get("tools")
    if not isinstance(request_tools, list) and isinstance(replay_state, dict):
        request_tools = replay_state.get("tools")
    adapter_model = str(candidate.get("model") or request_body.get("model") or "")
    restoration_request_body = copy.deepcopy(request_body)
    if (
        not isinstance(restoration_request_body.get("tools"), list)
        and isinstance(request_tools, list)
    ):
        restoration_request_body["tools"] = copy.deepcopy(request_tools)
    _refine_codex_collaboration_wait_timeout_schema(
        restoration_request_body,
        adapter_model=adapter_model,
    )

    retained_session = (
        replay_state.get("retained_session")
        if isinstance(replay_state, dict)
        else None
    )
    _maybe_raise_cursor_tool_output_without_retained_session(
        cursor_tool_outputs=cursor_tool_outputs,
        previous_response_id=(
            previous_response_id
            if isinstance(previous_response_id, str)
            else None
        ),
        replay_state=replay_state if isinstance(replay_state, dict) else None,
        retained_session=retained_session,
    )

    safe_registry_pending_call_ids: list[str] = []
    if cursor_observation_enabled:
        try:
            if previous_response_id is None and not cursor_tool_outputs:
                continuation_branch = "fresh_dispatch"
            elif full_history_continuation:
                continuation_branch = "full_history_retained"
            else:
                continuation_branch = "explicit_id"
            registry_pending_call_ids = (
                replay_state.get("pending_call_ids")
                if isinstance(replay_state, dict)
                else []
            )
            if isinstance(registry_pending_call_ids, list):
                safe_registry_pending_call_ids = [
                    _cursor_replay_safe_diagnostic_token(item) or "other"
                    for item in registry_pending_call_ids[
                        :_CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS
                    ]
                ]
            matched_response_id = (
                previous_response_id if full_history_continuation else None
            )
            owner_cache_key = owner_scope[0] if owner_scope is not None else ""
            payload: dict[str, Any] = {
                "phase": "continuation_branch",
                "continuation_branch": continuation_branch,
                "owner_cache_key_fingerprint": (
                    _cursor_observation_fingerprint(owner_cache_key)
                ),
                "owner_scope_present": owner_scope is not None,
                "owner_id_present": owner_scope is not None
                and bool(owner_scope[1]),
                "previous_response_id": _cursor_replay_safe_diagnostic_token(
                    previous_response_id
                ),
                "matched_response_id": _cursor_replay_safe_diagnostic_token(
                    matched_response_id
                ),
                "registry_pending_call_ids": safe_registry_pending_call_ids,
                "registry_continuation_outcome": (
                    replay_state.get("continuation_outcome")
                    if isinstance(replay_state, dict)
                    else None
                ),
            }
            _emit_cursor_observation_payload(request=request, payload=payload)
        except Exception:
            pass

    messages = _responses_input_to_cursor_messages(
        request_body,
        prior_messages=(
            replay_state.get("messages")
            if isinstance(replay_state, dict)
            and isinstance(replay_state.get("messages"), list)
            and not full_history_continuation
            else None
        ),
    )
    optional_params: dict[str, Any] = {}
    if retained_session is not None:
        _consume_cursor_replay_state(
            previous_response_id,
            expected_state=replay_state,
            close_retained_session=False,
        )
        _record_cursor_replay_outcome(previous_response_id, replay_state, "claimed")
        # CURSOR-035 leftover handoff (distinct from archived CURSOR-016).
        transferred = False
        try:
            if cursor_observation_enabled:
                try:
                    payload: dict[str, Any] = {
                        "phase": "continuation_pre_dispatch",
                        **_cursor_observation_tool_output_evidence(
                            cursor_tool_outputs
                        ),
                        "messages_length": len(messages),
                        "cue_marker_on_last_message": bool(
                            messages
                            and isinstance(messages[-1], Mapping)
                            and _CURSOR_TOOL_CONTINUATION_CUE_MARKER
                            in messages[-1]
                        ),
                    }
                    _emit_cursor_observation_payload(
                        request=request,
                        payload=payload,
                    )
                except Exception:
                    pass
            try:
                retained_session._observation_enabled_for_request = (
                    cursor_observation_enabled
                )
            except Exception:
                pass
            result = await retained_session.continue_with_tool_outputs(
                cursor_tool_outputs
            )
            _emit_cursor_auto_review_result_diagnostic(
                request=request,
                request_body=request_body,
                result=result,
            )
            if cursor_observation_enabled:
                try:
                    result_tool_call_ids = [
                        item.get("call_id")
                        for item in result.tool_calls
                        if isinstance(item, Mapping)
                    ]
                    payload = {
                        "phase": "continuation_success",
                        "outcome": "success",
                        **_cursor_observation_result_evidence(result),
                        "retained_session_evidence": (
                            _cursor_observation_session_evidence(retained_session)
                        ),
                        "can_continue_after_result": bool(
                            retained_session.can_continue
                        ),
                        "reexposed_call_ids": [
                            token
                            for call_id in result_tool_call_ids[
                                :_CURSOR_OBSERVATION_MAX_TOOL_OUTPUTS
                            ]
                            if (
                                token := _cursor_replay_safe_diagnostic_token(
                                    call_id
                                )
                            )
                            is not None
                            and token in safe_registry_pending_call_ids
                        ],
                    }
                    _emit_cursor_observation_payload(
                        request=request,
                        payload=payload,
                    )
                except Exception:
                    pass
            if cursor_auto_review_alias is not None and result.tool_calls:
                raise _CursorPostEgressOutputError(
                    "Cursor auto-review returned executable tool calls; "
                    "review decisions must be text-only."
                )
            _validate_cursor_result_and_consume_replay_state(
                result=result,
                previous_response_id=None,
                replay_state=None,
            )
            _record_cursor_replay_outcome(
                previous_response_id, replay_state, "consumed"
            )
            model = str(candidate.get("model") or request_body.get("model") or "")
            response_body = _cursor_responses_response_body(
                model=model,
                result=result,
            )
            response_body, _ = (
                _restore_adapted_namespace_tool_calls_in_response_body(
                    response_body,
                    request_body=restoration_request_body,
                    adapter_model=adapter_model,
                )
            )
            replay_messages = _cursor_messages_with_result_tool_calls(
                messages,
                [
                    item for item in response_body["output"]
                    if item.get("type") == "function_call"
                ],
                result.text,
            )
            if result.tool_calls:
                next_session = result.retained_session
                transferred = await transfer_or_close_retained_session(
                    session=retained_session,
                    next_session=next_session,
                    store=lambda: _store_cursor_replay_state(
                        response_body["id"],
                        messages=replay_messages,
                        tools=(
                            request_tools
                            if isinstance(request_tools, list)
                            else []
                        ),
                        retained_session=next_session,
                        owner_scope=owner_scope,
                        pending_call_ids=[
                            call["call_id"] for call in result.tool_calls
                        ],
                    ),
                )
            else:
                await close_retained_session_once(retained_session)
        except BaseException as exc:
            if cursor_observation_enabled:
                try:
                    payload = {
                        "phase": "continuation_failure",
                        "outcome": "failure",
                        "exception_type": type(exc).__name__,
                        "retained_session_evidence": (
                            _cursor_observation_session_evidence(retained_session)
                        ),
                        "result_assigned": "result" in locals(),
                    }
                    _emit_cursor_observation_payload(
                        request=request,
                        payload=payload,
                    )
                except Exception:
                    pass
            if not transferred:
                await close_retained_session_once(retained_session)
            _record_cursor_replay_outcome(
                previous_response_id, replay_state, "consumed"
            )
            if isinstance(exc, Exception):
                _mark_cursor_retained_transport_failure(
                    exc,
                    session=retained_session,
                    replay_state=replay_state,
                    full_history=full_history_continuation,
                )
            if isinstance(exc, _CursorPostEgressOutputError):
                _raise_cursor_agent_alias_error(exc=exc, candidate=candidate)
            raise
        await record_cursor_result(response_body)
        _record_adapted_completed_route_rollup_turn(
            rollup_kwargs,
            adapter_label="Cursor Agent",
        )
        if bool(request_body.get("stream")):
            return StreamingResponse(
                _responses_sse_from_repaired_response_body(
                    response_body,
                    request_body=request_body,
                ),
                media_type="text/event-stream",
            )
        return Response(
            content=json.dumps(response_body, ensure_ascii=False),
            media_type="application/json",
        )

    cursor_build_body = copy.deepcopy(restoration_request_body)
    cursor_build_body["model"] = adapter_model
    cursor_build_body, _adapted_namespace_tools = (
        _adapt_codex_namespace_tools_to_functions_from_request_body(
            cursor_build_body
        )
    )
    build_tools = cursor_build_body.get("tools")
    if isinstance(build_tools, list):
        optional_params["tools"] = build_tools
    for source_names, cursor_name in (
        (("message_id", "messageId"), "message_id"),
        (("conversation_id", "conversationId"), "conversation_id"),
        (("conversation_group_id", "conversationGroupId"), "conversation_group_id"),
        (("run_id", "runId"), "run_id"),
        (("agent_session_id", "agentSessionId"), "agent_session_id"),
    ):
        value = next(
            (
                request_body.get(source_name)
                for source_name in source_names
                if request_body.get(source_name)
            ),
            None,
        )
        if value:
            optional_params[cursor_name] = value
    cursor_request = build_run_request(
        model=str(candidate.get("model") or request_body.get("model") or ""),
        messages=messages,
        optional_params=optional_params,
    )
    if cursor_auto_review_alias is not None:
        # Cursor's built-in tool allowlist and MCP advertisement are separate
        # controls. Apply the empty MCP list after all candidate/tool merging.
        cursor_request["runRequest"]["mcpTools"] = {"mcpTools": []}

    extra_headers: dict[str, str] = {}
    if cursor_auto_review_alias is not None:
        extra_headers[_CURSOR_AGENT_ALLOWED_TOOLS_HEADER] = ""
    request_headers = getattr(request, "headers", None)
    if request_headers is not None:
        request_id = request_headers.get("x-request-id")
        if request_id:
            extra_headers["x-request-id"] = str(request_id)

    fresh_observation: dict[str, Any] = {}
    if cursor_observation_enabled:
        try:
            fresh_observation = _cursor_observation_request_identity(cursor_request)
            payload = {
                "phase": "fresh_pre_run",
                **fresh_observation,
            }
            _emit_cursor_observation_payload(request=request, payload=payload)
        except Exception:
            pass

    client = CursorAgentConnectClient()
    try:
        client._observation_enabled_for_request = cursor_observation_enabled
    except Exception:
        pass
    try:
        result = await client.run(
            cursor_request,
            url=cursor_url,
            extra_headers=extra_headers,
            stop_on_tool_call=True,
            retain_on_tool_call=True,
        )
        encoded_evidence = _cursor_observation_encoded_request_evidence(client)
        client._fresh_run_evidence = None
        if cursor_observation_enabled:
            try:
                payload = {
                    "phase": "fresh_success",
                    "outcome": "success",
                    **fresh_observation,
                    **encoded_evidence,
                    **_cursor_observation_result_evidence(result),
                }
                _emit_cursor_observation_payload(request=request, payload=payload)
            except Exception:
                pass
        _emit_cursor_auto_review_result_diagnostic(
            request=request,
            request_body=request_body,
            result=result,
        )
        _capture_cursor_auto_review_native_result(
            request=request,
            request_body=request_body,
            result=result,
            cursor_url=cursor_url,
            cursor_request=cursor_request,
            candidate=candidate,
        )
    except _CursorPostEgressOutputError:
        raise
    except Exception as exc:
        encoded_evidence = _cursor_observation_encoded_request_evidence(client)
        client._fresh_run_evidence = None
        if cursor_observation_enabled:
            try:
                payload = {
                    "phase": "fresh_failure",
                    "outcome": "failure",
                    "exception_type": type(exc).__name__,
                    **fresh_observation,
                    **encoded_evidence,
                }
                _emit_cursor_observation_payload(request=request, payload=payload)
            except Exception:
                pass
        if (
            isinstance(previous_response_id, str)
            and replay_state is not None
            and not _cursor_replay_failure_is_transient(
                exc,
                transport_failure=not isinstance(exc, CursorConnectError),
            )
        ):
            _consume_cursor_replay_state(
                previous_response_id,
                expected_state=replay_state,
            )
        raise

    if cursor_auto_review_alias is not None and result.tool_calls:
        if result.retained_session is not None:
            await result.retained_session.aclose()
        raise _CursorPostEgressOutputError(
            "Cursor auto-review returned executable tool calls; "
            "review decisions must be text-only."
        )
    # CURSOR-035 leftover handoff (distinct from archived CURSOR-016).
    # Connect already moved the live session onto result.retained_session.
    transferred = False
    retained_result_session = result.retained_session
    try:
        _validate_cursor_result_and_consume_replay_state(
            result=result,
            previous_response_id=previous_response_id,
            replay_state=replay_state,
        )
        _validate_cursor_returned_tool_calls(result.tool_calls)
        model = adapter_model
        response_body = _cursor_responses_response_body(model=model, result=result)
        response_body, _ = _restore_adapted_namespace_tool_calls_in_response_body(
            response_body,
            request_body=restoration_request_body,
            adapter_model=adapter_model,
        )
        if result.tool_calls:
            replay_messages = _cursor_messages_with_result_tool_calls(
                messages,
                [
                    item for item in response_body["output"]
                    if item.get("type") == "function_call"
                ],
                result.text,
            )
            next_session = result.retained_session
            transferred = await transfer_or_close_retained_session(
                session=retained_result_session,
                next_session=next_session,
                store=lambda: _store_cursor_replay_state(
                    response_body["id"],
                    messages=replay_messages,
                    tools=(
                        request_tools
                        if isinstance(request_tools, list)
                        else []
                    ),
                    retained_session=next_session,
                    owner_scope=owner_scope,
                    pending_call_ids=[
                        call["call_id"] for call in result.tool_calls
                    ],
                ),
            )
        else:
            await close_retained_session_once(retained_result_session)
    except BaseException as exc:
        if not transferred:
            await close_retained_session_once(retained_result_session)
        if isinstance(exc, _CursorPostEgressOutputError):
            _raise_cursor_agent_alias_error(exc=exc, candidate=candidate)
        raise
    await record_cursor_result(response_body)
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="Cursor Agent",
    )
    if bool(request_body.get("stream")):
        return StreamingResponse(
            _responses_sse_from_repaired_response_body(
                response_body,
                request_body=request_body,
            ),
            media_type="text/event-stream",
        )
    return Response(
        content=json.dumps(response_body, ensure_ascii=False),
        media_type="application/json",
    )


_CURSOR_PROVIDER_ERROR_FIELDS = frozenset(
    {
        "code",
        "message",
        "model",
        "model_id",
        "model_name",
        "requested_model",
        "status",
        "type",
        "upstream_model",
    }
)
_CURSOR_PROVIDER_ERROR_NESTED_FIELDS = frozenset(
    {"context", "data", "details", "metadata"}
)


def _sanitize_cursor_provider_error_body(body: Any) -> Optional[dict[str, Any]]:
    """Keep only bounded structured fields from a real Cursor error body."""
    parsed_body: Any = body
    if isinstance(body, (bytes, bytearray)):
        try:
            parsed_body = json.loads(bytes(body).decode("utf-8", errors="ignore"))
        except (TypeError, ValueError):
            return None
    elif isinstance(body, str):
        try:
            parsed_body = json.loads(body)
        except (TypeError, ValueError):
            return None
    if not isinstance(parsed_body, Mapping):
        return None

    provider_error = parsed_body.get("error")
    if not isinstance(provider_error, Mapping):
        provider_error = parsed_body
    if not any(field in provider_error for field in _CURSOR_PROVIDER_ERROR_FIELDS):
        return None

    def _sanitize_value(value: Any, *, limit: int) -> Any:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
            return sanitize_credential_error_message(value, limit=limit)
        return None

    sanitized_error: dict[str, Any] = {}
    for field in _CURSOR_PROVIDER_ERROR_FIELDS:
        value = provider_error.get(field)
        if field == "message":
            sanitized = _sanitize_value(value, limit=512)
        elif field == "code":
            sanitized = _sanitize_value(value, limit=128)
        elif field in {
            "model",
            "model_id",
            "model_name",
            "requested_model",
            "upstream_model",
        }:
            sanitized = _sanitize_value(value, limit=256)
        else:
            sanitized = _sanitize_value(value, limit=128)
        if sanitized is not None:
            sanitized_error[field] = sanitized

    for field in _CURSOR_PROVIDER_ERROR_NESTED_FIELDS:
        nested = provider_error.get(field)
        if not isinstance(nested, Mapping):
            continue
        sanitized_nested: dict[str, Any] = {}
        for nested_field in _CURSOR_PROVIDER_ERROR_FIELDS:
            value = nested.get(nested_field)
            sanitized = _sanitize_value(
                value,
                limit=512 if nested_field == "message" else 256,
            )
            if sanitized is not None:
                sanitized_nested[nested_field] = sanitized
        if sanitized_nested:
            sanitized_error[field] = sanitized_nested

    if not sanitized_error:
        return None
    return {"error": sanitized_error}


def _raise_cursor_agent_alias_error(  # noqa: PLR0915
    *,
    exc: Exception,
    candidate: dict[str, Any],
) -> None:
    """Translate a Cursor Agent failure while preserving upstream semantics.

    Pre-egress request-conversion ``ValueError`` failures and Cursor Connect
    protocol rejections of unsupported exec/interactive/subagent operations
    are deterministic candidate ineligibility, not upstream 502s: they map
    to the ``aawm_codex_auto_agent_candidate_ineligible`` contract so the
    candidate loop records a no-cooldown ineligibility instead of a transient
    upstream retry.
    Advertised ``spawn_agent`` schema failures use the same deterministic
    ineligibility contract; malformed Connect framing and transport failures
    remain on their existing upstream error paths.
    Transport/upstream 500/502/503/529 keep their status and map to the
    existing transient/timeout classification so a Cursor blip advances to
    the next candidate instead of publishing a durable candidate cooldown.
    HTTP 408/504 map to the existing timeout classification.
    Provider-returned auth and other non-transient 4xx failures use the
    terminal, non-coolable provider-error contract. Local failures without
    provider attribution preserve their sanitized error shape but remain
    terminal without advancing or cooling the candidate.
    """
    from litellm.llms.cursor_agent.connect import CursorConnectProtocolError
    from litellm.proxy._types import ProxyException

    message = str(getattr(exc, "message", None) or exc)
    model = str(candidate.get("model") or "")
    route_family = str(candidate.get("route_family") or "")
    provider_returned = (
        getattr(exc, "_aawm_provider_returned", False) is True
        and not isinstance(exc, CursorConnectProtocolError)
        and not isinstance(exc, _CursorPostEgressOutputError)
        and not getattr(exc, _CURSOR_SESSION_CONTINUATION_FAILURE_MARKER, False)
    )
    status_code = int(getattr(exc, "status_code", 502) or 502)
    if status_code < 400 or status_code > 599:
        status_code = 502
    cursor_sanitized_provider_error = (
        _sanitize_cursor_provider_error_body(getattr(exc, "body", None))
        if provider_returned or 400 <= status_code < 500
        else None
    )
    provider_error_fields = (
        cursor_sanitized_provider_error.get("error", {})
        if isinstance(cursor_sanitized_provider_error, dict)
        else {}
    )
    provider_message = provider_error_fields.get("message")
    mapped_provider_message = (
        provider_message
        if isinstance(provider_message, str) and provider_message
        else None
    )
    cursor_sanitized_proto_structure = (
        _sanitize_cursor_proto_structure_for_telemetry(getattr(exc, "body", None))
        if isinstance(exc, CursorConnectProtocolError)
        else None
    )
    cursor_request_schema_rejection = (
        copy.deepcopy(
            getattr(exc, _CURSOR_REQUEST_SCHEMA_REJECTION_FIELD)
        )
        if isinstance(exc, _CursorRequestSchemaError)
        else None
    )

    def _set_mapped_detail(
        proxy_exc: ProxyException,
        error: dict[str, Any],
        *,
        preserve_provider_fields: bool = True,
    ) -> None:
        mapped_error = dict(error)
        if preserve_provider_fields and provider_error_fields:
            mapped_error.update(copy.deepcopy(provider_error_fields))
        mapped_detail: dict[str, Any] = {"error": mapped_error}
        if cursor_sanitized_provider_error is not None:
            provider_body = copy.deepcopy(cursor_sanitized_provider_error)
            mapped_detail["cursor_sanitized_provider_error"] = provider_body
            setattr(proxy_exc, "body", copy.deepcopy(provider_body))
        if cursor_sanitized_proto_structure is not None:
            structure = copy.deepcopy(cursor_sanitized_proto_structure)
            mapped_detail[_CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD] = structure
            setattr(
                proxy_exc,
                _CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD,
                copy.deepcopy(structure),
            )
        if cursor_request_schema_rejection is not None:
            setattr(
                proxy_exc,
                _CURSOR_REQUEST_SCHEMA_REJECTION_FIELD,
                copy.deepcopy(cursor_request_schema_rejection),
            )
        setattr(proxy_exc, "detail", mapped_detail)

    attempted_provider_call: Optional[bool] = None
    ineligibility_summary = ""
    if getattr(exc, _CURSOR_RETAINED_TRANSPORT_FAILURE_MARKER, False):
        proxy_exc = ProxyException(
            message=message,
            type="upstream_error",
            param="model",
            code=status_code,
        )
        evidence = getattr(exc, _CURSOR_CONTINUATION_EVIDENCE_FIELD, {})
        setattr(proxy_exc, "status_code", status_code)
        setattr(proxy_exc, "candidate_status", "retryable")
        setattr(proxy_exc, "failure_phase", "cursor_retained_transport")
        # Unknown write status consumes the attempt budget conservatively.
        setattr(
            proxy_exc,
            "attempted_provider_call",
            evidence.get("result_bytes_written") is not False,
        )
        setattr(proxy_exc, _CURSOR_RETAINED_TRANSPORT_FAILURE_MARKER, True)
        setattr(proxy_exc, _CURSOR_CONTINUATION_EVIDENCE_FIELD, dict(evidence))
        replay_state = getattr(exc, _CURSOR_REPLAY_STATE_FIELD, None)
        if isinstance(replay_state, dict):
            setattr(proxy_exc, _CURSOR_REPLAY_STATE_FIELD, replay_state)
        _set_mapped_detail(
            proxy_exc,
            {
                "message": message,
                "code": "cursor_retained_transport_unavailable",
                _CURSOR_CONTINUATION_EVIDENCE_FIELD: dict(evidence),
            },
        )
        raise proxy_exc from exc
    if getattr(exc, _CURSOR_SESSION_CONTINUATION_FAILURE_MARKER, False):
        detail_message = (
            "Cursor Agent candidate is ineligible: the requested tool-output "
            "continuation has no live retained session; "
            f"model={model} route_family={route_family}; {message}"
        )
        proxy_exc = ProxyException(
            message=detail_message,
            type="invalid_request_error",
            param="model",
            code=409,
        )
        setattr(proxy_exc, "status_code", 409)
        setattr(proxy_exc, "candidate_status", "ineligible")
        setattr(proxy_exc, "ineligibility_reason", "preflight_skipped")
        setattr(proxy_exc, "failure_phase", "cursor_session_continuation")
        setattr(proxy_exc, "attempted_provider_call", False)
        setattr(proxy_exc, _CURSOR_SESSION_CONTINUATION_FAILURE_MARKER, True)
        replay_state = getattr(exc, _CURSOR_REPLAY_STATE_FIELD, None)
        if isinstance(replay_state, dict):
            setattr(proxy_exc, _CURSOR_REPLAY_STATE_FIELD, replay_state)
        _set_mapped_detail(
            proxy_exc,
            {
                "message": detail_message,
                "code": "aawm_codex_auto_agent_candidate_ineligible",
                "attempted_provider_call": False,
            },
        )
        raise proxy_exc from exc
    if getattr(exc, _CURSOR_REPLAY_STATE_BOUND_EXCEEDED_MARKER, False):
        from fastapi import HTTPException

        fresh_dispatch_exc = HTTPException(
            status_code=409,
            detail={
                "error": {
                    "message": (
                        "Cursor Agent continuation state exceeds the replay "
                        "bound; fresh dispatch required."
                    ),
                    "type": "invalid_request_error",
                    "code": "cursor_replay_state_bound_exceeded",
                    "attempted_provider_call": False,
                },
                "failure_phase": "cursor_session_continuation",
                "redispatch_model": model,
                "redispatch_reason": "cursor_replay_state_bound_exceeded",
                "redispatch_required": True,
            },
        )
        setattr(fresh_dispatch_exc, "attempted_provider_call", False)
        setattr(fresh_dispatch_exc, "failure_phase", "cursor_session_continuation")
        setattr(fresh_dispatch_exc, "redispatch_model", model)
        setattr(
            fresh_dispatch_exc,
            "redispatch_reason",
            "cursor_replay_state_bound_exceeded",
        )
        setattr(fresh_dispatch_exc, "redispatch_required", True)
        replay_state = getattr(exc, _CURSOR_REPLAY_STATE_FIELD, None)
        if isinstance(replay_state, dict):
            setattr(fresh_dispatch_exc, _CURSOR_REPLAY_STATE_FIELD, replay_state)
        raise fresh_dispatch_exc from exc
    if isinstance(exc, CursorConnectProtocolError) and message.startswith(
        (
            "Cursor Agent requested unsupported external exec field ",
            "Cursor Agent requested unsupported local exec operation ",
            "Cursor Agent requested an unsupported interactive client response.",
            "Cursor Agent subagent operation contains unsupported optional field(s):",
        )
    ):
        attempted_provider_call = True
        ineligibility_summary = (
            "the Cursor Agent session requested an unsupported operation"
        )
    elif isinstance(exc, CursorConnectProtocolError) and message.startswith(
        _CURSOR_SUBAGENT_SCHEMA_REJECTION_PREFIXES
    ):
        schema_attempted_provider_call = getattr(
            exc,
            "attempted_provider_call",
            True,
        )
        attempted_provider_call = (
            schema_attempted_provider_call
            if isinstance(schema_attempted_provider_call, bool)
            else True
        )
        ineligibility_summary = (
            "the Cursor Agent session advertised an unsupported "
            "spawn_agent schema"
        )
    if isinstance(exc, _CursorPostEgressOutputError):
        error_message = (
            "Cursor Agent request failed after provider Run; "
            f"model={model} route_family={route_family}; {message}"
        )
        proxy_exc = ProxyException(
            message=error_message,
            type="upstream_error",
            param="model",
            code=502,
        )
        setattr(proxy_exc, "status_code", 502)
        setattr(proxy_exc, "candidate_status", "retryable")
        setattr(proxy_exc, "failure_phase", "candidate_post_egress_normalization")
        setattr(proxy_exc, "attempted_provider_call", True)
        _set_mapped_detail(
            proxy_exc,
            {
                "message": error_message,
                "code": "upstream_transient_internal",
                "type": "upstream_error",
            },
        )
        raise proxy_exc from exc
    elif isinstance(exc, ValueError):
        attempted_provider_call = False
        ineligibility_summary = "pre-egress Cursor request conversion failed"
    if attempted_provider_call is not None:
        detail_message = (
            "Cursor Agent candidate is ineligible: "
            f"{ineligibility_summary}; model={model} "
            f"route_family={route_family}; {message}"
        )
        proxy_exc = ProxyException(
            message=detail_message,
            type="invalid_request_error",
            param="model",
            code=400,
        )
        setattr(proxy_exc, "status_code", 400)
        setattr(proxy_exc, "candidate_status", "ineligible")
        setattr(proxy_exc, "ineligibility_reason", "unsupported")
        setattr(proxy_exc, "failure_phase", "candidate_preflight")
        setattr(proxy_exc, "attempted_provider_call", attempted_provider_call)
        _set_mapped_detail(
            proxy_exc,
            {
                "message": detail_message,
                "code": "aawm_codex_auto_agent_candidate_ineligible",
            },
        )
        raise proxy_exc from exc

    if status_code in (408, 504):
        error_code = "upstream_timeout"
        error_type = "upstream_timeout"
    elif status_code in (500, 502, 503, 529):
        error_code = "upstream_transient_internal"
        error_type = "upstream_error"
    elif provider_returned and status_code == 429:
        error_code = "rate_limited"
        error_type = "upstream_error"
    elif provider_returned or 400 <= status_code < 500:
        error_code = "provider_terminal_error"
        error_type = (
            "authentication_error"
            if status_code in {401, 403}
            else "upstream_error"
        )
    else:
        error_code = "aawm_codex_auto_agent_candidate_unavailable"
        error_type = "upstream_error"
    detail = (
        f"cursor_agent request failed; model={model} "
        f"route_family={route_family}; status={status_code}; {message}"
    )
    mapped_message = mapped_provider_message or detail
    proxy_exc = ProxyException(
        message=mapped_message,
        type=error_type,
        param="model",
        code=status_code,
    )
    setattr(proxy_exc, "status_code", status_code)
    if provider_returned:
        setattr(proxy_exc, "attempted_provider_call", True)
        setattr(proxy_exc, "_aawm_provider_returned", True)
    elif 400 <= status_code < 500:
        setattr(proxy_exc, "attempted_provider_call", False)
    _set_mapped_detail(
        proxy_exc,
        {
            "message": mapped_message,
            "type": error_type,
            "code": error_code,
        },
    )
    raise proxy_exc from exc


def _build_codex_cohere_adapter_request_body(
    *,
    prepared_request_body: Payload,
    adapter_model: str,
    upstream_model: str,
    config: "_aawm_adapter_config.AnthropicCompletionAdapterConfig",
) -> Payload:
    request_body = dict(prepared_request_body)
    metadata = dict(request_body.get("litellm_metadata") or {})
    tags = list(metadata.get("tags") or [])
    for tag in (
        f"route:{config.route_family}",
        config.tag_prefix,
        f"{config.tag_prefix}-model:{adapter_model}",
        f"{config.tag_prefix}-target:{config.target_endpoint_label}",
    ):
        if tag not in tags:
            tags.append(tag)

    spans = list(metadata.get("langfuse_spans") or [])
    spans.append(
        {
            "name": config.span_name,
            "metadata": {
                "requested_model": prepared_request_body.get("model"),
                "adapter_model": adapter_model,
                "upstream_model": upstream_model,
                "stream": bool(prepared_request_body.get("stream")),
            },
        }
    )
    metadata.update(
        {
            "tags": tags,
            "langfuse_spans": spans,
            "passthrough_route_family": config.route_family,
            "route_family": config.route_family,
            "codex_cohere_adapter_model": adapter_model,
            "codex_cohere_upstream_model": upstream_model,
            "codex_adapter_model": adapter_model,
            "codex_adapter_original_model": prepared_request_body.get("model"),
            "codex_adapter_target_endpoint": config.target_endpoint_label,
        }
    )
    request_body["litellm_metadata"] = metadata
    return request_body


async def _prepare_codex_cohere_chat_completions_adapter_route(
    *,
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
    _ = use_alias_candidate_probe
    clear_cohere_attempt_credential_sentinel(request)
    normalized_model = adapter_model.strip() if isinstance(adapter_model, str) else ""
    provider, separator, upstream_model = normalized_model.partition("/")
    if (
        provider != _CODEX_AUTO_AGENT_COHERE_PROVIDER
        or not separator
        or not upstream_model
        or "/" in upstream_model
    ):
        raise ValueError(
            "Codex Cohere adapter requires a cohere/<model> candidate."
        )

    from litellm.proxy.pass_through_endpoints.providers.cohere import (
        runtime as _cohere_runtime,
    )
    from litellm.llms.cohere.chat.v2_transformation import (
        COHERE_V2_NAMESPACE_FUNCTION_MAP_KEY,
        translate_cohere_v2_responses_request,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    adapted_request_body, _adapted_custom_tools = (
        _adapt_codex_custom_tools_to_functions_from_request_body(
            prepared_request_body
        )
    )
    adapted_request_body, wire_name_by_identity = translate_cohere_v2_responses_request(
        adapted_request_body
    )
    if wire_name_by_identity:
        # Validation restores namespace identity from the original attempt body.
        original_metadata = dict(prepared_request_body.get("litellm_metadata") or {})
        original_metadata[COHERE_V2_NAMESPACE_FUNCTION_MAP_KEY] = dict(
            wire_name_by_identity
        )
        prepared_request_body["litellm_metadata"] = original_metadata
    adapted_request_body, _adapted_namespace_tools = (
        _adapt_codex_namespace_tools_to_functions_from_request_body(
            adapted_request_body
        )
    )
    adapted_request_body, _tool_description_patch_events = (
        _apply_codex_tool_description_patches_to_request_body(adapted_request_body)
    )
    adapted_request_body, _unsupported_hosted_tools = (
        _drop_unsupported_codex_hosted_tools_from_request_body(adapted_request_body)
    )
    adapted_request_body, _unsupported_input_items = (
        _drop_unsupported_codex_input_items_from_request_body(adapted_request_body)
    )
    adapted_request_body, _removed_tool_choice = (
        _drop_tool_choice_without_tools_from_request_body(adapted_request_body)
    )
    config = _aawm_adapter_config.CODEX_COHERE_CHAT_COMPLETIONS
    request_body = _build_codex_cohere_adapter_request_body(
        prepared_request_body=adapted_request_body,
        adapter_model=normalized_model,
        upstream_model=upstream_model,
        config=config,
    )
    request_input = request_body.get("input", "")
    responses_api_request = cast(
        ResponsesAPIOptionalRequestParams,
        {
            key: value
            for key, value in request_body.items()
            if key not in {"input", "model", "litellm_metadata"}
        },
    )
    litellm_metadata = dict(request_body.get("litellm_metadata") or {})
    shielded_responses_request, preserved_parameters = (
        shield_cohere_responses_function_parameters(responses_api_request)
    )
    completion_kwargs = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=upstream_model,
        input=request_input,
        responses_api_request=shielded_responses_request,
        custom_llm_provider=_CODEX_AUTO_AGENT_COHERE_PROVIDER,
        stream=bool(request_body.get("stream")),
        metadata=litellm_metadata,
    )
    completion_kwargs = restore_cohere_responses_function_parameters(
        completion_kwargs,
        preserved_parameters,
    )
    completion_kwargs = _strip_strict_from_cohere_completion_tools(completion_kwargs)
    completion_kwargs.update(
        {
            "metadata": litellm_metadata,
            "custom_llm_provider": _CODEX_AUTO_AGENT_COHERE_PROVIDER,
            "num_retries": 0,
        }
    )
    previous_response_id = responses_api_request.get("previous_response_id")
    if isinstance(previous_response_id, str) and previous_response_id:
        completion_kwargs = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id=previous_response_id,
            litellm_completion_request=completion_kwargs,
        )

    target_url = _cohere_runtime._get_cohere_target_base()
    api_key = _cohere_runtime._require_cohere_api_key()
    credential_sentinel = capture_cohere_attempt_credential_sentinel(
        api_key,
        request=request,
    )

    def _stamp_selected_cohere_credential(exc: Exception) -> None:
        stamp_cohere_attempt_credential_sentinel(exc, credential_sentinel)

    HttpPassThroughEndpointHelpers.validate_outgoing_egress(
        url=target_url,
        headers={"Authorization": f"Bearer {api_key}"},
        credential_family=config.credential_family,
        expected_target_family=config.expected_target_family,
    )
    return _aawm_adapter_driver.CompletionAdapterRoutePlan(
        config=config,
        prepared_request_body=request_body,
        target_url=target_url,
        api_key=api_key,
        api_base=target_url,
        client_requested_stream=bool(request_body.get("stream")),
        handle_exception=_stamp_selected_cohere_credential,
        perform_kwargs={
            "completion_kwargs": completion_kwargs,
            "request_input": request_input,
            "responses_api_request": responses_api_request,
            "litellm_metadata": litellm_metadata,
            "upstream_model": upstream_model,
        },
    )


async def _perform_codex_cohere_chat_completions_adapter_call(
    *,
    config: "_aawm_adapter_config.AnthropicCompletionAdapterConfig",
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    target_url: Union[str, httpx.URL],
    api_key: str,
    api_base: str,
    client_requested_stream: bool,
    completion_kwargs: Payload,
    request_input: Any,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    litellm_metadata: Payload,
    upstream_model: str,
) -> Response:
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    _ = config, adapter_model
    _annotate_request_scope_for_adapted_access_log(request, httpx.URL(str(target_url)))
    _watermark_intake = None
    try:
        _watermark_intake = getattr(getattr(request, "state", None), "watermark_intake", None)
    except Exception:
        _watermark_intake = None
    _watermark_metadata = litellm_metadata if isinstance(litellm_metadata, dict) else {}
    _watermark_egress = apply_request_watermark_egress(
        body=completion_kwargs,
        intake=_watermark_intake,
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions", target_url),
        direction="request",
        metadata=_watermark_metadata,
        litellm_metadata=_watermark_metadata,
    )
    if isinstance(getattr(_watermark_egress, "body", None), dict):
        completion_kwargs = _watermark_egress.body
    completion_response = await litellm.acompletion(
        **completion_kwargs,
        api_key=api_key,
        api_base=api_base,
        litellm_metadata=litellm_metadata,
        proxy_server_request=_cohere_proxy_server_request(
            request=request,
            prepared_request_body=prepared_request_body,
            litellm_metadata=litellm_metadata,
        ),
        shared_session=_get_proxy_shared_aiohttp_session(),
    )
    if client_requested_stream:
        return StreamingResponse(
            _responses_sse_from_iterator(
                LiteLLMCompletionStreamingIterator(
                    model=upstream_model,
                    litellm_custom_stream_wrapper=completion_response,
                    request_input=request_input,
                    responses_api_request=responses_api_request,
                    custom_llm_provider=_CODEX_AUTO_AGENT_COHERE_PROVIDER,
                    litellm_metadata=litellm_metadata,
                )
            ),
            media_type="text/event-stream",
        )

    responses_api_response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        chat_completion_response=completion_response,
        request_input=request_input,
        responses_api_request=responses_api_request,
    )
    return _build_responses_response_from_adapter_response(
        responses_api_response,
        request_body=(
            prepared_request_body
            if isinstance(prepared_request_body, dict)
            else (
                {"litellm_metadata": litellm_metadata}
                if isinstance(litellm_metadata, dict)
                else None
            )
        ),
    )


async def _handle_codex_cohere_chat_completions_adapter_route(
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> Response:
    _ = endpoint, fastapi_response, user_api_key_dict
    rollup_kwargs: dict[str, Any] = {}

    async def _prepare_and_emit_route_log(
        **kwargs: Any,
    ) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
        plan = await _prepare_codex_cohere_chat_completions_adapter_route(**kwargs)
        metadata = plan.perform_kwargs.get("litellm_metadata")
        if not isinstance(metadata, dict):
            metadata = plan.prepared_request_body.get("litellm_metadata")
        rollup_kwargs.update(
            _build_adapted_route_rollup_kwargs(
                metadata if isinstance(metadata, dict) else {}
            )
        )
        _annotate_request_scope_for_adapted_access_log(request, plan.target_url)
        provider_bound_body = plan.perform_kwargs.get("completion_kwargs")
        if not isinstance(provider_bound_body, dict):
            provider_bound_body = None
        _emit_adapted_route_access_log(
            request=request,
            target_url=str(plan.target_url),
            request_body=plan.prepared_request_body,
            rollup_kwargs=rollup_kwargs,
            adapter_label="Cohere",
            provider_bound_body=provider_bound_body,
        )
        return plan

    response = await _aawm_adapter_driver.run_completion_adapter_route(
        prepare=_prepare_and_emit_route_log,
        perform=_perform_codex_cohere_chat_completions_adapter_call,
        request=request,
        prepared_request_body=prepared_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )
    intake_context = _build_malformed_tool_call_intake_context(
        request,
        prepared_request_body,
        adapter="codex_cohere_chat_completions_adapter",
        provider=_CODEX_AUTO_AGENT_COHERE_PROVIDER,
    )
    if isinstance(response, StreamingResponse):
        response = _bind_responses_stream_timeout_terminalizer(
            response,
            adapter_model=adapter_model,
            adapter_label="Cohere",
            provider=_CODEX_AUTO_AGENT_COHERE_PROVIDER,
            intake_context=intake_context,
            rollup_kwargs=rollup_kwargs,
        )
    validated_response = await _validate_codex_auto_agent_responses_payload(
        response,
        adapter_model=adapter_model,
        adapter="codex_cohere_chat_completions_adapter",
        adapter_label="Cohere",
        intake_context=intake_context,
        codex_request=request,
        request_body=prepared_request_body,
    )
    if isinstance(validated_response, StreamingResponse):
        validated_response = _bind_responses_wire_stream(
            validated_response, request=request, adapter_model=adapter_model
        )
        return _record_adapted_completed_route_rollup_after_stream(
            validated_response,
            rollup_kwargs,
            adapter_label="Cohere",
        )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="Cohere",
    )
    return validated_response


def _build_codex_nvidia_adapter_request_body(
    *,
    prepared_request_body: Payload,
    adapter_model: str,
    upstream_model: str,
    config: "_aawm_adapter_config.AnthropicCompletionAdapterConfig",
    profile_observability: Optional[Payload] = None,
) -> Payload:
    request_body = dict(prepared_request_body)
    metadata = dict(request_body.get("litellm_metadata") or {})
    tags = list(metadata.get("tags") or [])
    profile_observability = dict(profile_observability or {})
    for tag in (
        f"route:{config.route_family}",
        config.tag_prefix,
        f"{config.tag_prefix}-model:{adapter_model}",
        f"{config.tag_prefix}-target:{config.target_endpoint_label}",
    ):
        if tag not in tags:
            tags.append(tag)

    spans = list(metadata.get("langfuse_spans") or [])
    spans.append(
        {
            "name": config.span_name,
            "metadata": {
                "requested_model": prepared_request_body.get("model"),
                "adapter_model": adapter_model,
                "upstream_model": upstream_model,
                "stream": bool(prepared_request_body.get("stream")),
                **profile_observability,
            },
        }
    )
    metadata.update(
        {
            "tags": tags,
            "langfuse_spans": spans,
            "passthrough_route_family": config.route_family,
            "route_family": config.route_family,
            "codex_nvidia_adapter_model": adapter_model,
            "codex_nvidia_upstream_model": upstream_model,
            "codex_adapter_model": adapter_model,
            "codex_adapter_original_model": prepared_request_body.get("model"),
            "codex_adapter_target_endpoint": config.target_endpoint_label,
            **profile_observability,
        }
    )
    request_body["litellm_metadata"] = metadata
    return request_body


async def _prepare_codex_nvidia_completion_adapter_route(
    *,
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
    _ = request, use_alias_candidate_probe
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        normalize_nvidia_completion_adapter_model_name,
        nvidia_completion_adapter_upstream_model,
    )
    from litellm.proxy.pass_through_endpoints.providers.nvidia import (
        runtime as _nvidia_runtime,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    canonical_model = normalize_nvidia_completion_adapter_model_name(adapter_model)
    upstream_model = nvidia_completion_adapter_upstream_model(adapter_model)
    if canonical_model is None or not upstream_model:
        raise ValueError(
            "Codex NVIDIA adapter requires a nvidia/<model> candidate."
        )

    adapted_request_body, _adapted_custom_tools = (
        _adapt_codex_custom_tools_to_functions_from_request_body(
            prepared_request_body
        )
    )
    adapted_request_body, _adapted_namespace_tools = (
        _adapt_codex_namespace_tools_to_functions_from_request_body(
            adapted_request_body
        )
    )
    adapted_request_body, _tool_description_patch_events = (
        _apply_codex_tool_description_patches_to_request_body(adapted_request_body)
    )
    adapted_request_body, _unsupported_hosted_tools = (
        _drop_unsupported_codex_hosted_tools_from_request_body(adapted_request_body)
    )
    adapted_request_body, _unsupported_input_items = (
        _drop_unsupported_codex_input_items_from_request_body(adapted_request_body)
    )
    adapted_request_body, _removed_tool_choice = (
        _drop_tool_choice_without_tools_from_request_body(adapted_request_body)
    )
    config = _aawm_adapter_config.CODEX_NVIDIA_COMPLETION
    profile = _nvidia_runtime._resolve_nvidia_credential_target_profile()
    request_body = _build_codex_nvidia_adapter_request_body(
        prepared_request_body=adapted_request_body,
        adapter_model=canonical_model,
        upstream_model=upstream_model,
        config=config,
        profile_observability=profile.observability(),
    )
    request_input = request_body.get("input", "")
    responses_api_request = cast(
        ResponsesAPIOptionalRequestParams,
        {
            key: value
            for key, value in request_body.items()
            if key not in {"input", "model", "litellm_metadata"}
        },
    )
    litellm_metadata = dict(request_body.get("litellm_metadata") or {})
    client_requested_stream = bool(request_body.get("stream"))
    use_fake_stream = (
        client_requested_stream
        and _nvidia_runtime._should_force_fake_stream_for_nvidia_adapter_model(
            upstream_model
        )
    )
    upstream_stream = client_requested_stream and not use_fake_stream
    timeout_seconds = _nvidia_runtime._get_nvidia_adapter_request_timeout_seconds(
        upstream_model
    )
    inner_max_retries = _nvidia_runtime._get_nvidia_adapter_inner_max_retries()
    completion_kwargs = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=upstream_model,
        input=request_input,
        responses_api_request=responses_api_request,
        custom_llm_provider=config.custom_llm_provider,
        stream=upstream_stream,
        metadata=litellm_metadata,
    )
    completion_kwargs.update(
        {
            "metadata": litellm_metadata,
            "custom_llm_provider": config.custom_llm_provider,
            "num_retries": inner_max_retries,
            "timeout": timeout_seconds,
            "stream": upstream_stream,
            "caller_managed_hidden_retry": True,
        }
    )
    spans = list(litellm_metadata.get("langfuse_spans") or [])
    if spans and isinstance(spans[-1], dict):
        span_meta = dict(spans[-1].get("metadata") or {})
        span_meta["upstream_stream"] = upstream_stream
        span_meta["fake_stream"] = use_fake_stream
        span_meta["request_timeout_seconds"] = timeout_seconds
        spans[-1] = {**spans[-1], "metadata": span_meta}
        litellm_metadata["langfuse_spans"] = spans
    litellm_metadata["caller_managed_hidden_retry"] = True
    litellm_metadata["codex_nvidia_retry_owner"] = "nvidia_runtime"
    litellm_metadata["codex_nvidia_fake_stream"] = use_fake_stream
    litellm_metadata["codex_nvidia_request_timeout_seconds"] = timeout_seconds
    litellm_metadata["codex_nvidia_inner_max_retries"] = inner_max_retries
    litellm_metadata[
        _nvidia_runtime.NVIDIA_LOWER_LEVEL_HTTP_ATTEMPT_COUNT_KEY
    ] = 0
    request_body["litellm_metadata"] = litellm_metadata
    previous_response_id = responses_api_request.get("previous_response_id")
    if isinstance(previous_response_id, str) and previous_response_id:
        completion_kwargs = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id=previous_response_id,
            litellm_completion_request=completion_kwargs,
        )

    api_key = _nvidia_runtime._require_nvidia_api_key(profile)

    target_base_url = profile.target_base
    api_base = _nvidia_runtime._nvidia_api_base_from_target_base(str(target_base_url))
    target_url = f"{api_base}/chat/completions"
    HttpPassThroughEndpointHelpers.validate_outgoing_egress(
        url=target_url,
        headers={"Authorization": f"Bearer {api_key}"},
        credential_family=config.credential_family,
        expected_target_family=config.expected_target_family,
    )
    return _aawm_adapter_driver.CompletionAdapterRoutePlan(
        config=config,
        prepared_request_body=request_body,
        target_url=target_url,
        api_key=api_key,
        api_base=api_base,
        client_requested_stream=client_requested_stream,
        perform_kwargs={
            "completion_kwargs": completion_kwargs,
            "request_input": request_input,
            "responses_api_request": responses_api_request,
            "litellm_metadata": litellm_metadata,
            "upstream_model": upstream_model,
            "fake_stream": use_fake_stream,
        },
    )


async def _perform_codex_nvidia_completion_adapter_call(
    *,
    config: "_aawm_adapter_config.AnthropicCompletionAdapterConfig",
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    target_url: Union[str, httpx.URL],
    api_key: str,
    api_base: str,
    client_requested_stream: bool,
    completion_kwargs: Payload,
    request_input: Any,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    litellm_metadata: Payload,
    upstream_model: str,
    fake_stream: bool = False,
) -> Response:
    from litellm.proxy.pass_through_endpoints.providers.nvidia import (
        runtime as _nvidia_runtime,
    )
    _annotate_request_scope_for_adapted_access_log(
        request,
        httpx.URL(str(target_url)),
    )
    watermark_intake = None
    try:
        watermark_intake = getattr(
            getattr(request, "state", None), "watermark_intake", None
        )
    except Exception:
        watermark_intake = None
    watermark_metadata = (
        litellm_metadata if isinstance(litellm_metadata, dict) else {}
    )
    watermark_egress = apply_request_watermark_egress(
        body=completion_kwargs,
        intake=watermark_intake,
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions", target_url),
        direction="request",
        metadata=watermark_metadata,
        litellm_metadata=watermark_metadata,
    )
    adapted_body = watermark_egress.body
    adapted_completion_kwargs: Any = completion_kwargs
    if isinstance(adapted_body, dict):
        adapted_completion_kwargs = adapted_body
    if isinstance(adapted_completion_kwargs, dict):
        adapted_completion_kwargs["caller_managed_hidden_retry"] = True
    if isinstance(litellm_metadata, dict):
        litellm_metadata["caller_managed_hidden_retry"] = True

    def _stamp_nvidia_attempt_accounting(target: Any) -> None:
        _nvidia_runtime._stamp_nvidia_attempt_accounting(
            target,
            logical_candidate_count=attempt_accounting.get(
                "nvidia_logical_candidate_count", 1
            ),
            wire_attempt_count=attempt_accounting.get(
                "nvidia_wire_attempt_count", 0
            ),
        )

    def _stamp_nvidia_attempt_accounting_on_metadata() -> None:
        if isinstance(litellm_metadata, dict):
            _stamp_nvidia_attempt_accounting(litellm_metadata)

    _ = adapter_model
    custom_llm_provider = config.custom_llm_provider

    async def _operation() -> Any:
        def _copy_nvidia_lower_level_http_attempts(target: Any) -> None:
            _nvidia_runtime._copy_nvidia_lower_level_http_attempts(
                litellm_metadata=target,
                attempt_accounting=attempt_accounting,
            )

        try:
            result = await litellm.acompletion(
                **adapted_completion_kwargs,
                api_key=api_key,
                api_base=api_base,
                litellm_metadata=litellm_metadata,
                proxy_server_request=_completion_adapter_proxy_server_request(
                    request=request,
                    body=prepared_request_body,
                    litellm_metadata=litellm_metadata,
                ),
                shared_session=_get_proxy_shared_aiohttp_session(),
            )
        except Exception:
            _copy_nvidia_lower_level_http_attempts(litellm_metadata)
            raise
        _copy_nvidia_lower_level_http_attempts(litellm_metadata)
        return result

    attempt_accounting: dict[str, int] = {}
    try:
        completion_response = (
            await _nvidia_runtime._perform_nvidia_completion_adapter_operation(
                adapter_model=upstream_model,
                operation=_operation,
                attempt_accounting=attempt_accounting,
            )
        )
    except Exception as exc:
        _stamp_nvidia_attempt_accounting(exc)
        _stamp_nvidia_attempt_accounting_on_metadata()
        raise
    _stamp_nvidia_attempt_accounting_on_metadata()

    return _codex_nvidia_completion_adapter_response(
        completion_response=completion_response,
        upstream_model=upstream_model,
        custom_llm_provider=custom_llm_provider,
        litellm_metadata=litellm_metadata,
        request_input=request_input,
        responses_api_request=responses_api_request,
        prepared_request_body=prepared_request_body,
        client_requested_stream=client_requested_stream,
        fake_stream=fake_stream,
    )

async def _handle_codex_nvidia_completion_adapter_route(
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> Response:
    _ = endpoint, fastapi_response, user_api_key_dict
    rollup_kwargs: dict[str, Any] = {}

    async def _prepare_and_emit_route_log(
        **kwargs: Any,
    ) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
        plan = await _prepare_codex_nvidia_completion_adapter_route(**kwargs)
        metadata = plan.perform_kwargs.get("litellm_metadata")
        if not isinstance(metadata, dict):
            metadata = plan.prepared_request_body.get("litellm_metadata")
        rollup_kwargs.update(
            _build_adapted_route_rollup_kwargs(
                metadata if isinstance(metadata, dict) else {}
            )
        )
        _annotate_request_scope_for_adapted_access_log(request, plan.target_url)
        provider_bound_body = plan.perform_kwargs.get("completion_kwargs")
        if not isinstance(provider_bound_body, dict):
            provider_bound_body = None
        _emit_adapted_route_access_log(
            request=request,
            target_url=str(plan.target_url),
            request_body=plan.prepared_request_body,
            rollup_kwargs=rollup_kwargs,
            adapter_label="NVIDIA",
            provider_bound_body=provider_bound_body,
        )
        return plan

    response = await _aawm_adapter_driver.run_completion_adapter_route(
        prepare=_prepare_and_emit_route_log,
        perform=_perform_codex_nvidia_completion_adapter_call,
        request=request,
        prepared_request_body=prepared_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )
    nvidia_provider = globals().get("_CODEX_AUTO_AGENT_NVIDIA_PROVIDER", "nvidia")
    intake_context = _build_malformed_tool_call_intake_context(
        request,
        prepared_request_body,
        adapter="codex_nvidia_completion_adapter",
        provider=nvidia_provider,
    )
    if isinstance(response, StreamingResponse):
        response = _bind_responses_stream_timeout_terminalizer(
            response,
            adapter_model=adapter_model,
            adapter_label="NVIDIA",
            provider=nvidia_provider,
            intake_context=intake_context,
            rollup_kwargs=rollup_kwargs,
        )
    validated_response = await _validate_codex_auto_agent_responses_payload(
        response,
        adapter_model=adapter_model,
        adapter="codex_nvidia_completion_adapter",
        adapter_label="NVIDIA",
        intake_context=intake_context,
        codex_request=request,
        request_body=prepared_request_body,
    )
    if isinstance(validated_response, StreamingResponse):
        validated_response = _bind_responses_wire_stream(
            validated_response, request=request, adapter_model=adapter_model
        )
        return _record_adapted_completed_route_rollup_after_stream(
            validated_response,
            rollup_kwargs,
            adapter_label="NVIDIA",
        )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="NVIDIA",
    )
    return validated_response


def _muse_code_alias_tool_activity_stream(
    original_iterator: Any,
    *,
    provenance: Any,
    adapter_model: str,
    provider_bound_body: dict[str, Any],
) -> Any:
    """Stamp alias provenance and record delivered Muse function calls."""

    from datetime import UTC, datetime

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
        _stamp_encrypted_reasoning_in_sse_event,
        _stamp_route_identity_in_sse_event,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
        _iter_sse_event_blocks_with_separator,
    )
    from litellm.proxy.pass_through_endpoints.muse_code_gateway import (
        _NativeMuseUsageObserver,
        _record_adapted_muse_tool_activity,
    )

    delivered_sse = bytearray()
    started_at = datetime.now(UTC)
    usage_observer = _NativeMuseUsageObserver()

    async def _provenance_iterator() -> Any:
        event_blocks = _iter_sse_event_blocks_with_separator(original_iterator)
        try:
            async for event_block, has_separator in event_blocks:
                lines = event_block.split("\n")
                data_indexes = [
                    index
                    for index, line in enumerate(lines)
                    if line == "data" or line.startswith("data:")
                ]
                if data_indexes:
                    data = "\n".join(
                        lines[index][5:].removeprefix(" ")
                        for index in data_indexes
                    )
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        event = None
                    if isinstance(event, dict):
                        encrypted_changed = _stamp_encrypted_reasoning_in_sse_event(
                            event, provenance
                        )
                        identity_changed = _stamp_route_identity_in_sse_event(
                            event, provenance
                        )
                        if encrypted_changed or identity_changed:
                            stamped_lines = [
                                line
                                for line in lines
                                if line != "data" and not line.startswith("data:")
                            ]
                            stamped_lines.insert(
                                data_indexes[0],
                                "data: "
                                + json.dumps(
                                    event, ensure_ascii=False, separators=(",", ":")
                                ),
                            )
                            event_block = "\n".join(stamped_lines)
                delivered = event_block + ("\n\n" if has_separator else "")
                if len(delivered_sse) < 8 * 1024 * 1024:
                    delivered_sse.extend(delivered.encode())
                usage_observer.feed(delivered.encode())
                yield delivered
        finally:
            try:
                if usage_observer.finish() is None:
                    await _record_adapted_muse_tool_activity(
                        request_payload={"model": adapter_model},
                        session_id="",
                        chunks=bytes(delivered_sse),
                        start_time=started_at,
                        end_time=datetime.now(UTC),
                        provider_bound_body=provider_bound_body,
                    )
            finally:
                try:
                    await event_blocks.aclose()
                finally:
                    close = getattr(original_iterator, "aclose", None)
                    if callable(close):
                        await close()

    return _provenance_iterator()


async def _perform_codex_auto_agent_muse_code_responses_request(
    *,
    request: Request,
    candidate: dict[str, Any],
    request_body: dict[str, Any],
    user_api_key_dict: Any | None = None,
) -> Response:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
        build_producer_provenance_from_egress_context,
        stamp_encrypted_reasoning_provenance_in_response,
        stamp_route_identity_in_response,
    )
    from litellm.proxy.pass_through_endpoints.muse_code_gateway import (
        MUSE_CODE_RESPONSES_UPSTREAM_URL,
        MUSE_CODE_ROUTE_FAMILY,
        proxy_muse_code_responses_candidate,
    )

    if candidate.get("route_family") != MUSE_CODE_ROUTE_FAMILY:
        raise ValueError("Muse Code alias candidates require muse_code.")
    adapter_model = candidate["model"]
    canonical_request_body = request_body
    resolved_request_body = dict(request_body)
    resolved_request_body["model"] = adapter_model
    request_body, _adapted_custom_tools = (
        _adapt_codex_custom_tools_to_functions_from_request_body(
            resolved_request_body
        )
    )
    metadata = request_body.get("litellm_metadata")
    identity_request_body = {
        "model": adapter_model,
        "litellm_metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }
    provenance = build_producer_provenance_from_egress_context(
        request_body=identity_request_body,
        custom_llm_provider=MUSE_CODE_ROUTE_FAMILY,
        route_family=MUSE_CODE_ROUTE_FAMILY,
    )
    response = await proxy_muse_code_responses_candidate(
        request=request,
        request_body=request_body,
        inbound_model_alias=(
            identity_request_body["litellm_metadata"].get("requested_model_alias")
            or canonical_request_body.get("model")
        ),
        user_api_key_dict=user_api_key_dict,
    )
    response = await _validate_codex_auto_agent_responses_payload(
        response,
        adapter_model=adapter_model,
        adapter="codex_auto_agent_muse_code_responses",
        adapter_label="Muse Code",
        intake_context=_build_malformed_tool_call_intake_context(
            request,
            canonical_request_body,
            adapter="codex_auto_agent_muse_code_responses",
            upstream_url=MUSE_CODE_RESPONSES_UPSTREAM_URL,
            provider=MUSE_CODE_ROUTE_FAMILY,
        ),
        codex_request=request,
        request_body=canonical_request_body,
    )
    if isinstance(response, StreamingResponse):
        # Apply after validation so both lazy forwarding and exhausted replay
        # retain this candidate's identity, independent of HTTP chunking.
        response.body_iterator = _muse_code_alias_tool_activity_stream(
            response.body_iterator,
            provenance=provenance,
            adapter_model=adapter_model,
            provider_bound_body=canonical_request_body,
        )
        response = _bind_responses_wire_stream(
            response,
            request=request,
            adapter_model=adapter_model,
        )
        setattr(response, "_aawm_session_owner_promotion_deferred", True)
    else:
        response_body = json.loads(response.body)
        stamp_encrypted_reasoning_provenance_in_response(response_body, provenance)
        stamp_route_identity_in_response(response_body, provenance)
        response.body = json.dumps(
            response_body, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        response.headers["content-length"] = str(len(response.body))
    return response


async def _perform_codex_auto_agent_native_openai_request(
    *,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    target_url: str,
    api_key: Optional[str],
    forward_headers: bool,
    request_body: dict[str, Any],
    custom_headers: Optional[dict[str, str]] = None,
) -> Response:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
        guard_openai_encrypted_reasoning_egress,
    )

    # Managed Codex Responses egress is always streamed and unpersisted,
    # including nested alias candidates that bypass direct-route shaping.
    request_body = normalize_codex_collaboration_dispatch_body(
        dict(request_body),
        request=request,
    )
    request_body, _encrypted_reasoning_disposition = (
        guard_openai_encrypted_reasoning_egress(
            request_body,
            url=target_url,
            egress_credential_family=(
                "openai" if custom_headers is not None or forward_headers else None
            ),
            custom_llm_provider=litellm.LlmProviders.OPENAI.value,
            model=request_body.get("model"),
        )
    )
    request_body["stream"] = True
    request_body["store"] = False
    is_streaming_request = True
    # Managed alias candidates arrive through the alias candidate loop. That
    # owner owns hidden retries; its candidate coordinator supplies the shared
    # budget when eligible. Tests and other direct callers retain the stock
    # hidden transport retries used by pass_through_request's default path.
    caller_managed_hidden_retry = (
        getattr(
            getattr(request, "state", None),
            "aawm_alias_candidate_dispatch_active",
            False,
        )
        is True
    )
    resolved_headers = (
        dict(custom_headers)
        if custom_headers is not None
        else BaseOpenAIPassThroughHandler._assemble_headers(
            api_key=api_key,
            request=request,
        )
    )
    try:
        return await pass_through_request(
            request=request,
            target=target_url,
            custom_headers=resolved_headers,
            user_api_key_dict=user_api_key_dict,
            forward_headers=forward_headers,
            stream=is_streaming_request,
            custom_body=request_body,
            custom_llm_provider=litellm.LlmProviders.OPENAI.value,
            egress_credential_family=(
                "codex_oauth"
                if custom_headers is not None
                else None
            ),
            expected_target_family=(
                "codex_oauth"
                if custom_headers is not None
                else "openai"
            ),
            # RR-054 #24
            retryable_upstream_status_codes=list(_AAWM_ALIAS_CANDIDATE_RETRYABLE_UPSTREAM_STATUS_CODES_DEFAULT),
            caller_managed_hidden_retry=caller_managed_hidden_retry,
            egress_selected_openai_headers=(
                dict(custom_headers) if custom_headers is not None else None
            ),
        )
    except Exception as exc:
        provider_returned = bool(getattr(exc, "_aawm_provider_returned", False))
        native_openai_error_context = {
            "target_url": target_url,
            "custom_llm_provider": litellm.LlmProviders.OPENAI.value,
            "provider_returned": provider_returned,
            "expected_model": request_body.get("model"),
        }
        if _codex_native_openai_candidate_unavailable_detail(
            exc,
            **native_openai_error_context,
        ) is not None:
            _raise_codex_native_openai_auto_agent_candidate_unavailable(
                exc,
                **native_openai_error_context,
            )
        raise


async def _perform_codex_auto_agent_grok_native_responses_request(
    *,
    endpoint: str,
    request: Request,
    user_api_key_dict: Any,
    request_body: dict[str, Any],
) -> Response:
    from litellm.secret_managers.grok_native_version_contract import (
        GrokNativeVersionError,
        GrokNativeVersionPreflightError,
    )

    stamp_grok_native_pc16_validation(request, request_body)
    canonical_request_body = copy.deepcopy(request_body)
    _refine_codex_collaboration_wait_timeout_schema(
        canonical_request_body,
        adapter_model=str(request_body.get("model") or ""),
    )
    adapted_request_body = copy.deepcopy(canonical_request_body)
    (
        adapted_request_body,
        _adapted_custom_tools,
    ) = _adapt_codex_custom_tools_to_functions_from_request_body(
        adapted_request_body
    )
    (
        adapted_request_body,
        _adapted_namespace_tools,
    ) = _adapt_codex_namespace_tools_to_functions_from_request_body(
        adapted_request_body
    )
    (
        adapted_request_body,
        _tool_description_patch_events,
    ) = _apply_codex_tool_description_patches_to_request_body(
        adapted_request_body
    )
    (
        adapted_request_body,
        _unsupported_hosted_tools,
    ) = _drop_unsupported_codex_hosted_tools_from_request_body(adapted_request_body)
    (
        adapted_request_body,
        _unsupported_request_params,
    ) = _drop_unsupported_codex_request_params_from_request_body(adapted_request_body)
    (
        adapted_request_body,
        _unsupported_input_items,
    ) = _drop_unsupported_codex_input_items_from_request_body(adapted_request_body)
    (
        adapted_request_body,
        _removed_tool_choice,
    ) = _drop_tool_choice_without_tools_from_request_body(adapted_request_body)
    try:
        grok_context = await BaseOpenAIPassThroughHandler._prepare_openai_grok_native_oauth_context(
            endpoint=endpoint,
            request=request,
            request_body=adapted_request_body,
            extra_headers={},
        )
    except GrokNativeVersionError as exc:
        raise GrokNativeVersionPreflightError(
            "Grok native version preflight failed"
        ) from exc
    except Exception as exc:
        if _grok_native_candidate_unavailable_detail(exc) is not None:
            _raise_grok_native_auto_agent_candidate_unavailable(exc)
        raise
    if grok_context is None:
        _raise_grok_native_auto_agent_candidate_unavailable(
            Exception("Grok native Codex auto-agent candidate requires a managed " "Grok OIDC credential.")
        )
    assert grok_context is not None
    _, grok_headers, grok_prepared_body, updated_url = grok_context
    try:
        response = await pass_through_request(
            request=request,
            target=updated_url,
            custom_headers=grok_headers,
            user_api_key_dict=user_api_key_dict,
            forward_headers=False,
            stream=bool(grok_prepared_body.get("stream")),
            custom_body=grok_prepared_body,
            custom_llm_provider=litellm.LlmProviders.XAI.value,
            egress_credential_family=GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
            expected_target_family=GROK_NATIVE_OAUTH_ROUTE_FAMILY,
            retryable_upstream_status_codes=[
                429,
                *_AAWM_ALIAS_CANDIDATE_RETRYABLE_UPSTREAM_STATUS_CODES,
            ],
            caller_managed_hidden_retry=True,
            defer_session_owner_promotion=True,
            responses_wire_owned=True,
        )
    except Exception as exc:
        if _grok_native_candidate_unavailable_detail(exc) is not None:
            _raise_grok_native_auto_agent_candidate_unavailable(exc)
        raise
    grok_adapter_model = str(
        grok_prepared_body.get("model") or request_body.get("model") or "unknown-model"
    )
    grok_intake_context = _build_malformed_tool_call_intake_context(
        request,
        canonical_request_body,
        adapter="codex_auto_agent_grok_native_responses",
        upstream_url=str(updated_url),
        provider="grok",
    )
    grok_rollup_kwargs = _build_adapted_route_rollup_kwargs(
        (
            grok_prepared_body.get("litellm_metadata")
            if isinstance(grok_prepared_body.get("litellm_metadata"), dict)
            else {}
        )
    )
    if isinstance(response, StreamingResponse):
        response = _bind_responses_stream_timeout_terminalizer(
            response,
            adapter_model=grok_adapter_model,
            adapter_label="Grok native",
            provider="grok",
            intake_context=grok_intake_context,
            rollup_kwargs=grok_rollup_kwargs,
        )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesWireDisposition,
    )

    try:
        response = _maybe_wrap_xai_passthrough_responses_stream(
            response,
            request=request,
            request_body=canonical_request_body,
            route_family="codex_auto_agent_grok_native_responses",
            resolved_model=grok_prepared_body.get("model")
            or request_body.get("model"),
            egress_credential_family=GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
        )
        validated_response = await _validate_codex_auto_agent_responses_payload(
            response,
            adapter_model=grok_adapter_model,
            adapter="codex_auto_agent_grok_native_responses",
            adapter_label="Grok native",
            intake_context=grok_intake_context,
            codex_request=request,
            request_body=canonical_request_body,
        )
        if isinstance(validated_response, StreamingResponse):
            validated_response = _bind_xai_responses_wire_stream(
                validated_response,
                request=request,
                adapter_model=grok_adapter_model,
            )
    except asyncio.CancelledError:
        await _abort_xai_responses_prefetch(
            response,
            OpenAIResponsesWireDisposition.CANCELLED,
        )
        raise
    except BaseException:
        await _abort_xai_responses_prefetch(
            response,
            OpenAIResponsesWireDisposition.FAILED,
        )
        raise
    if getattr(validated_response, "body_iterator", None) is not None:
        setattr(validated_response, "_aawm_session_owner_promotion_deferred", True)
    return validated_response


async def _perform_codex_auto_agent_oa_xai_responses_request(
    *,
    endpoint: str,
    request: Request,
    user_api_key_dict: Any,
    request_body: dict[str, Any],
) -> Response:
    canonical_request_body = copy.deepcopy(request_body)
    _refine_codex_collaboration_wait_timeout_schema(
        canonical_request_body,
        adapter_model=str(request_body.get("model") or ""),
    )
    (
        adapted_request_body,
        _adapted_custom_tools,
    ) = _adapt_codex_custom_tools_to_functions_from_request_body(
        copy.deepcopy(canonical_request_body)
    )
    (
        adapted_request_body,
        _adapted_namespace_tools,
    ) = _adapt_codex_namespace_tools_to_functions_from_request_body(
        adapted_request_body
    )
    (
        adapted_request_body,
        _tool_description_patch_events,
    ) = _apply_codex_tool_description_patches_to_request_body(
        adapted_request_body
    )
    try:
        oa_xai_context = await BaseOpenAIPassThroughHandler._prepare_openai_oa_xai_context(
            endpoint=endpoint,
            request=request,
            request_body=adapted_request_body,
        )
    except Exception as exc:
        if _xai_oauth_candidate_unavailable_detail(exc) is not None:
            _raise_xai_oauth_auto_agent_candidate_unavailable(exc)
        raise
    if oa_xai_context is None:
        _raise_xai_oauth_auto_agent_candidate_unavailable(
            Exception("Codex auto-agent xAI OAuth candidate requires a managed xAI " "OAuth credential.")
        )
    assert oa_xai_context is not None
    _, oa_xai_api_key, oa_xai_prepared_body, updated_url = oa_xai_context
    try:
        response = await pass_through_request(
            request=request,
            target=updated_url,
            custom_headers=BaseOpenAIPassThroughHandler._assemble_xai_oauth_headers(
                api_key=oa_xai_api_key,
                request=request,
            ),
            user_api_key_dict=user_api_key_dict,
            forward_headers=False,
            stream=bool(oa_xai_prepared_body.get("stream")),
            custom_body=oa_xai_prepared_body,
            custom_llm_provider=litellm.LlmProviders.XAI.value,
            egress_credential_family=XAI_OAUTH_CREDENTIAL_FAMILY,
            expected_target_family=XAI_OAUTH_ROUTE_FAMILY,
            managed_xai_oauth_request=True,
            blocked_pass_through_prefixed_headers=[
                "authorization",
                "api-key",
                "x-api-key",
            ],
            retryable_upstream_status_codes=[
                429,
                *_AAWM_ALIAS_CANDIDATE_RETRYABLE_UPSTREAM_STATUS_CODES,
            ],
            caller_managed_hidden_retry=True,
            defer_session_owner_promotion=True,
            responses_wire_owned=True,
        )
    except Exception as exc:
        if _xai_oauth_candidate_unavailable_detail(exc) is not None:
            _raise_xai_oauth_auto_agent_candidate_unavailable(exc)
        raise
    xai_adapter_model = str(
        oa_xai_prepared_body.get("model")
        or canonical_request_body.get("model")
        or "unknown-model"
    )
    xai_intake_context = _build_malformed_tool_call_intake_context(
        request,
        canonical_request_body,
        adapter="codex_auto_agent_xai_oauth_responses",
        upstream_url=str(updated_url),
        provider="xai",
    )
    xai_rollup_kwargs = _build_adapted_route_rollup_kwargs(
        (
            oa_xai_prepared_body.get("litellm_metadata")
            if isinstance(oa_xai_prepared_body.get("litellm_metadata"), dict)
            else {}
        )
    )
    if isinstance(response, StreamingResponse):
        response = _bind_responses_stream_timeout_terminalizer(
            response,
            adapter_model=xai_adapter_model,
            adapter_label="xAI OAuth",
            provider="xai",
            intake_context=xai_intake_context,
            rollup_kwargs=xai_rollup_kwargs,
        )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
        OpenAIResponsesWireDisposition,
    )

    try:
        response = _maybe_wrap_xai_passthrough_responses_stream(
            response,
            request=request,
            request_body=canonical_request_body,
            route_family="codex_auto_agent_xai_oauth_responses",
            resolved_model=oa_xai_prepared_body.get("model")
            or canonical_request_body.get("model"),
            egress_credential_family=XAI_OAUTH_CREDENTIAL_FAMILY,
        )
        validated_response = await _validate_codex_auto_agent_responses_payload(
            response,
            adapter_model=xai_adapter_model,
            adapter="codex_auto_agent_xai_oauth_responses",
            adapter_label="xAI OAuth",
            intake_context=xai_intake_context,
            codex_request=request,
            request_body=canonical_request_body,
        )
        if isinstance(validated_response, StreamingResponse):
            validated_response = _bind_xai_responses_wire_stream(
                validated_response,
                request=request,
                adapter_model=xai_adapter_model,
            )
    except asyncio.CancelledError:
        await _abort_xai_responses_prefetch(
            response,
            OpenAIResponsesWireDisposition.CANCELLED,
        )
        raise
    except BaseException:
        await _abort_xai_responses_prefetch(
            response,
            OpenAIResponsesWireDisposition.FAILED,
        )
        raise
    if getattr(validated_response, "body_iterator", None) is not None:
        setattr(validated_response, "_aawm_session_owner_promotion_deferred", True)
    return validated_response


def _bind_responses_stream_timeout_terminalizer(
    response: StreamingResponse,
    *,
    adapter_model: str,
    adapter_label: str,
    provider: str,
    intake_context: Optional[dict[str, Any]],
    rollup_kwargs: dict[str, Any],
    stream_error_callback: Optional[Any] = None,
) -> StreamingResponse:
    if _aawm_alias_streaming._get_stream_timeout_terminalizer(response) is not None:
        return response

    finalized = False

    async def _terminalize(
        exc: BaseException,
        progress: Any,
    ) -> list[Any]:
        nonlocal finalized
        if finalized:
            return []
        finalized = True
        if not isinstance(exc, Exception):
            raise exc

        import time
        from datetime import datetime, timedelta, timezone

        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )
        from litellm.types.passthrough_endpoints.pass_through_endpoints import (
            EndpointType,
        )

        identity = intake_context if isinstance(intake_context, dict) else {}
        failure_context = {
            key: identity.get(key)
            for key in (
                "request_id",
                "litellm_call_id",
                "trace_id",
                "session_id",
                "endpoint",
                "upstream_url",
                "model_alias",
                "route_family",
            )
            if identity.get(key) is not None
        }
        failure_context.update(
            {
                "provider": provider,
                "model": adapter_model,
                "adapter_label": adapter_label,
                "failure_kind": "streaming_upstream_read_timeout",
                "stream_failure_stage": "stream_interrupted_after_first_byte",
                "stream_chunks_seen": progress.chunk_count,
                "stream_bytes_seen": progress.total_emitted_bytes,
                "stream_hidden_retry_safe": False,
                "status_code": 504,
            }
        )
        if progress.last_emission_timestamp is not None:
            idle_seconds = max(
                0.0,
                time.monotonic() - progress.last_emission_timestamp,
            )
            failure_context["stream_last_emission_at"] = (
                datetime.now(timezone.utc) - timedelta(seconds=idle_seconds)
            ).isoformat()
            failure_context["stream_idle_ms"] = round(idle_seconds * 1000.0, 3)

        litellm_params = rollup_kwargs.get("litellm_params")
        metadata = (
            litellm_params.get("metadata")
            if isinstance(litellm_params, dict)
            and isinstance(litellm_params.get("metadata"), dict)
            else None
        )
        if isinstance(metadata, dict):
            if metadata.get("aawm_stream_terminal_emitted"):
                return []
            metadata.update(failure_context)
            metadata["aawm_stream_interrupted"] = True
            metadata["aawm_stream_terminal_emitted"] = True
            metadata["aawm_route_rollup_turn_suppressed"] = True
            metadata["aawm_route_rollup_turn_recorded"] = True

        _emit_aawm_terminal_error(
            {
                "event_type": "responses_stream_terminal",
                "endpoint": identity.get("endpoint"),
                "alias_family": identity.get("route_family") or adapter_label,
                "alias_model": (
                    identity.get("model_alias")
                    or identity.get("requested_model_alias")
                    or adapter_model
                ),
                "selected_provider": identity.get("provider") or provider,
                "selected_model": adapter_model,
                "selected_route": (
                    identity.get("route_family") or identity.get("upstream_url")
                ),
                "status_code": 504,
                "error_code": "streaming_upstream_read_timeout",
                "failure_class": "streaming_upstream_read_timeout",
                "failure_phase": failure_context["stream_failure_stage"],
                "attempted_provider_call": True,
                "redispatch_required": False,
                "terminal_outcome": "failed",
                "fallback_result": "none",
                "attempt_count": (
                    metadata.get("attempt_count")
                    if isinstance(metadata, dict)
                    else None
                ),
                "correlation_id": (
                    identity.get("litellm_call_id")
                    or identity.get("request_id")
                    or identity.get("trace_id")
                ),
            },
            marker=metadata if isinstance(metadata, dict) else identity,
        )

        PassThroughStreamingHandler._record_post_first_byte_stream_terminal_rollup(
            success_handler_kwargs=rollup_kwargs,
            failure_context=failure_context,
            exc=exc,
        )

        terminal_event = (
            stream_error_callback(exc)
            if stream_error_callback is not None
            else None
        )
        if terminal_event is not None:
            rendered = (
                terminal_event.decode("utf-8", errors="replace")
                if isinstance(terminal_event, bytes)
                else str(terminal_event)
            )
            chunks = [terminal_event]
            if "data: [DONE]" not in rendered:
                chunks.append("data: [DONE]\n\n")
            return chunks

        terminal_chunks, _terminal_payload = (
            PassThroughStreamingHandler._build_post_first_byte_terminal_stream_chunks(
                endpoint_type=EndpointType.OPENAI,
                url_route="https://api.openai.com/v1/responses",
                custom_llm_provider=provider,
                failure_context=failure_context,
                exc=exc,
            )
        )

        return terminal_chunks

    return _aawm_alias_streaming._bind_stream_timeout_terminalizer(
        response,
        _terminalize,
    )


async def _validate_codex_auto_agent_openrouter_responses_stream(  # noqa: PLR0915
    response: StreamingResponse,
    *,
    adapter_model: str,
    intake_context: Optional[dict[str, Any]] = None,
    request_body: Optional[dict[str, Any]] = None,
) -> StreamingResponse:
    """Validate native OpenRouter Responses with one incremental SSE machine.

    Commitment, terminal policy, latency, and route stamping follow complete
    frames plus one bounded precommit hold. They do not depend on whether a
    prefix peek would have exhausted.
    """

    metadata: dict[str, Any] = {}
    if isinstance(request_body, dict):
        raw_metadata = request_body.get("litellm_metadata")
        if isinstance(raw_metadata, dict):
            metadata = raw_metadata
    provider = "openrouter"
    if isinstance(intake_context, dict) and intake_context.get("provider"):
        provider = str(intake_context["provider"])
    response = _bind_responses_stream_timeout_terminalizer(
        response,
        adapter_model=adapter_model,
        adapter_label="OpenRouter",
        provider=provider,
        intake_context=intake_context,
        rollup_kwargs=_build_adapted_route_rollup_kwargs(metadata),
    )

    import codecs

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
        stamp_route_identity_in_sse_chunk,
    )
    from litellm.proxy.pass_through_endpoints.streaming_handler import (
        PassThroughStreamingHandler,
    )

    adapter = "codex_auto_agent_openrouter_responses"
    adapter_label = "OpenRouter"
    identity_request_body = request_body if isinstance(request_body, dict) else None
    event_summaries: list[dict[str, Any]] = []
    max_chunks = _AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS
    max_bytes = _AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES
    original_iterator = response.body_iterator
    decoder = codecs.getincrementaldecoder("utf-8")()
    parser_buffer = ""
    parser_original_bytes = 0
    trailing_cr = False
    decoder_failed = False
    committed = False
    saw_substantive = False
    saw_content = False
    saw_failed = False
    complete_frame_count = 0
    first_error_payload: Optional[dict[str, Any]] = None
    terminal_response: Optional[dict[str, Any]] = None
    terminal_event_type: Optional[str] = None
    terminal_seen = False
    frozen_precommit_action: Optional[str] = None
    frozen_precommit_complete = False
    frozen_precommit_terminal_seen = False
    frozen_precommit_saw_content = False
    held_chunks: list[Any] = []
    held_bytes = 0
    empty_success_body = {
        "model": adapter_model,
        "status": "completed",
        "output": [],
    }
    state: dict[str, Any] = {
        "complete": False,
        "valid": False,
        "terminal_seen": False,
        "terminal_status": None,
        "invalid": False,
        "reason": "awaiting_precommit",
    }

    def _set_state(**updates: Any) -> None:
        state.update(updates)
        setattr(response, "_aawm_responses_validation_state", state)
        setattr(
            response,
            "_aawm_responses_validation_complete",
            bool(state.get("complete")),
        )
        setattr(
            response,
            "_aawm_responses_validation_valid",
            bool(state.get("valid")),
        )

    def _mark_invalid(reason: str) -> None:
        if not state.get("invalid"):
            state["invalid"] = True
        _set_state(
            complete=True,
            valid=False,
            reason=reason,
        )

    def _stamp(raw_chunk: Any) -> Any:
        return stamp_route_identity_in_sse_chunk(
            raw_chunk,
            request_body=identity_request_body,
        )

    def _decoder_held_bytes() -> int:
        buffered = decoder.getstate()[0]
        if isinstance(buffered, (bytes, bytearray)):
            return len(buffered)
        return 0

    def _incomplete_buffer_bytes() -> int:
        incomplete = parser_original_bytes
        if trailing_cr:
            incomplete += 1
        return incomplete + _decoder_held_bytes()

    def _hold_exceeded(*, include_incomplete: bool = True) -> bool:
        incomplete = _incomplete_buffer_bytes() if include_incomplete else 0
        return (
            len(held_chunks) >= max(0, max_chunks)
            or (held_bytes + incomplete) > max(0, max_bytes)
        )

    def _normalize_sse_text(text: str) -> tuple[str, list[int]]:
        normalized_chars: list[str] = []
        original_widths: list[int] = []
        index = 0
        length = len(text)
        while index < length:
            char = text[index]
            if char == "\r" and index + 1 < length and text[index + 1] == "\n":
                normalized_chars.append("\n")
                original_widths.append(2)
                index += 2
                continue
            if char == "\r":
                normalized_chars.append("\n")
                original_widths.append(1)
                index += 1
                continue
            normalized_chars.append(char)
            original_widths.append(len(char.encode("utf-8")))
            index += 1
        return "".join(normalized_chars), original_widths

    def _raise_empty_success(response_body: Optional[dict[str, Any]] = None) -> None:
        _raise_codex_auto_agent_empty_success_response(
            response_body=response_body or empty_success_body,
            adapter_model=adapter_model,
            stream_event_summaries=event_summaries,
        )

    def _apply_terminal_policy(*, raise_errors: bool) -> None:
        if state.get("complete"):
            return
        body = terminal_response
        if body is None:
            _mark_invalid("missing_terminal_response")
            if raise_errors:
                _raise_empty_success()
            return
        if _is_codex_auto_agent_empty_success_responses_body(body):
            _mark_invalid("empty_success")
            if raise_errors:
                _raise_empty_success(body)
            return
        if _is_codex_auto_agent_malformed_tool_call_text_output(body):
            _mark_invalid("malformed_tool_call_text")
            if raise_errors:
                _raise_codex_auto_agent_malformed_tool_call_text_payload(
                    response_body=body,
                    adapter_model=adapter_model,
                    adapter=adapter,
                    adapter_label=adapter_label,
                    intake_context=intake_context,
                    stream_event_summaries=event_summaries,
                )
            return
        if _is_failed_responses_body(body):
            _mark_invalid("failed_response")
            if raise_errors:
                _raise_codex_auto_agent_failed_responses_payload(
                    response_body=body,
                    adapter_model=adapter_model,
                    adapter=adapter,
                    adapter_label=adapter_label,
                    stream_event_summaries=event_summaries,
                )
            return
        _set_state(
            complete=True,
            valid=True,
            terminal_seen=True,
            terminal_status=body.get("status"),
            reason="validated_terminal_response",
        )

    def _raise_precommit_failure() -> None:
        body = terminal_response
        if body is None and isinstance(first_error_payload, dict):
            nested = first_error_payload.get("response")
            if isinstance(nested, dict):
                body = nested
            else:
                body = {
                    "status": "failed",
                    "error": first_error_payload,
                    "output": [],
                }
        if isinstance(body, dict):
            if _is_codex_auto_agent_empty_success_responses_body(body):
                _raise_empty_success(body)
            if _is_codex_auto_agent_malformed_tool_call_text_output(body):
                _raise_codex_auto_agent_malformed_tool_call_text_payload(
                    response_body=body,
                    adapter_model=adapter_model,
                    adapter=adapter,
                    adapter_label=adapter_label,
                    intake_context=intake_context,
                    stream_event_summaries=event_summaries,
                )
            _raise_codex_auto_agent_failed_responses_payload(
                response_body=body,
                adapter_model=adapter_model,
                adapter=adapter,
                adapter_label=adapter_label,
                stream_event_summaries=event_summaries,
            )
        _raise_empty_success()

    def _capture_complete_frame(event_block: str, original_frame_bytes: int) -> None:
        nonlocal saw_substantive, saw_content, saw_failed, first_error_payload
        nonlocal terminal_response, terminal_event_type, terminal_seen
        nonlocal complete_frame_count, held_bytes
        if frozen_precommit_action in {"fail", "fail_empty"}:
            return
        complete_frame_count += 1
        try:
            held_bytes += original_frame_bytes
            frame_bytes = (event_block + "\n\n").encode("utf-8")
            (
                decision,
                error_payload,
                inspected_event_type,
                _commitment_reason,
            ) = PassThroughStreamingHandler._inspect_responses_pre_commit_chunks(
                [frame_bytes]
            )
            if decision == "substantive":
                saw_substantive = True
                if inspected_event_type not in {"response.completed", "response.done"}:
                    saw_content = True
            elif decision == "failed":
                saw_failed = True
                if first_error_payload is None and isinstance(error_payload, dict):
                    first_error_payload = error_payload
            event_name: Optional[str] = None
            data_lines: list[str] = []
            for line in event_block.splitlines():
                if line.startswith("event:"):
                    event_name = line.partition(":")[2].strip() or None
                elif line.startswith("data:"):
                    data_lines.append(line.partition(":")[2].lstrip())
            if not data_lines:
                return
            data_text = "\n".join(data_lines).strip()
            if not data_text or data_text == "[DONE]":
                return
            try:
                payload = json.loads(data_text)
            except Exception:  # noqa: BLE001
                return
            if not isinstance(payload, dict):
                return
            payload_type = payload.get("type")
            event_type = payload_type if isinstance(payload_type, str) else event_name
            if not isinstance(event_type, str) or not event_type.strip():
                return
            if len(event_summaries) < 50:
                event_summaries.append({"type": event_type})
            if event_type not in {
                "response.completed",
                "response.done",
                "response.failed",
                "response.incomplete",
            }:
                return
            if terminal_seen:
                _mark_invalid("event_after_terminal")
                return
            terminal_event_type = event_type
            terminal_seen = True
            response_payload = payload.get("response")
            terminal_response = (
                response_payload if isinstance(response_payload, dict) else None
            )
            _set_state(
                terminal_seen=True,
                terminal_status=(
                    terminal_response.get("status")
                    if isinstance(terminal_response, dict)
                    else None
                ),
            )
        finally:
            _note_precommit_frame_boundary()

    def _consume_sse_text(text: str, *, final: bool = False) -> None:
        nonlocal parser_buffer, parser_original_bytes, trailing_cr
        if decoder_failed or frozen_precommit_action in {"fail", "fail_empty"}:
            return
        if trailing_cr:
            text = f"\r{text}"
            trailing_cr = False
        deferred_trailing_cr = False
        if text.endswith("\r"):
            text = text[:-1]
            deferred_trailing_cr = True
        normalized, new_original_widths = _normalize_sse_text(text)
        parser_buffer, parser_original_bytes, deferred_trailing_cr = (
            _split_complete_sse_frames(
                text=normalized,
                buffered_text=parser_buffer,
                buffered_original_bytes=parser_original_bytes,
                new_original_widths=new_original_widths,
                deferred_trailing_cr=deferred_trailing_cr,
            )
        )
        if not final:
            trailing_cr = deferred_trailing_cr
            return
        if frozen_precommit_action in {"fail", "fail_empty"}:
            parser_buffer = ""
            parser_original_bytes = 0
            return
        if deferred_trailing_cr:
            parser_buffer += "\n"
            parser_original_bytes += 1
        leftover_event = parser_buffer
        leftover_bytes = parser_original_bytes
        parser_buffer = ""
        parser_original_bytes = 0
        if leftover_event:
            _capture_complete_frame(leftover_event, leftover_bytes)

    def _split_complete_sse_frames(
        *,
        text: str,
        buffered_text: str,
        buffered_original_bytes: int,
        new_original_widths: list[int],
        deferred_trailing_cr: bool,
    ) -> tuple[str, int, bool]:
        leftover_text = buffered_text
        leftover_original_bytes = buffered_original_bytes
        leftover_chars = len(leftover_text)
        pending = leftover_text + text
        new_consumed_chars = 0
        while pending:
            delimiter_index = pending.find("\n\n")
            if delimiter_index < 0:
                return (
                    pending,
                    leftover_original_bytes
                    + sum(new_original_widths[new_consumed_chars:]),
                    deferred_trailing_cr,
                )
            event_block = pending[:delimiter_index]
            frame_chars = delimiter_index + 2
            from_new = frame_chars - leftover_chars
            original_frame_bytes = leftover_original_bytes + sum(
                new_original_widths[
                    new_consumed_chars : new_consumed_chars + from_new
                ]
            )
            leftover_chars = 0
            leftover_original_bytes = 0
            new_consumed_chars += from_new
            pending = pending[frame_chars:]
            _capture_complete_frame(event_block, original_frame_bytes)
            if frozen_precommit_action in {"fail", "fail_empty"}:
                return "", 0, False
        return "", 0, deferred_trailing_cr

    def _decode_chunk_text(raw_chunk: Any) -> str:
        nonlocal decoder_failed
        if decoder_failed:
            return ""
        try:
            if isinstance(raw_chunk, bytes):
                return decoder.decode(raw_chunk)
            if isinstance(raw_chunk, bytearray):
                return decoder.decode(bytes(raw_chunk))
            if isinstance(raw_chunk, str):
                return raw_chunk
            return ""
        except UnicodeDecodeError:
            decoder_failed = True
            return ""

    def _feed_chunk(raw_chunk: Any) -> None:
        _consume_sse_text(_decode_chunk_text(raw_chunk))

    def _compute_precommit_action(*, include_incomplete: bool = True) -> str:
        if decoder_failed:
            return "fail_empty"
        if saw_failed and not saw_content:
            return "fail"
        if saw_substantive or terminal_seen:
            return "commit"
        if _hold_exceeded(include_incomplete=include_incomplete):
            if complete_frame_count == 0:
                return "fail_empty"
            return "commit"
        return "hold"

    def _note_precommit_frame_boundary() -> None:
        nonlocal frozen_precommit_action, frozen_precommit_complete
        nonlocal frozen_precommit_terminal_seen, frozen_precommit_saw_content
        if committed or frozen_precommit_action is not None:
            return
        action = _compute_precommit_action(include_incomplete=False)
        if action != "hold":
            frozen_precommit_action = action
            frozen_precommit_complete = bool(state.get("complete"))
            frozen_precommit_terminal_seen = terminal_seen
            frozen_precommit_saw_content = saw_content

    def _precommit_action() -> str:
        if frozen_precommit_action is not None:
            return frozen_precommit_action
        return _compute_precommit_action()

    def _precommit_terminal_policy_boundary() -> tuple[bool, bool, bool]:
        if frozen_precommit_action is not None:
            return (
                frozen_precommit_complete,
                frozen_precommit_terminal_seen,
                frozen_precommit_saw_content,
            )
        return (bool(state.get("complete")), terminal_seen, saw_content)

    def _run_precommit_action(action: str) -> str:
        if action == "hold":
            return "hold"
        if action == "fail_empty":
            _raise_empty_success()
            raise AssertionError("unreachable")
        if action == "fail":
            _raise_precommit_failure()
            raise AssertionError("unreachable")
        complete_at_decision, terminal_at_decision, content_at_decision = (
            _precommit_terminal_policy_boundary()
        )
        if not complete_at_decision:
            if terminal_at_decision and not content_at_decision:
                _apply_terminal_policy(raise_errors=True)
            elif terminal_at_decision:
                _apply_terminal_policy(raise_errors=False)
        if terminal_seen and not state.get("complete"):
            _apply_terminal_policy(raise_errors=False)
        return "commit"

    _set_state()

    async def _validated_iterator() -> Any:
        nonlocal committed, decoder_failed
        try:
            async for raw_chunk in original_iterator:
                if not committed:
                    held_chunks.append(raw_chunk)
                    _feed_chunk(raw_chunk)
                    action = _run_precommit_action(_precommit_action())
                    if action != "commit":
                        continue
                    committed = True
                    if not state.get("complete"):
                        _set_state(reason="committed")
                    for held in held_chunks:
                        yield _stamp(held)
                    held_chunks.clear()
                    continue
                _feed_chunk(raw_chunk)
                if terminal_seen and not state.get("complete"):
                    _apply_terminal_policy(raise_errors=False)
                yield _stamp(raw_chunk)
            try:
                _consume_sse_text(decoder.decode(b"", final=True), final=True)
            except UnicodeDecodeError:
                decoder_failed = True
            if not committed:
                action = _run_precommit_action(_precommit_action())
                if action == "hold":
                    _raise_empty_success()
                    raise AssertionError("unreachable")
                committed = True
                for held in held_chunks:
                    yield _stamp(held)
                held_chunks.clear()
            if terminal_seen and not state.get("complete"):
                _apply_terminal_policy(raise_errors=False)
            elif not state.get("complete"):
                _mark_invalid("stream_closed_before_validation")
        except BaseException:
            if not committed:
                raise
            if not state.get("complete"):
                _mark_invalid(state.get("reason") or "invalid_stream")
            raise
        finally:
            close = getattr(original_iterator, "aclose", None)
            if callable(close):
                try:
                    await close()
                except BaseException:  # noqa: BLE001,S110
                    pass

    response.body_iterator = _validated_iterator()
    return response


def _raise_codex_auto_agent_missing_credential_preflight(
    *,
    message: str,
    exc: Optional[Exception] = None,
) -> Any:
    from litellm.proxy._types import ProxyException

    proxy_exc = ProxyException(
        message=message,
        type="invalid_request_error",
        param="model",
        code=400,
    )
    setattr(proxy_exc, "status_code", 400)
    setattr(proxy_exc, "candidate_status", "ineligible")
    setattr(proxy_exc, "ineligibility_reason", "preflight_skipped")
    setattr(proxy_exc, "failure_phase", "candidate_preflight")
    setattr(proxy_exc, "attempted_provider_call", False)
    setattr(
        proxy_exc,
        "detail",
        {
            "error": {
                "message": message,
                "code": "aawm_codex_auto_agent_candidate_ineligible",
            }
        },
    )
    raise proxy_exc from exc


async def _load_codex_auto_agent_opencode_zen_api_key(
    *,
    use_alias_candidate_probe: bool,
    load_api_key: Any,
) -> str:
    try:
        return await load_api_key(
            use_alias_candidate_probe=False,
        )
    except (FileNotFoundError, ValueError) as exc:
        if use_alias_candidate_probe:
            _raise_codex_auto_agent_missing_credential_preflight(
                message=(
                    "OpenCode Zen auto-agent candidate requires a valid "
                    f"OpenCode API-key credential: {exc}"
                ),
                exc=exc,
            )
        raise


async def _perform_codex_auto_agent_openrouter_responses_request(
    *,
    request: Request,
    user_api_key_dict: Any,
    endpoint: str,
    adapter_model: str,
    request_body: dict[str, Any],
    use_alias_candidate_probe: bool = False,
) -> Response:
    from litellm.proxy.pass_through_endpoints.providers.openrouter.runtime import (
        _require_openrouter_api_key,
        _require_openrouter_target_base,
    )

    openrouter_api_key = _require_openrouter_api_key(_get_openrouter_api_key())
    target_base_url = _require_openrouter_target_base(_get_openrouter_target_base())
    normalized_endpoint = BaseOpenAIPassThroughHandler._normalize_endpoint_for_target(
        endpoint=endpoint,
        base_target_url=target_base_url,
    )
    target_url = BaseOpenAIPassThroughHandler._join_url_paths(
        httpx.URL(target_base_url),
        normalized_endpoint,
        litellm.LlmProviders.OPENROUTER.value,
    )
    custom_headers: dict[str, Any] = BaseOpenAIPassThroughHandler._assemble_headers(
        api_key=openrouter_api_key,
        request=request,
    )
    custom_headers.update(_build_openrouter_default_headers())
    _annotate_request_scope_for_adapted_access_log(request, target_url)
    if isinstance(request_body, dict):
        request_body = _add_route_family_logging_metadata(
            request_body,
            CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY,
        )

    response = await _perform_openrouter_adapter_pass_through_request(
        adapter_model=adapter_model,
        log_warnings=not use_alias_candidate_probe,
        use_alias_candidate_probe=use_alias_candidate_probe,
        request=request,
        target=str(target_url),
        custom_headers=custom_headers,
        user_api_key_dict=user_api_key_dict,
        custom_body=request_body,
        forward_headers=False,
        allowed_forward_headers=[],
        allowed_pass_through_prefixed_headers=[],
        stream=bool(request_body.get("stream")),
        custom_llm_provider=litellm.LlmProviders.OPENROUTER.value,
        egress_credential_family="openrouter",
        expected_target_family="openrouter",
    )
    if isinstance(response, StreamingResponse):
        intake_context = _build_malformed_tool_call_intake_context(
            request,
            request_body,
            adapter="codex_auto_agent_openrouter_responses",
            upstream_url=str(target_url),
            provider="openrouter",
        )
        metadata = (
            request_body.get("litellm_metadata")
            if isinstance(request_body.get("litellm_metadata"), dict)
            else {}
        )
        response = _bind_responses_stream_timeout_terminalizer(
            response,
            adapter_model=adapter_model,
            adapter_label="OpenRouter",
            provider="openrouter",
            intake_context=intake_context,
            rollup_kwargs=_build_adapted_route_rollup_kwargs(metadata),
        )
        return await _validate_codex_auto_agent_openrouter_responses_stream(
            response,
            adapter_model=adapter_model,
            intake_context=intake_context,
            request_body=request_body if isinstance(request_body, dict) else None,
        )
    if isinstance(response, Response) and not isinstance(response, StreamingResponse):
        status_code = int(getattr(response, "status_code", 0) or 0)
        if status_code < 200 or status_code >= 300:
            return response
        try:
            def _reject_non_json_numeric_constant(constant: str) -> Any:
                raise ValueError(constant)

            response_body = json.loads(
                bytes(response.body).decode("utf-8"),
                parse_constant=_reject_non_json_numeric_constant,
            )
        except Exception:
            _raise_codex_auto_agent_invalid_responses_shape(
                response_body=response.body,
                adapter_model=adapter_model,
                adapter="codex_auto_agent_openrouter_responses",
                adapter_label="OpenRouter",
            )
        if not isinstance(response_body, dict):
            _raise_codex_auto_agent_invalid_responses_shape(
                response_body=response_body,
                adapter_model=adapter_model,
                adapter="codex_auto_agent_openrouter_responses",
                adapter_label="OpenRouter",
            )
        if _responses_body_is_unsuccessful(response_body):
            _raise_codex_auto_agent_failed_responses_payload(
                response_body=response_body,
                adapter_model=adapter_model,
                adapter="codex_auto_agent_openrouter_responses",
                adapter_label="OpenRouter",
            )
        if _is_codex_auto_agent_empty_success_responses_body(response_body):
            _raise_codex_auto_agent_empty_success_response(
                response_body=response_body,
                adapter_model=adapter_model,
            )
        if _is_codex_auto_agent_malformed_tool_call_text_output(response_body):
            _raise_codex_auto_agent_malformed_tool_call_text_payload(
                response_body=response_body,
                adapter_model=adapter_model,
                adapter="codex_auto_agent_openrouter_responses",
                adapter_label="OpenRouter",
                intake_context=_build_malformed_tool_call_intake_context(
                    request,
                    request_body,
                    adapter="codex_auto_agent_openrouter_responses",
                    upstream_url=str(target_url),
                    provider="openrouter",
                ),
            )
        if (
            response_body.get("status") != "completed"
            or not _is_responses_shaped_body(response_body)
        ):
            _raise_codex_auto_agent_invalid_responses_shape(
                response_body=response_body,
                adapter_model=adapter_model,
                adapter="codex_auto_agent_openrouter_responses",
                adapter_label="OpenRouter",
            )
    return response


async def _prepare_codex_kimi_chat_completions_adapter_route(
    *,
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
    prepared_request_body = _kimi_code_adapters.normalize_kimi_code_custom_tool_outputs(prepared_request_body)
    adapted_request_body, _adapted_custom_tools = _adapt_codex_custom_tools_to_functions_from_request_body(
        prepared_request_body
    )
    adapted_request_body, _adapted_namespace_tools = _adapt_codex_namespace_tools_to_functions_from_request_body(
        adapted_request_body
    )
    (
        adapted_request_body,
        _codex_tool_description_patch_events,
    ) = _apply_codex_tool_description_patches_to_request_body(adapted_request_body)
    adapted_request_body, _unsupported_hosted_tools = _drop_unsupported_codex_hosted_tools_from_request_body(
        adapted_request_body
    )
    adapted_request_body, _unsupported_input_items = _drop_unsupported_codex_input_items_from_request_body(
        adapted_request_body
    )
    adapted_request_body, _unsupported_request_params = (
        _drop_unsupported_codex_request_params_from_request_body(
            adapted_request_body
        )
    )
    adapted_request_body, _removed_tool_choice = _drop_tool_choice_without_tools_from_request_body(adapted_request_body)
    return await _kimi_code_adapters.prepare_codex_kimi_chat_completions_adapter_route(
        request=request,
        prepared_request_body=adapted_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )


async def _perform_codex_kimi_chat_completions_adapter_call(
    *,
    config: "_aawm_adapter_config.AnthropicCompletionAdapterConfig",
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    target_url: Union[str, httpx.URL],
    api_key: str,
    api_base: str,
    client_requested_stream: bool,
    completion_kwargs: Payload,
    request_input: Any,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    litellm_metadata: Payload,
    upstream_model: str,
) -> Response:
    """Execute Kimi chat completions and reuse the standard Responses wrapper."""
    from litellm.llms.kimi_code.adapters.responses_streaming import (
        KimiCodexResponsesStreamingIterator,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    _ = config
    _annotate_request_scope_for_adapted_access_log(request, httpx.URL(str(target_url)))
    _watermark_intake = None
    try:
        _watermark_intake = getattr(getattr(request, "state", None), "watermark_intake", None)
    except Exception:
        _watermark_intake = None
    _watermark_metadata = litellm_metadata if isinstance(litellm_metadata, dict) else {}
    _watermark_egress = apply_request_watermark_egress(
        body=completion_kwargs,
        intake=_watermark_intake,
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions", target_url),
        direction="request",
        metadata=_watermark_metadata,
        litellm_metadata=_watermark_metadata,
    )
    if isinstance(getattr(_watermark_egress, "body", None), dict):
        completion_kwargs = _watermark_egress.body
    completion_response = await litellm.acompletion(
        **completion_kwargs,
        api_key=api_key,
        api_base=api_base,
        litellm_metadata=litellm_metadata,
        proxy_server_request=_completion_adapter_proxy_server_request(
            request=request,
            body=prepared_request_body,
            litellm_metadata=litellm_metadata,
            headers=getattr(request, "headers", None),
        ),
        shared_session=_get_proxy_shared_aiohttp_session(),
    )
    _identity_request_body = (
        prepared_request_body
        if isinstance(prepared_request_body, dict)
        else (
            {"litellm_metadata": litellm_metadata}
            if isinstance(litellm_metadata, dict)
            else None
        )
    )
    if client_requested_stream:
        return StreamingResponse(
            _responses_sse_from_iterator(
                KimiCodexResponsesStreamingIterator(
                    model=upstream_model,
                    litellm_custom_stream_wrapper=completion_response,
                    request_input=request_input,
                    responses_api_request=responses_api_request,
                    custom_llm_provider=litellm.LlmProviders.KIMI_CODE.value,
                    litellm_metadata=litellm_metadata,
                ),
                request_body=_identity_request_body,
            ),
            media_type="text/event-stream",
        )
    responses_api_response = (
        LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            chat_completion_response=completion_response,
            request_input=request_input,
            responses_api_request=responses_api_request,
        )
    )
    return _build_responses_response_from_adapter_response(
        responses_api_response,
        request_body=_identity_request_body,
    )


async def _handle_codex_kimi_chat_completions_adapter_route(
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
    validator_request_body: dict[str, Any] | None = None,
) -> Response:
    _ = endpoint, fastapi_response, user_api_key_dict
    rollup_kwargs: dict[str, Any] = {}

    async def _prepare_and_emit_route_log(
        **kwargs: Any,
    ) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
        plan = await _prepare_codex_kimi_chat_completions_adapter_route(**kwargs)
        metadata = plan.perform_kwargs.get("litellm_metadata")
        if not isinstance(metadata, dict):
            metadata = plan.prepared_request_body.get("litellm_metadata")
        rollup_kwargs.update(_build_adapted_route_rollup_kwargs(metadata if isinstance(metadata, dict) else {}))
        _annotate_request_scope_for_adapted_access_log(request, plan.target_url)
        provider_bound_body = plan.perform_kwargs.get("completion_kwargs")
        if not isinstance(provider_bound_body, dict):
            provider_bound_body = None
        _emit_adapted_route_access_log(
            request=request,
            target_url=str(plan.target_url),
            request_body=plan.prepared_request_body,
            rollup_kwargs=rollup_kwargs,
            adapter_label="Kimi Code",
            provider_bound_body=provider_bound_body,
        )
        return plan

    response = await _aawm_adapter_driver.run_completion_adapter_route(
        prepare=_prepare_and_emit_route_log,
        perform=_perform_codex_kimi_chat_completions_adapter_call,
        request=request,
        prepared_request_body=prepared_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )
    intake_context = _build_malformed_tool_call_intake_context(
        request,
        prepared_request_body,
        adapter="codex_kimi_chat_completions_adapter",
        provider="kimi_code",
    )
    if isinstance(response, StreamingResponse):
        response = _bind_responses_stream_timeout_terminalizer(
            response,
            adapter_model=adapter_model,
            adapter_label="Kimi Code",
            provider="kimi_code",
            intake_context=intake_context,
            rollup_kwargs=rollup_kwargs,
        )
    validated_response = await _validate_codex_auto_agent_responses_payload(
        response,
        adapter_model=adapter_model,
        adapter="codex_kimi_chat_completions_adapter",
        adapter_label="Kimi Code",
        intake_context=intake_context,
        codex_request=request,
        request_body=(
            validator_request_body
            if validator_request_body is not None
            else prepared_request_body
        ),
    )
    if isinstance(validated_response, StreamingResponse):
        validated_response = _bind_responses_wire_stream(
            validated_response, request=request, adapter_model=adapter_model
        )
        return _record_adapted_completed_route_rollup_after_stream(
            validated_response,
            rollup_kwargs,
            adapter_label="Kimi Code",
        )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="Kimi Code",
    )
    return validated_response


def _begin_alibaba_ciphertext_subattempt(*, ordinal: int) -> float:
    return begin_alibaba_ciphertext_subattempt(ordinal=ordinal)


def _finish_alibaba_ciphertext_subattempt(started_at: float, **payload: Any) -> None:
    finish_alibaba_ciphertext_subattempt(started_at, **payload)


def _alibaba_ciphertext_repair_prohibited(request: Any) -> bool:
    return alibaba_ciphertext_repair_prohibited(request)


def _mark_alibaba_downstream_response_committed(request: Any) -> None:
    mark_alibaba_downstream_response_committed(request)


def _note_alibaba_ciphertext_repair_blocked() -> None:
    note_alibaba_ciphertext_repair_blocked()


def _alibaba_adapter_response_request_body(
    prepared_request_body: Any,
    litellm_metadata: Any,
) -> Optional[dict[str, Any]]:
    if isinstance(prepared_request_body, dict):
        return prepared_request_body
    if isinstance(litellm_metadata, dict):
        return {"litellm_metadata": litellm_metadata}
    return None


async def _prepare_codex_alibaba_token_plan_adapter_route(
    *,
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
    prepared_request_body = _alibaba_token_plan_adapters.normalize_alibaba_token_plan_custom_tool_outputs(
        prepared_request_body
    )
    adapted_request_body, _adapted_custom_tools = _adapt_codex_custom_tools_to_functions_from_request_body(
        prepared_request_body
    )
    adapted_request_body, _adapted_namespace_tools = _adapt_codex_namespace_tools_to_functions_from_request_body(
        adapted_request_body
    )
    (
        adapted_request_body,
        _codex_tool_description_patch_events,
    ) = _apply_codex_tool_description_patches_to_request_body(adapted_request_body)
    adapted_request_body, _unsupported_hosted_tools = _drop_unsupported_codex_hosted_tools_from_request_body(
        adapted_request_body
    )
    adapted_request_body, _unsupported_input_items = _drop_unsupported_codex_input_items_from_request_body(
        adapted_request_body
    )
    adapted_request_body, _removed_tool_choice = _drop_tool_choice_without_tools_from_request_body(adapted_request_body)
    return await _alibaba_token_plan_adapters.prepare_codex_alibaba_token_plan_adapter_route(
        request=request,
        prepared_request_body=adapted_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )


async def _run_codex_alibaba_ciphertext_generations(  # noqa: PLR0915
    *,
    request: Request,
    prepared_request_body: Any,
    adapter_model: str,
    client_requested_stream: bool,
    completion_kwargs: Payload,
    request_input: Any,
    responses_api_request: Any,
    litellm_metadata: Any,
    auto_review_schema: Optional[dict[str, Any]],
    transform_config: Any,
) -> Response:
    """Run the initial generation and at most one ciphertext-repair generation.

    Both generations stay on the current outer candidate. Repair does not
    start after a downstream response is committed.
    """
    _call_kwargs = (
        dict(completion_kwargs, stream=False)
        if client_requested_stream
        else completion_kwargs
    )
    _request_body = _alibaba_adapter_response_request_body(
        prepared_request_body,
        litellm_metadata,
    )
    responses_api_response = None
    for _ordinal in range(1, _ALIBABA_ENCRYPTED_REASONING_MAX_RETRIES + 2):
        if _ordinal > 1 and _alibaba_ciphertext_repair_prohibited(request):
            _note_alibaba_ciphertext_repair_blocked()
            break
        _started = _begin_alibaba_ciphertext_subattempt(ordinal=_ordinal)
        try:
            completion_response = await litellm.acompletion(**_call_kwargs)
        except Exception as exc:
            _finish_alibaba_ciphertext_subattempt(
                _started,
                ordinal=_ordinal,
                outcome="failed",
                retry_eligible=False,
                error=exc,
                error_class=type(exc).__name__,
            )
            raise
        try:
            _validate_codex_alibaba_auto_review_completion_or_raise(
                completion_response,
                schema=auto_review_schema,
            )
            responses_api_response = transform_config.transform_chat_completion_response_to_responses_api_response(
                chat_completion_response=completion_response,
                request_input=request_input,
                responses_api_request=responses_api_request,
            )
            _encrypted_findings = (
                _responses_output_contains_encrypted_reasoning_arguments(
                    responses_api_response
                )
            )
        except Exception as exc:
            _finish_alibaba_ciphertext_subattempt(
                _started,
                ordinal=_ordinal,
                outcome="failed",
                retry_eligible=False,
                response=completion_response,
                error_class=type(exc).__name__,
            )
            raise
        if not _encrypted_findings:
            response_body = json.loads(
                _serialize_responses_adapter_response(responses_api_response)
            )
            try:
                _validate_codex_alibaba_auto_review_response_body_or_raise(
                    response_body,
                    schema=auto_review_schema,
                )
            except Exception as exc:
                _finish_alibaba_ciphertext_subattempt(
                    _started,
                    ordinal=_ordinal,
                    outcome="failed",
                    retry_eligible=False,
                    response=completion_response,
                    error_class=type(exc).__name__,
                )
                raise
            _finish_alibaba_ciphertext_subattempt(
                _started,
                ordinal=_ordinal,
                outcome="succeeded",
                retry_eligible=False,
                response=completion_response,
            )
            _mark_alibaba_downstream_response_committed(request)
            if client_requested_stream:
                return StreamingResponse(
                    _responses_sse_from_repaired_response_body(
                        response_body,
                        request_body=_request_body,
                    ),
                    media_type="text/event-stream",
                )
            return _build_responses_response_from_adapter_response(
                responses_api_response,
                request_body=_request_body,
            )
        _repair_eligible = (
            _ordinal <= _ALIBABA_ENCRYPTED_REASONING_MAX_RETRIES
            and not _alibaba_ciphertext_repair_prohibited(request)
        )
        _finish_alibaba_ciphertext_subattempt(
            _started,
            ordinal=_ordinal,
            outcome="ciphertext_detected",
            retry_eligible=_repair_eligible,
            response=completion_response,
        )
        if not _repair_eligible:
            if _alibaba_ciphertext_repair_prohibited(request):
                _note_alibaba_ciphertext_repair_blocked()
            break
    _response_body = json.loads(
        _serialize_responses_adapter_response(responses_api_response)
    )
    _raise_codex_auto_agent_malformed_tool_call_text_payload(
        response_body=_response_body,
        adapter_model=adapter_model,
        adapter="codex_alibaba_token_plan_chat_completions_adapter",
        adapter_label="Alibaba Token Plan",
        intake_context=_build_malformed_tool_call_intake_context(
            request,
            prepared_request_body,
            adapter="codex_alibaba_token_plan_chat_completions_adapter",
            provider="alibaba_token_plan",
        ),
    )
    if client_requested_stream:
        return StreamingResponse(
            _responses_sse_from_repaired_response_body(
                _response_body,
                request_body=_request_body,
            ),
            media_type="text/event-stream",
        )
    return _build_responses_response_from_adapter_response(
        responses_api_response,
        request_body=_request_body,
    )


async def _perform_codex_alibaba_token_plan_adapter_call(
    *,
    config: "_aawm_adapter_config.AnthropicCompletionAdapterConfig",
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    target_url: Union[str, httpx.URL],
    api_key: str,
    api_base: str,
    client_requested_stream: bool,
    completion_kwargs: Payload,
    request_input: Any,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    litellm_metadata: Payload,
    upstream_model: str,
    auto_review_schema: Optional[dict[str, Any]] = None,
) -> Response:
    """Execute Token Plan chat completions through the standard Responses wrapper."""
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    _ = config, adapter_model
    _annotate_request_scope_for_adapted_access_log(request, httpx.URL(str(target_url)))
    _watermark_intake = None
    try:
        _watermark_intake = getattr(getattr(request, "state", None), "watermark_intake", None)
    except Exception:
        _watermark_intake = None
    _watermark_metadata = litellm_metadata if isinstance(litellm_metadata, dict) else {}
    _watermark_egress = apply_request_watermark_egress(
        body=completion_kwargs,
        intake=_watermark_intake,
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions", target_url),
        direction="request",
        metadata=_watermark_metadata,
        litellm_metadata=_watermark_metadata,
    )
    if isinstance(getattr(_watermark_egress, "body", None), dict):
        completion_kwargs = _watermark_egress.body
    _acompletion_kwargs = dict(
        completion_kwargs,
        api_key=api_key,
        api_base=api_base,
        litellm_metadata=litellm_metadata,
        proxy_server_request=_completion_adapter_proxy_server_request(
            request=request,
            body=prepared_request_body,
            litellm_metadata=litellm_metadata,
            headers=getattr(request, "headers", None),
        ),
        shared_session=_get_proxy_shared_aiohttp_session(),
    )
    # Each ciphertext-repair generation is its own quota-consuming subattempt
    # on this outer candidate. Streaming still buffers each generation.
    return await _run_codex_alibaba_ciphertext_generations(
        request=request,
        prepared_request_body=prepared_request_body,
        adapter_model=adapter_model,
        client_requested_stream=client_requested_stream,
        completion_kwargs=_acompletion_kwargs,
        request_input=request_input,
        responses_api_request=responses_api_request,
        litellm_metadata=litellm_metadata,
        auto_review_schema=auto_review_schema,
        transform_config=LiteLLMCompletionResponsesConfig,
    )


async def _handle_codex_alibaba_token_plan_adapter_route(
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> Response:
    _ = endpoint, fastapi_response, user_api_key_dict
    rollup_kwargs: dict[str, Any] = {}

    async def _prepare_and_emit_route_log(
        **kwargs: Any,
    ) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
        plan = await _prepare_codex_alibaba_token_plan_adapter_route(**kwargs)
        metadata = plan.perform_kwargs.get("litellm_metadata")
        if not isinstance(metadata, dict):
            metadata = plan.prepared_request_body.get("litellm_metadata")
        rollup_kwargs.update(_build_adapted_route_rollup_kwargs(metadata if isinstance(metadata, dict) else {}))
        _annotate_request_scope_for_adapted_access_log(request, plan.target_url)
        provider_bound_body = plan.perform_kwargs.get("completion_kwargs")
        if not isinstance(provider_bound_body, dict):
            provider_bound_body = None
        _emit_adapted_route_access_log(
            request=request,
            target_url=str(plan.target_url),
            request_body=plan.prepared_request_body,
            rollup_kwargs=rollup_kwargs,
            adapter_label="Alibaba Token Plan",
            provider_bound_body=provider_bound_body,
        )
        return plan

    response = await _aawm_adapter_driver.run_completion_adapter_route(
        prepare=_prepare_and_emit_route_log,
        perform=_perform_codex_alibaba_token_plan_adapter_call,
        request=request,
        prepared_request_body=prepared_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )
    validated_response = await _validate_codex_auto_agent_responses_payload(
        response,
        adapter_model=adapter_model,
        adapter="codex_alibaba_token_plan_chat_completions_adapter",
        adapter_label="Alibaba Token Plan",
        intake_context=_build_malformed_tool_call_intake_context(
            request,
            prepared_request_body,
            adapter="codex_alibaba_token_plan_chat_completions_adapter",
            provider="alibaba_token_plan",
        ),
        request_body=prepared_request_body,
        codex_request=request,
    )
    if isinstance(validated_response, StreamingResponse):
        validated_response = _bind_responses_wire_stream(
            validated_response, request=request, adapter_model=adapter_model
        )
        return _record_adapted_completed_route_rollup_after_stream(
            validated_response,
            rollup_kwargs,
            adapter_label="Alibaba Token Plan",
        )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="Alibaba Token Plan",
    )
    return validated_response


async def _prepare_codex_zai_coding_plan_adapter_route(
    *,
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
    prepared_request_body = _zai_coding_plan_adapters.normalize_zai_coding_plan_custom_tool_outputs(
        prepared_request_body
    )
    adapted_request_body, _adapted_custom_tools = _adapt_codex_custom_tools_to_functions_from_request_body(
        prepared_request_body
    )
    adapted_request_body, _adapted_namespace_tools = _adapt_codex_namespace_tools_to_functions_from_request_body(
        adapted_request_body
    )
    (
        adapted_request_body,
        _codex_tool_description_patch_events,
    ) = _apply_codex_tool_description_patches_to_request_body(adapted_request_body)
    adapted_request_body, _unsupported_hosted_tools = _drop_unsupported_codex_hosted_tools_from_request_body(
        adapted_request_body
    )
    adapted_request_body, _unsupported_input_items = _drop_unsupported_codex_input_items_from_request_body(
        adapted_request_body
    )
    adapted_request_body, _removed_tool_choice = _drop_tool_choice_without_tools_from_request_body(adapted_request_body)
    return await _zai_coding_plan_adapters.prepare_codex_zai_coding_plan_adapter_route(
        request=request,
        prepared_request_body=adapted_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )


def _mark_zai_coding_plan_provider_response(
    exc: Exception,
    *,
    target_url: Union[str, httpx.URL],
) -> None:
    """Preserve provider attribution when LiteLLM remaps an HTTP response error."""
    expected_url = httpx.URL(str(target_url))
    current: Optional[BaseException] = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        try:
            request = getattr(response, "request", None)
        except RuntimeError:
            request = None
        response_url = getattr(request, "url", None)
        response_status = getattr(response, "status_code", None)
        if response_url is not None and isinstance(response_status, int):
            try:
                if (
                    400 <= response_status <= 599
                    and httpx.URL(str(response_url)) == expected_url
                ):
                    setattr(exc, "_aawm_provider_returned", True)
                    setattr(exc, "attempted_provider_call", True)
                    if response_status == 429 and isinstance(response, httpx.Response):
                        from litellm.llms.zai_coding_plan.failure_classification import (
                            _extract_openai_compatible_error,
                        )
                        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
                            error_signals,
                        )

                        headers = dict(response.headers)
                        wait = error_signals._parse_retry_after_seconds_from_headers(headers)
                        if wait is None:
                            wait = error_signals._parse_rate_limit_reset_wait_seconds_from_headers(headers)
                        if wait is not None and 0 <= wait <= 604800:
                            exc._aawm_zai_reset_after_seconds = wait  # type: ignore[attr-defined]
                        if response.is_stream_consumed:
                            raw_code, _ = _extract_openai_compatible_error(response)
                            code = error_signals._safe_zai_coding_plan_business_code(raw_code)
                            if code is not None and 1000 <= code <= 9999:
                                exc._aawm_zai_business_code = code  # type: ignore[attr-defined]
                    return
            except (TypeError, ValueError, httpx.ResponseNotRead):
                pass
        current = current.__cause__ or current.__context__


async def _perform_codex_zai_coding_plan_adapter_call(
    *,
    config: "_aawm_adapter_config.AnthropicCompletionAdapterConfig",
    request: Request,
    prepared_request_body: Payload,
    adapter_model: str,
    target_url: Union[str, httpx.URL],
    api_key: str,
    api_base: str,
    client_requested_stream: bool,
    completion_kwargs: Payload,
    request_input: Any,
    responses_api_request: ResponsesAPIOptionalRequestParams,
    litellm_metadata: Payload,
    upstream_model: str,
) -> Response:
    """Execute Coding Plan chat completions and reuse the standard Responses wrapper."""
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    _ = config
    _annotate_request_scope_for_adapted_access_log(request, httpx.URL(str(target_url)))
    _watermark_intake = None
    try:
        _watermark_intake = getattr(
            getattr(request, "state", None), "watermark_intake", None
        )
    except Exception:
        _watermark_intake = None
    _watermark_metadata = (
        litellm_metadata if isinstance(litellm_metadata, dict) else {}
    )
    _watermark_egress = apply_request_watermark_egress(
        body=completion_kwargs,
        intake=_watermark_intake,
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions", target_url),
        direction="request",
        metadata=_watermark_metadata,
        litellm_metadata=_watermark_metadata,
    )
    if isinstance(getattr(_watermark_egress, "body", None), dict):
        completion_kwargs = _watermark_egress.body
    try:
        completion_response = await litellm.acompletion(
            **completion_kwargs,
            api_key=api_key,
            api_base=api_base,
            litellm_metadata=litellm_metadata,
            proxy_server_request=_completion_adapter_proxy_server_request(
                request=request,
                body=prepared_request_body,
                litellm_metadata=litellm_metadata,
                headers=getattr(request, "headers", None),
            ),
            shared_session=_get_proxy_shared_aiohttp_session(),
        )
    except Exception as exc:
        _mark_zai_coding_plan_provider_response(exc, target_url=target_url)
        raise
    if client_requested_stream:
        return StreamingResponse(
            _responses_sse_from_iterator(
                LiteLLMCompletionStreamingIterator(
                    model=upstream_model,
                    litellm_custom_stream_wrapper=completion_response,
                    request_input=request_input,
                    responses_api_request=responses_api_request,
                    custom_llm_provider=litellm.LlmProviders.ZAI_CODING_PLAN.value,
                    litellm_metadata=litellm_metadata,
                )
            ),
            media_type="text/event-stream",
        )
    responses_api_response = (
        LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            chat_completion_response=completion_response,
            request_input=request_input,
            responses_api_request=responses_api_request,
        )
    )
    # Codex /v1/responses contract: never forward the chat.completion object tag.
    if getattr(responses_api_response, "object", None) != "response":
        responses_api_response.object = "response"
    return _build_responses_response_from_adapter_response(
        responses_api_response,
        request_body=(
            prepared_request_body
            if isinstance(prepared_request_body, dict)
            else (
                {"litellm_metadata": litellm_metadata}
                if isinstance(litellm_metadata, dict)
                else None
            )
        ),
    )


async def _handle_codex_zai_coding_plan_adapter_route(
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> Response:
    _ = endpoint, fastapi_response, user_api_key_dict
    rollup_kwargs: dict[str, Any] = {}

    async def _prepare_and_emit_route_log(
        **kwargs: Any,
    ) -> "_aawm_adapter_driver.CompletionAdapterRoutePlan":
        plan = await _prepare_codex_zai_coding_plan_adapter_route(**kwargs)
        metadata = plan.perform_kwargs.get("litellm_metadata")
        if not isinstance(metadata, dict):
            metadata = plan.prepared_request_body.get("litellm_metadata")
        rollup_kwargs.update(_build_adapted_route_rollup_kwargs(metadata if isinstance(metadata, dict) else {}))
        _annotate_request_scope_for_adapted_access_log(request, plan.target_url)
        provider_bound_body = plan.perform_kwargs.get("completion_kwargs")
        if not isinstance(provider_bound_body, dict):
            provider_bound_body = None
        _emit_adapted_route_access_log(
            request=request,
            target_url=str(plan.target_url),
            request_body=plan.prepared_request_body,
            rollup_kwargs=rollup_kwargs,
            adapter_label="Z.AI Coding Plan",
            provider_bound_body=provider_bound_body,
        )
        return plan

    response = await _aawm_adapter_driver.run_completion_adapter_route(
        prepare=_prepare_and_emit_route_log,
        perform=_perform_codex_zai_coding_plan_adapter_call,
        request=request,
        prepared_request_body=prepared_request_body,
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )
    intake_context = _build_malformed_tool_call_intake_context(
        request,
        prepared_request_body,
        adapter="codex_zai_coding_plan_chat_completions_adapter",
        provider="zai_coding_plan",
    )
    if isinstance(response, StreamingResponse):
        response = _bind_responses_stream_timeout_terminalizer(
            response,
            adapter_model=adapter_model,
            adapter_label="Z.AI Coding Plan",
            provider="zai_coding_plan",
            intake_context=intake_context,
            rollup_kwargs=rollup_kwargs,
        )
    validated_response = await _validate_codex_auto_agent_responses_payload(
        response,
        adapter_model=adapter_model,
        adapter="codex_zai_coding_plan_chat_completions_adapter",
        adapter_label="Z.AI Coding Plan",
        intake_context=intake_context,
        codex_request=request,
        request_body=prepared_request_body,
    )
    if isinstance(validated_response, StreamingResponse):
        validated_response = _bind_responses_wire_stream(
            validated_response, request=request, adapter_model=adapter_model
        )
        return _record_adapted_completed_route_rollup_after_stream(
            validated_response,
            rollup_kwargs,
            adapter_label="Z.AI Coding Plan",
        )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="Z.AI Coding Plan",
    )
    return validated_response


# ── D1-574: OpenCode Zen direct-route 429 preservation ─────────────

_OPENCODE_ZEN_DIRECT_PEEK_MAX_BYTES = 65536


def _maybe_raise_opencode_zen_direct_rate_limit(exc: Exception) -> None:
    """Deliver the shared typed Zen outcome without exposing provider detail."""
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _raise_opencode_zen_failure,
    )

    _raise_opencode_zen_failure(exc)


def _opencode_zen_direct_stream_terminal_error(exc: Exception) -> Optional[str]:
    """Render the same secret-free outcome after response headers commit."""
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _extract_opencode_zen_failure,
    )

    failure = _extract_opencode_zen_failure(exc)
    payload = {
        "type": "response.failed",
        "response": {
            "object": "response", "status": "failed",
            "error": {
                "type": "rate_limit_error" if failure.public_status_code == 429 else "upstream_error",
                "code": "opencode_zen_" + failure.class_name,
                "message": failure.public_detail,
            },
        },
    }
    return "event: response.failed\ndata: " + json.dumps(payload, separators=(",", ":")) + "\n\n"


def _record_opencode_zen_direct_stream_failure_rollup(
    rollup_kwargs: dict[str, Any],
    exc: BaseException,
) -> None:
    """Record one failed direct-Zen stream turn from the shared classifier."""
    if not isinstance(exc, Exception):
        return
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _extract_opencode_zen_failure,
    )
    from litellm.proxy.pass_through_endpoints.streaming_handler import (
        PassThroughStreamingHandler,
    )

    failure = _extract_opencode_zen_failure(exc)
    PassThroughStreamingHandler._record_post_first_byte_stream_terminal_rollup(
        success_handler_kwargs=rollup_kwargs,
        failure_context={
            "failure_kind": failure.class_name,
            "error_class": failure.error_class,
            "status_code": failure.public_status_code,
            "stream_failure_stage": "stream_interrupted_after_first_byte",
        },
        exc=exc,
    )


async def _terminalize_opencode_zen_direct_sse(
    responses_iterator: Any,
    *,
    on_complete: Optional[Callable[[], None]] = None,
    rollup_kwargs: Optional[dict[str, Any]] = None,
    request_body: Optional[dict[str, Any]] = None,
) -> Any:
    """Own direct Zen post-first failure: one failed event, one [DONE], one rollup.

    The inner iterator re-raises. Pre-first exceptions stay ordinary errors so
    the route peek can raise a bounded HTTP failure instead of a 200 stream.
    """
    emitted = False
    completed = False
    terminalized = False
    try:
        async for chunk in _responses_sse_from_iterator(
            responses_iterator,
            on_complete=on_complete,
            request_body=request_body,
            terminalize_errors=True,
        ):
            emitted = True
            if isinstance(chunk, str) and chunk.startswith("event: response.completed"):
                completed = True
            yield chunk
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if not emitted:
            raise
        if terminalized or completed:
            return
        terminalized = True
        failed = _opencode_zen_direct_stream_terminal_error(exc)
        if failed:
            yield failed
        yield "data: [DONE]\n\n"
        if isinstance(rollup_kwargs, dict):
            _record_opencode_zen_direct_stream_failure_rollup(rollup_kwargs, exc)


def _opencode_zen_alias_stream_error(exc: Exception) -> Optional[str]:
    """Preserve provider attribution while alias streams reach retry logic."""
    setattr(exc, "attempted_provider_call", True)
    setattr(exc, "_aawm_provider_returned", True)
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _extract_opencode_zen_failure,
    )

    failure = _extract_opencode_zen_failure(
        exc,
        use_alias_candidate_probe=True,
    )
    try:
        setattr(exc, "_aawm_zen_failure", failure)
    except (AttributeError, TypeError):
        pass
    return None


def _consume_opencode_zen_tools_mode_header(
    request: Request,
    prepared_request_body: dict[str, Any],
    use_alias_candidate_probe: bool,
) -> dict[str, Any]:
    """D1-574/MS-033: resolve direct-route unsupported-tools mode.

    Direct mode defaults to ``drop`` immediately before normalization. Body
    litellm_metadata wins if already present. Alias probes also default to
    ``drop`` so unsupported Codex-native tools do not terminate the whole
    alias before the provider can consume retained function tools.
    """
    _existing_metadata = prepared_request_body.get("litellm_metadata")
    _existing_mode = (
        _existing_metadata.get("opencode_zen_unsupported_tools_mode")
        if isinstance(_existing_metadata, dict)
        else None
    )
    if _existing_mode is not None:
        return prepared_request_body

    if use_alias_candidate_probe:
        prepared_request_body = dict(prepared_request_body)
        _meta = dict(prepared_request_body.get("litellm_metadata") or {})
        _meta["opencode_zen_unsupported_tools_mode"] = "drop"
        prepared_request_body["litellm_metadata"] = _meta
        return prepared_request_body

    _header_mode_raw = request.headers.get(
        "x-aawm-opencode-zen-unsupported-tools-mode"
    )
    if _header_mode_raw is not None and _header_mode_raw.strip() != "drop":
        raise ProxyException(
            message=(
                "x-aawm-opencode-zen-unsupported-tools-mode must be "
                "'drop' when set."
            ),
            type="invalid_request_error",
            param="x-aawm-opencode-zen-unsupported-tools-mode",
            code=400,
        )

    prepared_request_body = dict(prepared_request_body)
    _meta = dict(prepared_request_body.get("litellm_metadata") or {})
    _meta["opencode_zen_unsupported_tools_mode"] = "drop"
    prepared_request_body["litellm_metadata"] = _meta
    return prepared_request_body


def _opencode_zen_callback_headers(request: Request) -> dict[str, Any]:
    """Copy headers without raw Langfuse trace identity overrides."""
    return {
        raw_name: raw_value
        for raw_name, raw_value in request.headers.items()
        if raw_name.strip().lower().replace("-", "_")
        not in {"langfuse_trace_name", "langfuse_trace_user_id"}
    }


def _prepare_opencode_zen_direct_observability_metadata(
    request: Request,
    prepared_request_body: dict[str, Any],
    use_alias_candidate_probe: bool,
    user_api_key_dict: Any = None,
) -> tuple[dict[str, Any], Optional[str]]:
    """Import bounded trusted identity only for direct Codex/OpenCode."""
    if use_alias_candidate_probe:
        return prepared_request_body, None

    trace_identity: dict[str, str] = {}
    bounded_end_user_header: Optional[str] = None
    for raw_name, raw_value in request.headers.items():
        if not isinstance(raw_name, str) or not isinstance(raw_value, str):
            continue
        normalized_name = raw_name.strip().lower()
        cleaned_value = raw_value.strip()
        if not cleaned_value or len(cleaned_value) > 512:
            continue
        if normalized_name.replace("-", "_") == "langfuse_trace_name":
            trace_identity["trace_name"] = cleaned_value
        elif normalized_name == "x-litellm-end-user-id":
            bounded_end_user_header = cleaned_value

    raw_end_user_id = getattr(user_api_key_dict, "end_user_id", None)
    bounded_authenticated_end_user_id = (
        raw_end_user_id.strip()
        if isinstance(raw_end_user_id, str)
        and raw_end_user_id.strip()
        and len(raw_end_user_id.strip()) <= 512
        else None
    )
    accepted_trace_user_id = (
        bounded_end_user_header
        if bounded_end_user_header is not None
        and bounded_authenticated_end_user_id == bounded_end_user_header
        else None
    )
    if accepted_trace_user_id is not None:
        trace_identity["trace_user_id"] = accepted_trace_user_id
    if not trace_identity:
        return prepared_request_body, None

    existing_metadata = prepared_request_body.get("litellm_metadata")
    litellm_metadata = (
        dict(existing_metadata) if isinstance(existing_metadata, dict) else {}
    )
    changed = False
    for metadata_name, explicit_value in trace_identity.items():
        existing_value = litellm_metadata.get(metadata_name)
        if existing_value == explicit_value:
            continue
        source_name = f"source_{metadata_name}"
        if existing_value and not litellm_metadata.get(source_name):
            litellm_metadata[source_name] = existing_value
        litellm_metadata[metadata_name] = explicit_value
        changed = True

    if not changed:
        return prepared_request_body, accepted_trace_user_id

    updated_body = dict(prepared_request_body)
    updated_body["litellm_metadata"] = litellm_metadata
    return updated_body, accepted_trace_user_id


def _headers_without_pc16_validation(headers: Any) -> dict[str, Any]:
    """Drop the validation header. Keep authorization and every other header."""

    if not isinstance(headers, Mapping):
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == _PC16_VALIDATION_HEADER:
            continue
        cleaned[key] = value
    return cleaned


def _completion_adapter_proxy_server_request(
    *,
    request: Any,
    body: Any,
    litellm_metadata: Any,
    headers: Any = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stamp this request, then place reduced context on the logging carrier."""

    metadata = litellm_metadata if isinstance(litellm_metadata, dict) else {}
    stamp_pc16_server_validation_marker(
        metadata,
        getattr(request, "headers", None),
        request=request,
    )
    proxy_server_request: dict[str, Any] = {
        "headers": _headers_without_pc16_validation(headers),
        "body": body,
    }
    if isinstance(extra, Mapping):
        for key, value in extra.items():
            if key in {"headers", "body"}:
                continue
            proxy_server_request[key] = value
    place_pc16_reduced_server_context(proxy_server_request, request)
    return proxy_server_request


def stamp_grok_native_pc16_validation(request: Any, request_body: dict[str, Any]) -> dict[str, Any]:
    """Stamp the ingress validation marker before Grok rebinds extra headers."""

    metadata = request_body.get("litellm_metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        request_body["litellm_metadata"] = metadata
    stamp_pc16_server_validation_marker(
        metadata,
        getattr(request, "headers", None),
        request=request,
    )
    return metadata


def _cohere_proxy_server_request(
    *,
    request: Any,
    prepared_request_body: Any,
    litellm_metadata: Any,
) -> dict[str, Any]:
    """Drop ingress headers after validation is recorded for this call."""

    stamp_pc16_server_validation_marker(
        litellm_metadata,
        getattr(request, "headers", None),
        request=request,
    )
    proxy_server_request = {"headers": {}, "body": prepared_request_body}
    place_pc16_reduced_server_context(proxy_server_request, request)
    return proxy_server_request


def _build_opencode_zen_completion_call_kwargs(
    *,
    completion_kwargs: dict[str, Any],
    api_key: str,
    target_base_url: str,
    litellm_metadata: dict[str, Any],
    request: Request,
    use_alias_candidate_probe: bool,
    request_body: dict[str, Any],
) -> dict[str, Any]:
    stamp_pc16_server_validation_marker(
        litellm_metadata,
        getattr(request, "headers", None),
        request=request,
    )
    proxy_server_request = {
        "headers": (
            dict(request.headers)
            if use_alias_candidate_probe
            else _opencode_zen_callback_headers(request)
        ),
        "body": request_body,
    }
    place_pc16_reduced_server_context(proxy_server_request, request)
    return {
        **completion_kwargs,
        "api_key": api_key,
        "api_base": f"{target_base_url.rstrip('/')}/v1",
        "litellm_metadata": litellm_metadata,
        "proxy_server_request": proxy_server_request,
        "shared_session": _get_proxy_shared_aiohttp_session(),
    }


def _prepare_opencode_zen_known_free_logging(
    *,
    completion_call_kwargs: dict[str, Any],
    is_known_free_direct: bool,
    stamp_response_cost: bool = True,
) -> dict[str, Any]:
    if not is_known_free_direct:
        return completion_call_kwargs

    import datetime
    import uuid

    completion_call_kwargs.setdefault(
        "litellm_call_id",
        str(uuid.uuid4()),
    )
    logging_obj, completion_call_kwargs = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.datetime.now(),
        **completion_call_kwargs,
    )
    if stamp_response_cost:
        logging_obj.model_call_details["response_cost"] = 0.0
    completion_call_kwargs["litellm_logging_obj"] = logging_obj
    return completion_call_kwargs


async def _perform_opencode_zen_completion_call(
    *,
    completion_call_kwargs: dict[str, Any],
    litellm_metadata: dict[str, Any],
    accepted_trace_user_id: Optional[str],
    is_known_free_direct: bool,
) -> Any:
    if accepted_trace_user_id is not None:
        # Promote only the bounded identity accepted from the direct route
        # header, without changing the normalized top-level client user.
        litellm_metadata["user_api_key_end_user_id"] = accepted_trace_user_id
        completion_call_kwargs["metadata"] = litellm_metadata

    completion_call_kwargs = _prepare_opencode_zen_known_free_logging(
        completion_call_kwargs=completion_call_kwargs,
        is_known_free_direct=is_known_free_direct,
    )
    _watermark_metadata = litellm_metadata if isinstance(litellm_metadata, dict) else {}
    _watermark_egress = apply_request_watermark_egress(
        body=completion_call_kwargs,
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions"),
        direction="request",
        metadata=_watermark_metadata,
        litellm_metadata=_watermark_metadata,
    )
    if isinstance(getattr(_watermark_egress, "body", None), dict):
        completion_call_kwargs = _watermark_egress.body
    return await litellm.acompletion(**completion_call_kwargs)


def _build_opencode_zen_streaming_iterator(
    *,
    adapter_model: str,
    completion_response: Any,
    request_input: Any,
    responses_api_request: Any,
    litellm_metadata: Any,
) -> Any:
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    return LiteLLMCompletionStreamingIterator(
        model=adapter_model,
        litellm_custom_stream_wrapper=completion_response,
        request_input=request_input,
        responses_api_request=responses_api_request,
        custom_llm_provider=litellm.LlmProviders.OPENAI.value,
        litellm_metadata=litellm_metadata,
    )


async def _return_opencode_zen_alias_stream_after_first_event(
    *,
    streaming_iterator: Any,
    completion_response: Any,
    completion_call_kwargs: dict[str, Any],
    rollup_kwargs: dict[str, Any],
) -> StreamingResponse:
    """OC-009: peek one event before the candidate loop can commit."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.opencode_zen_alias_stream import (
        commit_opencode_zen_alias_stream_after_first_event,
    )

    alias_stream = StreamingResponse(
        _responses_sse_from_iterator(
            streaming_iterator,
            on_complete=lambda: _record_adapted_completed_route_rollup_turn(
                rollup_kwargs,
                adapter_label="OpenCode Zen",
            ),
            on_stream_error=_opencode_zen_alias_stream_error,
        ),
        media_type="text/event-stream",
    )
    return await commit_opencode_zen_alias_stream_after_first_event(
        alias_stream,
        completion_response=completion_response,
        shared_session=completion_call_kwargs.get("shared_session"),
        max_bytes=_OPENCODE_ZEN_DIRECT_PEEK_MAX_BYTES,
    )


def _build_opencode_zen_direct_stream_response(
    *,
    streaming_iterator: Any,
    rollup_kwargs: dict[str, Any],
    request_body: Any,
) -> StreamingResponse:
    """OC-014: one outer terminalizer owns post-first direct failure emission."""
    return StreamingResponse(
        _terminalize_opencode_zen_direct_sse(
            streaming_iterator,
            on_complete=lambda: _record_adapted_completed_route_rollup_turn(
                rollup_kwargs,
                adapter_label="OpenCode Zen",
            ),
            rollup_kwargs=rollup_kwargs,
            request_body=(
                request_body if isinstance(request_body, dict) else None
            ),
        ),
        media_type="text/event-stream",
    )


async def _handle_codex_opencode_zen_adapter_route(
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> Response:
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )
    from litellm.llms.anthropic.experimental_pass_through.providers.opencode_zen.constants import (
        _OPENCODE_ZEN_FREE_MODELS,
    )

    _ = fastapi_response
    is_known_free_direct = (
        not use_alias_candidate_probe
        and adapter_model in _OPENCODE_ZEN_FREE_MODELS
    )
    prepared_request_body = _consume_opencode_zen_tools_mode_header(
        request, prepared_request_body, use_alias_candidate_probe
    )
    (
        prepared_request_body,
        accepted_trace_user_id,
    ) = _prepare_opencode_zen_direct_observability_metadata(
        request,
        prepared_request_body,
        use_alias_candidate_probe,
        user_api_key_dict,
    )
    normalized_request = await _anthropic_opencode_zen_normalization.normalize_codex_request(
        _get_anthropic_opencode_zen_normalization_runtime(),
        prepared_request_body,
        adapter_model=adapter_model,
    )
    request_body = normalized_request.request_body
    request_input = normalized_request.request_input
    responses_api_request = cast(
        ResponsesAPIOptionalRequestParams,
        normalized_request.responses_api_request,
    )
    litellm_metadata = normalized_request.litellm_metadata
    completion_kwargs = normalized_request.completion_kwargs

    target_base_url = _get_opencode_zen_target_base()
    target_url = _join_opencode_zen_passthrough_url(
        base_target_url=target_base_url,
        endpoint="/v1/chat/completions",
    )
    api_key = await _load_codex_auto_agent_opencode_zen_api_key(
        use_alias_candidate_probe=use_alias_candidate_probe,
        load_api_key=_load_opencode_zen_api_key_for_candidate,
    )
    completion_metadata = (
        completion_kwargs.get("metadata")
        if isinstance(completion_kwargs, dict)
        else None
    )
    request_metadata = (
        request_body.get("litellm_metadata")
        if isinstance(request_body, dict)
        else None
    )
    (
        globals().get("_assign_selected_zen_provider_account_hash")
        or (lambda *_targets: None)
    )(
        litellm_metadata,
        request_metadata,
        completion_metadata,
    )
    if not use_alias_candidate_probe:
        (
            globals().get("_bind_direct_zen_caller_identity")
            or (lambda *_args: None)
        )(
            user_api_key_dict,
            request,
            litellm_metadata,
            request_metadata,
            completion_metadata,
        )
    custom_headers = BaseOpenAIPassThroughHandler._assemble_headers(
        api_key=api_key,
        request=request,
    )
    HttpPassThroughEndpointHelpers.validate_outgoing_egress(
        url=target_url,
        headers=custom_headers,
        credential_family=_OPENCODE_ZEN_CREDENTIAL_FAMILY,
        expected_target_family=_OPENCODE_ZEN_TARGET_FAMILY,
    )
    _annotate_request_scope_for_adapted_access_log(request, httpx.URL(target_url))
    rollup_kwargs = _build_adapted_route_rollup_kwargs(litellm_metadata)
    completion_call_kwargs = _build_opencode_zen_completion_call_kwargs(
        completion_kwargs=completion_kwargs,
        api_key=api_key,
        target_base_url=target_base_url,
        litellm_metadata=litellm_metadata,
        request=request,
        use_alias_candidate_probe=use_alias_candidate_probe,
        request_body=request_body,
    )
    # D1-521: log the exact final translated completion kwargs while retaining
    # the original request body/model label for access-log model labeling.
    _emit_adapted_route_access_log(
        request=request,
        target_url=target_url,
        request_body=request_body,
        rollup_kwargs=rollup_kwargs,
        adapter_label="OpenCode Zen",
        provider_bound_body=completion_kwargs,
    )
    try:
        completion_response = await _perform_opencode_zen_completion_call(
            completion_call_kwargs=completion_call_kwargs,
            litellm_metadata=litellm_metadata,
            accepted_trace_user_id=accepted_trace_user_id,
            is_known_free_direct=is_known_free_direct,
        )
    except Exception as exc:
        from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
            _raise_opencode_zen_failure,
        )

        _raise_opencode_zen_failure(
            exc, use_alias_candidate_probe=use_alias_candidate_probe,
            model=adapter_model,
        )
    # D1-574: known-free OpenCode models have zero cost; supply explicit
    # response_cost so the Logging -> Langfuse path records 0.0 instead of
    # null (the generic cost lookup cannot resolve openai/<model> to the
    # opencode/<model> zero-price entry).
    if is_known_free_direct:
        _hidden = getattr(completion_response, "_hidden_params", None)
        if isinstance(_hidden, dict):
            _hidden["response_cost"] = 0.0
    if bool(request_body.get("stream")):
        streaming_iterator = _build_opencode_zen_streaming_iterator(
            adapter_model=adapter_model,
            completion_response=completion_response,
            request_input=request_input,
            responses_api_request=responses_api_request,
            litellm_metadata=litellm_metadata,
        )
        if use_alias_candidate_probe:
            return await _return_opencode_zen_alias_stream_after_first_event(
                streaming_iterator=streaming_iterator,
                completion_response=completion_response,
                completion_call_kwargs=completion_call_kwargs,
                rollup_kwargs=rollup_kwargs,
            )
        stream_response = _build_opencode_zen_direct_stream_response(
            streaming_iterator=streaming_iterator,
            rollup_kwargs=rollup_kwargs,
            request_body=request_body,
        )
        # D1-574: peek for pre-first-byte streaming failures
        try:
            peek = await _aawm_alias_streaming.peek_streaming_response(
                stream_response,
                max_chunks=1,
                max_bytes=_OPENCODE_ZEN_DIRECT_PEEK_MAX_BYTES,
                terminalizer=_aawm_alias_streaming._get_stream_timeout_terminalizer(
                    stream_response
                ),
            )
        except Exception as peek_exc:
            _maybe_raise_opencode_zen_direct_rate_limit(peek_exc)
            raise
        return peek.response

    responses_api_response = (
        LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            chat_completion_response=completion_response,
            request_input=request_input,
            responses_api_request=responses_api_request,
        )
    )
    response_body = json.loads(_serialize_responses_adapter_response(responses_api_response))
    if _is_codex_auto_agent_empty_success_responses_body(response_body):
        _raise_codex_auto_agent_empty_success_response(
            response_body=response_body,
            adapter_model=adapter_model,
            adapter="codex_opencode_zen_completion_adapter",
            adapter_label="OpenCode Zen chat-completions",
        )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="OpenCode Zen",
    )
    return _build_responses_response_from_adapter_response(
        responses_api_response,
        request_body=(
            request_body
            if isinstance(request_body, dict)
            else (
                {"litellm_metadata": litellm_metadata}
                if isinstance(litellm_metadata, dict)
                else None
            )
        ),
    )


_OPENCODE_GO_CHAT_COMPLETIONS_ROUTE = "/zen/go/v1/chat/completions"
_OPENCODE_GO_AUTH_HEADER_NAMES = frozenset(
    {"authorization", "api-key", "x-api-key", "proxy-authorization"}
)
_OPENCODE_GO_RESPONSES_IDENTITY_HEADERS = (
    "accept",
    "accept-encoding",
    "content-type",
    "traceparent",
    "tracestate",
    "x-aawm-session-id",
    "x-agent-session-id",
    "x-client-id",
    "x-client-request-id",
    "x-claude-session-id",
    "x-codex-session-id",
    "x-conversation-id",
    "x-meta-ai-gateway-session-id",
    "x-request-id",
    "x-session-id",
    "x-tbh-session-id",
)
_OPENCODE_GO_BLOCKED_FORWARD_HEADERS = [
    "authorization",
    "api-key",
    "x-api-key",
    "proxy-authorization",
    "session-id",
    "session_id",
]
_OPENCODE_GO_TOOLS_INDEX_RE = re.compile(r"tools\[(\d+)\]")
# OC-028: one Go wire call per handler invocation. Alias retries belong to
# the candidate loop; inner LiteLLM wrapper retries, the OpenAI client's
# default max_retries=2, and the adapter's HTTP 422 drop-params replay
# would hide extra transport calls inside one attempt. Direct Responses
# retries stay on pass_through pre-first-byte hidden retry.
_OPENCODE_GO_INNER_COMPLETION_RETRY_KWARGS = {
    "num_retries": 0,
    "max_retries": 0,
    "caller_managed_hidden_retry": True,
}


@dataclass(frozen=True)
class OpenCodeGoRetryTimeoutPolicy:
    """Retry and timeout contract for one Go wire call."""

    alias_probe_timeout_seconds: float
    caller_managed_hidden_retry: bool
    retryable_upstream_status_codes: tuple[int, ...]


@dataclass(frozen=True)
class OpenCodeGoEgressPlan:
    """Immutable Go call plan consumed by validation, logging, and transport."""

    config: Any
    canonical_model: str
    canonical_request_body: dict[str, Any]
    provider_bound_body: dict[str, Any]
    target_base: str
    target_url: str
    api_base: str
    api_key: str
    headers: dict[str, str]
    credential_family: str
    expected_target_family: str
    client_requested_stream: bool
    transport_mode: str
    retry_timeout: OpenCodeGoRetryTimeoutPolicy
    proxy_server_request: dict[str, Any]
    shared_session: Any
    litellm_metadata: dict[str, Any]
    completion_kwargs: Optional[dict[str, Any]]
    request_input: Any
    responses_api_request: Any
    advertised_tools: Any
    is_known_free_direct: bool
    use_alias_candidate_probe: bool
    opencode_session_identity: Optional[str]


def _build_opencode_go_egress_headers(
    *,
    api_key: str,
    request: Request,
    session_identity: Optional[str],
) -> dict[str, str]:
    """Build the server-owned Go header contract.

    Caller Authorization / api-key headers are never copied. Auth is
    written once from the Go credential.
    """
    assembled = BaseOpenAIPassThroughHandler._assemble_headers(
        api_key=api_key,
        request=request,
    )
    headers: dict[str, str] = {}
    for key, value in dict(assembled).items():
        if str(key).lower() in _OPENCODE_GO_AUTH_HEADER_NAMES:
            continue
        headers[str(key)] = str(value)
    headers["authorization"] = f"Bearer {api_key}"
    headers["api-key"] = api_key
    if session_identity is not None:
        headers["x-opencode-session"] = session_identity
    return headers


def _build_opencode_go_egress_plan(
    *,
    request: Request,
    canonical_model: str,
    canonical_request_body: dict[str, Any],
    provider_bound_body: dict[str, Any],
    endpoint: str,
    api_key: str,
    client_requested_stream: bool,
    transport_mode: str,
    litellm_metadata: dict[str, Any],
    completion_kwargs: Optional[dict[str, Any]],
    request_input: Any,
    responses_api_request: Any,
    advertised_tools: Any,
    is_known_free_direct: bool,
    use_alias_candidate_probe: bool,
    opencode_session_identity: Optional[str],
    alias_probe_timeout_seconds: float,
    target_base: str,
    target_url: str,
    headers: dict[str, str],
) -> OpenCodeGoEgressPlan:
    """Materialize one Go plan from carried preflight context.

    Remaining local target, header, or egress-validation failures stay
    inside the typed no-call boundary.
    """
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        adapter_config as go_adapter_config,
    )

    _ = endpoint
    config = go_adapter_config.CODEX_OPENCODE_GO
    try:
        resolved_target_base = str(target_base)
        resolved_target_url = str(target_url)
        if not resolved_target_base or not resolved_target_url:
            raise ValueError("OpenCode Go egress target is incomplete")
        api_base = f"{resolved_target_base.rstrip('/')}/v1"
    except Exception as exc:
        raise_opencode_go_preflight(
            exc,
            reason="invalid_target",
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
    try:
        resolved_headers = {
            str(key): str(value)
            for key, value in _headers_without_pc16_validation(headers).items()
        }
        if not resolved_headers:
            raise ValueError("OpenCode Go egress headers are empty")
    except Exception as exc:
        raise_opencode_go_preflight(
            exc,
            reason="invalid_headers",
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
    retryable_source = globals().get(
        "_AAWM_ALIAS_CANDIDATE_RETRYABLE_UPSTREAM_STATUS_CODES",
        (),
    )
    try:
        retryable = tuple(dict.fromkeys((429, *tuple(retryable_source))))
    except TypeError:
        retryable = (429,)
    try:
        plan = OpenCodeGoEgressPlan(
            config=config,
            canonical_model=canonical_model,
            canonical_request_body=dict(canonical_request_body),
            provider_bound_body=dict(provider_bound_body),
            target_base=resolved_target_base,
            target_url=resolved_target_url,
            api_base=api_base,
            api_key=api_key,
            headers=resolved_headers,
            credential_family=config.credential_family,
            expected_target_family=config.expected_target_family,
            client_requested_stream=client_requested_stream,
            transport_mode=transport_mode,
            retry_timeout=OpenCodeGoRetryTimeoutPolicy(
                alias_probe_timeout_seconds=alias_probe_timeout_seconds,
                caller_managed_hidden_retry=True,
                retryable_upstream_status_codes=retryable,
            ),
            proxy_server_request=_completion_adapter_proxy_server_request(
                request=request,
                body=dict(canonical_request_body),
                litellm_metadata=litellm_metadata,
            ),
            shared_session=_get_proxy_shared_aiohttp_session(),
            litellm_metadata=dict(litellm_metadata),
            completion_kwargs=(
                dict(completion_kwargs) if isinstance(completion_kwargs, dict) else None
            ),
            request_input=request_input,
            responses_api_request=responses_api_request,
            advertised_tools=advertised_tools,
            is_known_free_direct=is_known_free_direct,
            use_alias_candidate_probe=use_alias_candidate_probe,
            opencode_session_identity=opencode_session_identity,
        )
        HttpPassThroughEndpointHelpers.validate_outgoing_egress(
            url=plan.target_url,
            headers=plan.headers,
            credential_family=plan.credential_family,
            expected_target_family=plan.expected_target_family,
        )
    except Exception as exc:
        raise_opencode_go_preflight(
            exc,
            reason="egress_validation",
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
    return plan


def _emit_opencode_go_plan_access_log(
    request: Request,
    plan: OpenCodeGoEgressPlan,
    rollup_kwargs: dict[str, Any],
) -> None:
    _annotate_request_scope_for_adapted_access_log(
        request, httpx.URL(str(plan.target_url))
    )
    _emit_adapted_route_access_log(
        request=request,
        target_url=str(plan.target_url),
        request_body=plan.canonical_request_body,
        rollup_kwargs=rollup_kwargs,
        adapter_label=plan.config.adapter_label,
        provider_bound_body=plan.provider_bound_body,
    )


def _opencode_go_completion_call_kwargs(
    plan: OpenCodeGoEgressPlan,
) -> dict[str, Any]:
    """Chat-transport kwargs from the plan without duplicate Authorization."""
    extra_headers = {
        key: value
        for key, value in plan.headers.items()
        if str(key).lower() not in _OPENCODE_GO_AUTH_HEADER_NAMES
    }
    completion_kwargs = plan.completion_kwargs or plan.provider_bound_body
    call_kwargs: dict[str, Any] = {
        **completion_kwargs,
        **_OPENCODE_GO_INNER_COMPLETION_RETRY_KWARGS,
        "api_key": plan.api_key,
        "api_base": plan.api_base,
        "litellm_metadata": plan.litellm_metadata,
        "proxy_server_request": dict(plan.proxy_server_request),
        "shared_session": plan.shared_session,
    }
    if extra_headers:
        call_kwargs["extra_headers"] = extra_headers
    return call_kwargs


def _opencode_go_tool_type(tool: Any) -> Optional[str]:
    return opencode_go_tool_type(tool)


def _opencode_go_tool_types(tools: Any) -> list[str]:
    return opencode_go_tool_types(tools)


def _extract_opencode_go_offending_tool_index(message: str) -> Optional[int]:
    return extract_opencode_go_offending_tool_index(message)


def _sanitize_opencode_go_error_text(message: Any, *, api_key: Any = None) -> str:
    text = str(message or "")
    if isinstance(api_key, str) and api_key:
        text = text.replace(api_key, "[REDACTED]")
    return sanitize_credential_error_message(text, limit=512)


def _opencode_go_bounded_drop_types(items: Any) -> list[str]:
    """Return unique dropped item types without names, arguments, or bodies."""
    bounded: list[str] = []
    seen: set[str] = set()
    if not isinstance(items, list):
        return bounded
    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if not isinstance(item_type, str):
            continue
        normalized = item_type.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        bounded.append(normalized)
    return bounded


def _opencode_go_required_tool_choice_removed(removed_tool_choice: Any) -> bool:
    """True when dropped tool_choice carried required or targeted semantics."""
    if removed_tool_choice is None:
        return False
    if isinstance(removed_tool_choice, str):
        return (
            removed_tool_choice != ""
            and removed_tool_choice not in _OPENCODE_GO_NONSEMANTIC_TOOL_CHOICE
        )
    return True


def _opencode_go_semantic_adaptation_drop_reasons(
    *,
    unsupported_hosted_tools: Any,
    unsupported_input_items: Any,
    removed_tool_choice: Any,
) -> list[str]:
    """Classify lossy Go drops. Unknown undropped annotations stay non-fatal."""
    reasons: list[str] = []
    if isinstance(unsupported_hosted_tools, list) and unsupported_hosted_tools:
        reasons.append("hosted_tools")
    if isinstance(unsupported_input_items, list) and unsupported_input_items:
        reasons.append("input_items")
    if _opencode_go_required_tool_choice_removed(removed_tool_choice):
        reasons.append("tool_choice")
    return reasons


def _reject_opencode_go_lossy_capability_adaptation_if_needed(
    *,
    adapter_model: str,
    use_alias_candidate_probe: bool,
    unsupported_hosted_tools: Any,
    unsupported_input_items: Any,
    removed_tool_choice: Any,
) -> None:
    """Fail closed on meaning-changing Go drops before credential or transport."""
    reasons = _opencode_go_semantic_adaptation_drop_reasons(
        unsupported_hosted_tools=unsupported_hosted_tools,
        unsupported_input_items=unsupported_input_items,
        removed_tool_choice=removed_tool_choice,
    )
    if not reasons:
        return

    from litellm.proxy._types import ProxyException

    hosted_tool_types = _opencode_go_bounded_drop_types(unsupported_hosted_tools)
    input_item_types = _opencode_go_bounded_drop_types(unsupported_input_items)
    dropped_summary = ", ".join(reasons)
    if use_alias_candidate_probe:
        message = (
            "OpenCode Go candidate is ineligible: request adaptation would "
            f"silently drop {dropped_summary}; model={adapter_model}"
        )
    else:
        message = (
            "OpenCode Go request is unsupported: request adaptation would "
            f"silently drop {dropped_summary}; model={adapter_model}"
        )
    proxy_exc = ProxyException(
        message=message,
        type="invalid_request_error",
        param="model",
        code=400,
    )
    setattr(proxy_exc, "status_code", 400)
    setattr(proxy_exc, "candidate_status", "ineligible")
    setattr(proxy_exc, "ineligibility_reason", "unsupported")
    setattr(proxy_exc, "failure_phase", "candidate_preflight")
    setattr(proxy_exc, "attempted_provider_call", False)
    setattr(
        proxy_exc,
        "detail",
        {
            "error": {
                "message": message,
                "code": "aawm_codex_auto_agent_candidate_ineligible",
            },
            "failure_phase": "candidate_preflight",
            "attempted_provider_call": False,
            "dropped": {
                "reasons": reasons,
                "hosted_tool_types": hosted_tool_types,
                "input_item_types": input_item_types,
                "required_tool_choice": _opencode_go_required_tool_choice_removed(
                    removed_tool_choice
                ),
            },
        },
    )
    raise proxy_exc


def _build_opencode_go_provider_rejection_evidence(
    *,
    target_url: Any,
    exc: BaseException,
    advertised_tools: Any = None,
    completion_tools: Any = None,
    api_key: Any = None,
    local_timeout: bool = False,
    request: Any = None,
    expected_target_family: Any = _OPENCODE_GO_TARGET_FAMILY,
    failure_phase: Any = "provider_attempt",
    call_mode: Any = None,
) -> dict[str, Any]:
    classification = None
    if isinstance(exc, Exception):
        status_code = extract_opencode_go_status_code(exc)
        classification = classify_opencode_go_failure(
            exc=exc,
            url=target_url,
            custom_llm_provider="opencode_go",
            status_code=status_code,
            local_timeout=local_timeout,
        )
        if classification is not None:
            apply_opencode_go_failure_classification(exc, classification)
    return build_opencode_go_rejection_evidence(
        target_url=target_url,
        exc=exc,
        advertised_tools=advertised_tools,
        completion_tools=completion_tools,
        api_key=api_key,
        request=request,
        expected_target_family=expected_target_family,
        failure_phase=failure_phase,
        call_mode=call_mode,
        classification=classification,
    )


def _record_opencode_go_provider_rejection_evidence(
    request: Any,
    evidence: dict[str, Any],
    *,
    exc: Any = None,
    adapter_model: Any = None,
    request_body: Any = None,
) -> dict[str, Any]:
    recorded = record_opencode_go_rejection_evidence(
        request,
        evidence,
        exc=exc,
    )
    _persist_opencode_go_direct_rejection_audit(
        request=request,
        evidence=recorded,
        adapter_model=adapter_model,
        request_body=request_body if isinstance(request_body, dict) else None,
    )
    return recorded


async def _stream_opencode_go_chat_completions_response(  # noqa: PLR0915
    *,
    completion_response: Any,
    adapter_model: str,
    request_input: Any,
    responses_api_request: Any,
    litellm_metadata: dict[str, Any],
    canonical_request_body: dict[str, Any],
    request: Request,
    target_url: str,
    rollup_kwargs: dict[str, Any],
    use_alias_candidate_probe: bool,
    first_event_timeout_seconds: float,
) -> Response:
    """Peek one Go Chat Completions chunk, then stream Responses SSE incrementally."""
    import asyncio

    from fastapi.responses import StreamingResponse

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.opencode_go_streaming import (
        OPENCODE_GO_FIRST_EVENT_PEEK_MAX_BYTES,
        OPENCODE_GO_FIRST_EVENT_PEEK_MAX_CHUNKS,
        OpenCodeGoChatCompletionsToResponsesAdapter,
        OpenCodeGoUpstreamChunkAdapter,
        close_opencode_go_stream_resource,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
        _responses_sse_from_iterator,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        streaming as go_alias_streaming,
    )

    chunk_adapter = OpenCodeGoUpstreamChunkAdapter(completion_response)
    try:
        await asyncio.wait_for(
            chunk_adapter.prime_first_chunk(),
            timeout=first_event_timeout_seconds,
        )
    except BaseException:
        await close_opencode_go_stream_resource(chunk_adapter)
        raise

    if chunk_adapter.exhausted_before_first_chunk:
        await close_opencode_go_stream_resource(chunk_adapter)
        raise_empty = globals().get("_raise_codex_auto_agent_empty_success_response")
        if callable(raise_empty):
            diagnostic = globals().get("_build_empty_success_responses_diagnostic")
            if not callable(diagnostic):
                from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.stream_collect import (
                    _build_empty_success_responses_diagnostic as diagnostic,
                )
            raise_empty.__globals__.setdefault(
                "_build_empty_success_responses_diagnostic",
                diagnostic,
            )
            raise_empty(
                response_body={
                    "id": "resp_opencode_go",
                    "object": "response",
                    "status": "completed",
                    "output": [],
                    "model": adapter_model,
                },
                adapter_model=adapter_model,
                adapter="codex_opencode_go_adapter",
                adapter_label="OpenCode Go",
            )
        raise RuntimeError("OpenCode Go stream ended before the first chunk")

    responses_adapter = OpenCodeGoChatCompletionsToResponsesAdapter(
        model=adapter_model,
        litellm_custom_stream_wrapper=chunk_adapter,
        request_input=request_input,
        responses_api_request=responses_api_request,
        litellm_metadata=litellm_metadata,
    )
    stream_response = StreamingResponse(
        _responses_sse_from_iterator(
            responses_adapter,
            request_body=canonical_request_body,
        ),
        media_type="text/event-stream",
    )
    go_alias_streaming._bind_stream_cleanup(
        stream_response,
        chunk_adapter.aclose,
    )
    intake_builder = globals().get("_build_malformed_tool_call_intake_context")
    intake_context = (
        intake_builder(
            request,
            canonical_request_body,
            adapter="codex_opencode_go_adapter",
            upstream_url=target_url,
            provider="opencode_go",
        )
        if callable(intake_builder)
        else None
    )
    bind_timeout = globals().get("_bind_responses_stream_timeout_terminalizer")
    if callable(bind_timeout):
        stream_response = bind_timeout(
            stream_response,
            adapter_model=adapter_model,
            adapter_label="OpenCode Go",
            provider="opencode_go",
            intake_context=intake_context,
            rollup_kwargs=rollup_kwargs,
        )
    setattr(stream_response, "_aawm_session_owner_promotion_deferred", True)
    try:
        peek = await go_alias_streaming.peek_streaming_response(
            stream_response,
            max_chunks=OPENCODE_GO_FIRST_EVENT_PEEK_MAX_CHUNKS,
            max_bytes=OPENCODE_GO_FIRST_EVENT_PEEK_MAX_BYTES,
            terminalizer=go_alias_streaming._get_stream_timeout_terminalizer(
                stream_response
            ),
        )
    except BaseException:
        await close_opencode_go_stream_resource(chunk_adapter)
        raise
    peeked_first_event = bool(peek.buffered_chunks) or peek.stop_reason in {
        "byte_limit",
        "chunk_limit",
        "pending_stream",
    }
    if not peeked_first_event:
        await close_opencode_go_stream_resource(chunk_adapter)
        if use_alias_candidate_probe:
            _raise_opencode_go_alias_candidate_upstream_timeout(
                asyncio.TimeoutError("OpenCode Go stream produced no first event")
            )
        raise RuntimeError("OpenCode Go stream produced no first event")
    setattr(peek.response, "_aawm_session_owner_promotion_deferred", True)
    return _record_adapted_completed_route_rollup_after_stream(
        peek.response,
        rollup_kwargs,
        adapter_label="OpenCode Go",
    )
async def _prepare_opencode_go_preflight_egress(
    *,
    request: Any,
    endpoint: str,
    opencode_session_identity: Optional[str],
    use_alias_candidate_probe: bool,
) -> tuple[str, str, str, dict[str, str]]:
    """Resolve Go target, credentials, headers, and egress guard before I/O.

    Local failures are raised as no-call preflight outcomes. Provider-returned
    authentication is never relabeled here because this helper runs before the
    transport commitment point.
    """

    try:
        target_base_url = _get_opencode_go_target_base()
        target_url = _join_opencode_zen_passthrough_url(
            base_target_url=target_base_url,
            endpoint=endpoint,
        )
    except Exception as exc:
        raise_opencode_go_preflight(
            exc,
            reason="invalid_target",
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
    try:
        # Host publish wins after install(). The import is deferred because
        # the OpenCode runtime package imports this module. There is no
        # fallback to the Zen candidate loader or auth_data["opencode"].
        load_go_key = globals().get("_load_opencode_go_api_key")
        if not callable(load_go_key):
            from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
                _load_opencode_go_api_key as load_go_key,
            )
        api_key = await load_go_key()
    except (FileNotFoundError, ValueError, OSError, TypeError, RuntimeError) as exc:
        raise_opencode_go_preflight(
            exc,
            reason=classify_opencode_go_credential_preflight_reason(exc),
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
    try:
        custom_headers = _build_opencode_go_egress_headers(
            api_key=api_key,
            request=request,
            session_identity=opencode_session_identity,
        )
    except Exception as exc:
        raise_opencode_go_preflight(
            exc,
            reason="invalid_headers",
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
    try:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            adapter_config as go_adapter_config,
        )

        go_config = go_adapter_config.CODEX_OPENCODE_GO
        HttpPassThroughEndpointHelpers.validate_outgoing_egress(
            url=target_url,
            headers=custom_headers,
            credential_family=go_config.credential_family,
            expected_target_family=go_config.expected_target_family,
        )
    except Exception as exc:
        raise_opencode_go_preflight(
            exc,
            reason="egress_validation",
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
    return target_base_url, target_url, api_key, custom_headers


def _raise_opencode_go_alias_candidate_upstream_timeout(
    exc: Exception,
) -> None:
    classification = classify_opencode_go_failure(
        exc=exc,
        custom_llm_provider="opencode_go",
        local_timeout=isinstance(exc, (TimeoutError, httpx.TimeoutException)),
    )
    if classification is not None:
        apply_opencode_go_failure_classification(exc, classification)
    raise exc


async def _handle_codex_opencode_go_adapter_route(  # noqa: PLR0915
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> Response:
    import asyncio

    import litellm
    from fastapi.responses import StreamingResponse
    from litellm.llms.anthropic.experimental_pass_through.providers.opencode_zen.constants import (
        _OPENCODE_GO_FREE_MODELS,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.request_build import (
        _is_empty_success_responses_body as _go_is_empty_success_responses_body,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
        _serialize_responses_adapter_response as _serialize_go_response,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.stream_collect import (
        _build_empty_success_responses_diagnostic as _go_build_empty_success_diagnostic,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_candidate_calls import (
        _OPENCODE_GO_ALIAS_CANDIDATE_TIMEOUT_SECONDS as _go_probe_timeout_seconds,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as _opencode_session_affinity,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.opencode_go_retained_history import (
        apply_opencode_go_retained_chat_history,
        apply_opencode_go_retained_responses_history,
        drop_opencode_go_previous_response_id,
        extract_opencode_go_previous_response_id,
        resolve_opencode_go_retained_history,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    _ = endpoint, fastapi_response, user_api_key_dict
    # OC-031: authoritative known-free Go models must record one
    # response_cost=0.0 through the shared logging object. Compute the
    # free status here and hand it to the shared completion-call path
    # instead of discarding it.
    is_known_free_direct = (
        not use_alias_candidate_probe
        and adapter_model in _OPENCODE_GO_FREE_MODELS
    )
    request_body = dict(prepared_request_body)
    request_body["model"] = adapter_model
    opencode_session_identity = (
        _opencode_session_affinity.resolve_canonical_session_identity(
            request,
            request_body,
        )
    )
    model_info: Any = None
    try:
        # The provider-prefixed catalog row is the source of truth for the
        # wire shape. Unknown rows retain the historical chat path.
        model_info = litellm.get_model_info(
            f"opencode/{adapter_model}",
            custom_llm_provider="opencode_go",
        )
    except Exception:
        model_info = None
    if (
        isinstance(model_info, dict)
        and str(model_info.get("mode") or "").strip().lower() == "responses"
    ):
        from copy import deepcopy

        import json as _json

        canonical_request_body = deepcopy(request_body)
        adapted_request_body = normalize_codex_collaboration_dispatch_body(
            deepcopy(request_body),
            request=request,
        )
        input_items = adapted_request_body.get("input")
        if isinstance(input_items, list):
            provider_input_items = list(input_items)
            agent_messages_rewritten = False
            for index, item in enumerate(input_items):
                if not isinstance(item, dict) or item.get("type") != "agent_message":
                    continue
                content = item.get("content")
                if isinstance(content, list):
                    visible_text = "\n".join(
                        part["text"]
                        for part in content
                        if isinstance(part, dict)
                        and part.get("type") in {"input_text", "text"}
                        and isinstance(part.get("text"), str)
                    )
                elif isinstance(content, str):
                    visible_text = content
                else:
                    visible_text = ""
                role = item.get("role")
                if not isinstance(role, str) or not role.strip():
                    role = "user"
                provider_input_items[index] = {
                    "type": "message",
                    "role": role,
                    "content": visible_text,
                }
                agent_messages_rewritten = True
            if agent_messages_rewritten:
                adapted_request_body = dict(adapted_request_body)
                adapted_request_body["input"] = provider_input_items
        (
            adapted_request_body,
            _adapted_custom_tools,
        ) = _adapt_codex_custom_tools_to_functions_from_request_body(
            adapted_request_body
        )
        (
            adapted_request_body,
            _adapted_namespace_tools,
        ) = _adapt_codex_namespace_tools_to_functions_from_request_body(
            adapted_request_body
        )
        (
            adapted_request_body,
            _tool_description_patch_events,
        ) = _apply_codex_tool_description_patches_to_request_body(
            adapted_request_body
        )
        (
            adapted_request_body,
            _unsupported_hosted_tools,
        ) = _drop_unsupported_codex_hosted_tools_from_request_body(
            adapted_request_body
        )
        drop_unsupported_request_params = globals().get(
            "_drop_unsupported_codex_request_params_from_request_body"
        )
        if callable(drop_unsupported_request_params):
            (
                adapted_request_body,
                _unsupported_request_params,
            ) = drop_unsupported_request_params(adapted_request_body)
        (
            adapted_request_body,
            _unsupported_input_items,
        ) = _drop_unsupported_codex_input_items_from_request_body(
            adapted_request_body
        )
        (
            adapted_request_body,
            _removed_tool_choice,
        ) = _drop_tool_choice_without_tools_from_request_body(adapted_request_body)
        _reject_opencode_go_lossy_capability_adaptation_if_needed(
            adapter_model=adapter_model,
            use_alias_candidate_probe=use_alias_candidate_probe,
            unsupported_hosted_tools=_unsupported_hosted_tools,
            unsupported_input_items=_unsupported_input_items,
            removed_tool_choice=_removed_tool_choice,
        )
        litellm_metadata = dict(canonical_request_body.get("litellm_metadata") or {})
        go_retained_history = await resolve_opencode_go_retained_history(
            previous_response_id=extract_opencode_go_previous_response_id(
                adapted_request_body
            ),
            current_input=adapted_request_body.get("input", ""),
            current_instructions=adapted_request_body.get("instructions"),
            request=request,
            request_body=canonical_request_body,
        )
        drop_opencode_go_previous_response_id(adapted_request_body)
        (
            target_base_url,
            target_url,
            api_key,
            custom_headers,
        ) = await _prepare_opencode_go_preflight_egress(
            request=request,
            endpoint="/v1/responses",
            opencode_session_identity=opencode_session_identity,
            use_alias_candidate_probe=use_alias_candidate_probe,
        )
        adapted_request_body = await apply_opencode_go_retained_responses_history(
            adapted_request_body=adapted_request_body,
            decision=go_retained_history,
            adapter_model=adapter_model,
            litellm_metadata=litellm_metadata,
        )
        plan = _build_opencode_go_egress_plan(
            request=request,
            canonical_model=adapter_model,
            canonical_request_body=canonical_request_body,
            provider_bound_body=adapted_request_body,
            endpoint="/v1/responses",
            api_key=api_key,
            client_requested_stream=bool(adapted_request_body.get("stream")),
            transport_mode="responses",
            litellm_metadata=litellm_metadata,
            completion_kwargs=None,
            request_input=None,
            responses_api_request=None,
            advertised_tools=canonical_request_body.get("tools"),
            is_known_free_direct=is_known_free_direct,
            use_alias_candidate_probe=use_alias_candidate_probe,
            opencode_session_identity=opencode_session_identity,
            alias_probe_timeout_seconds=_go_probe_timeout_seconds,
            target_base=target_base_url,
            target_url=target_url,
            headers=custom_headers,
        )
        target_url = plan.target_url
        rollup_kwargs = _build_adapted_route_rollup_kwargs(plan.litellm_metadata)
        _emit_opencode_go_plan_access_log(request, plan, rollup_kwargs)
        # Forward only request/session correlation headers. Exact auth and
        # OpenAI session markers stay server-owned to satisfy the egress guard.
        try:
            response_awaitable = pass_through_request(
                request=request,
                target=plan.target_url,
                custom_headers=plan.headers,
                user_api_key_dict=user_api_key_dict,
                custom_body=plan.provider_bound_body,
                forward_headers=True,
                allowed_forward_headers=list(_OPENCODE_GO_RESPONSES_IDENTITY_HEADERS),
                allowed_pass_through_prefixed_headers=list(
                    _OPENCODE_GO_RESPONSES_IDENTITY_HEADERS
                ),
                blocked_pass_through_prefixed_headers=list(
                    _OPENCODE_GO_BLOCKED_FORWARD_HEADERS
                ),
                stream=plan.client_requested_stream,
                custom_llm_provider="opencode_go",
                egress_credential_family=plan.credential_family,
                expected_target_family=plan.expected_target_family,
                retryable_upstream_status_codes=list(
                    plan.retry_timeout.retryable_upstream_status_codes
                ),
                caller_managed_hidden_retry=(
                    plan.retry_timeout.caller_managed_hidden_retry
                ),
                defer_session_owner_promotion=True,
            )
            if plan.use_alias_candidate_probe:
                response = await asyncio.wait_for(
                    response_awaitable,
                    timeout=plan.retry_timeout.alias_probe_timeout_seconds,
                )
            else:
                response = await response_awaitable
        except Exception as exc:
            evidence = _build_opencode_go_provider_rejection_evidence(
                target_url=plan.target_url,
                exc=exc,
                advertised_tools=plan.advertised_tools,
                completion_tools=plan.provider_bound_body.get("tools"),
                api_key=plan.api_key,
                local_timeout=(
                    plan.use_alias_candidate_probe
                    and isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException))
                ),
                request=request,
                expected_target_family=plan.expected_target_family,
                failure_phase="provider_attempt",
                call_mode="alias" if use_alias_candidate_probe else "direct",
            )
            _record_opencode_go_provider_rejection_evidence(
                request,
                evidence,
                exc=exc,
                adapter_model=adapter_model,
                request_body=canonical_request_body,
            )
            setattr(exc, "attempted_provider_call", True)
            if evidence["error"]["status"] in {401, 403}:
                setattr(exc, "_aawm_provider_returned", True)
            raise

        intake_context = _build_malformed_tool_call_intake_context(
            request,
            canonical_request_body,
            adapter="codex_opencode_go_adapter",
            upstream_url=target_url,
            provider="opencode_go",
        )
        if isinstance(response, StreamingResponse):
            response = _bind_responses_stream_timeout_terminalizer(
                response,
                adapter_model=adapter_model,
                adapter_label="OpenCode Go",
                provider="opencode_go",
                intake_context=intake_context,
                rollup_kwargs=rollup_kwargs,
            )
        validated_response = await _validate_codex_auto_agent_responses_payload(
            response,
            adapter_model=adapter_model,
            adapter="codex_opencode_go_adapter",
            adapter_label="OpenCode Go",
            intake_context=intake_context,
            request_body=canonical_request_body,
            codex_request=request,
        )
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.encrypted_reasoning_provenance import (
            _stamp_encrypted_reasoning_in_sse_event,
            _stamp_route_identity_in_sse_event,
            build_producer_provenance_from_egress_context,
            stamp_encrypted_reasoning_provenance_in_response,
            stamp_route_identity_in_response,
        )
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
            _iter_sse_event_blocks_with_separator,
        )

        provenance = build_producer_provenance_from_egress_context(
            request_body=plan.canonical_request_body,
            custom_llm_provider="opencode_go",
            egress_credential_family=plan.credential_family,
            expected_target_family=plan.expected_target_family,
            route_family=plan.config.route_family,
        )
        if isinstance(validated_response, StreamingResponse):
            original_iterator = validated_response.body_iterator

            async def _provenance_iterator() -> Any:
                event_blocks = _iter_sse_event_blocks_with_separator(
                    original_iterator
                )
                try:
                    async for event_block, has_separator in event_blocks:
                        lines = event_block.split("\n")
                        data_indexes = [
                            index
                            for index, line in enumerate(lines)
                            if line == "data" or line.startswith("data:")
                        ]
                        if data_indexes:
                            data = "\n".join(
                                lines[index][5:].removeprefix(" ")
                                for index in data_indexes
                            )
                            try:
                                event = _json.loads(data)
                            except _json.JSONDecodeError:
                                event = None
                            if isinstance(event, dict):
                                encrypted_changed = (
                                    _stamp_encrypted_reasoning_in_sse_event(
                                        event, provenance
                                    )
                                )
                                identity_changed = _stamp_route_identity_in_sse_event(
                                    event, provenance
                                )
                                if encrypted_changed or identity_changed:
                                    stamped_lines = [
                                        line
                                        for line in lines
                                        if line != "data"
                                        and not line.startswith("data:")
                                    ]
                                    stamped_lines.insert(
                                        data_indexes[0],
                                        "data: "
                                        + _json.dumps(
                                            event,
                                            ensure_ascii=False,
                                            separators=(",", ":"),
                                        ),
                                    )
                                    event_block = "\n".join(stamped_lines)
                        yield event_block + ("\n\n" if has_separator else "")
                finally:
                    try:
                        await event_blocks.aclose()
                    finally:
                        close = getattr(original_iterator, "aclose", None)
                        if callable(close):
                            await close()

            validated_response.body_iterator = _provenance_iterator()
            validated_response = _bind_responses_wire_stream(
                validated_response,
                request=request,
                adapter_model=adapter_model,
            )
            setattr(validated_response, "_aawm_session_owner_promotion_deferred", True)
            return _record_adapted_completed_route_rollup_after_stream(
                validated_response,
                rollup_kwargs,
                adapter_label="OpenCode Go",
            )

        raw_response_body = getattr(validated_response, "body", None)
        if raw_response_body is None:
            raw_response_body = getattr(validated_response, "content", b"")
        response_body = _json.loads(raw_response_body)
        if not isinstance(response_body, dict):
            response_body = {"id": "resp_opencode_go"}
        response_body["object"] = "response"
        restore_custom = globals().get(
            "_restore_adapted_custom_tool_calls_in_response_body"
        )
        if callable(restore_custom):
            restored_body, restored_custom_count, _custom_tool_adapter_error = (
                restore_custom(
                    response_body,
                    request_body=canonical_request_body,
                    adapter_model=adapter_model,
                )
            )
            if restored_custom_count:
                response_body = restored_body
        restore_namespace = globals().get(
            "_restore_adapted_namespace_tool_calls_in_response_body"
        )
        if callable(restore_namespace):
            restored_body, restored_namespace_count = restore_namespace(
                response_body,
                request_body=canonical_request_body,
                adapter_model=adapter_model,
            )
            if restored_namespace_count:
                response_body = restored_body
        _is_codex_auto_agent_empty_success_responses_body.__globals__.setdefault(
            "_is_empty_success_responses_body",
            _go_is_empty_success_responses_body,
        )
        _raise_codex_auto_agent_empty_success_response.__globals__.setdefault(
            "_build_empty_success_responses_diagnostic",
            _go_build_empty_success_diagnostic,
        )
        if _is_codex_auto_agent_empty_success_responses_body(response_body):
            _raise_codex_auto_agent_empty_success_response(
                response_body=response_body,
                adapter_model=adapter_model,
                adapter="codex_opencode_go_adapter",
                adapter_label="OpenCode Go",
            )
        stamp_encrypted_reasoning_provenance_in_response(response_body, provenance)
        stamp_route_identity_in_response(response_body, provenance)
        _record_adapted_completed_route_rollup_turn(
            rollup_kwargs,
            adapter_label="OpenCode Go",
        )
        return _build_responses_response_from_adapter_response(
            response_body,
            request_body=canonical_request_body,
        )

    advertised_tools = (
        list(request_body.get("tools") or [])
        if isinstance(request_body.get("tools"), list)
        else []
    )
    # Restore dispatchable tool identities before the chat-completion
    # transformation. Match the Cohere/OpenRouter Responses prep order:
    # adapt custom tools, flatten namespace tools, apply description
    # patches, then inspect hosted-tool / input-item / required tool-choice
    # drops and reject before credential or transport work. Console Go
    # chat-completions accept only function tools. Retain the canonical
    # (namespaced/custom) body so tool_call_restore can reconstruct Codex
    # custom_tool_call items.
    canonical_request_body = request_body
    (
        request_body,
        _adapted_custom_tools,
    ) = _adapt_codex_custom_tools_to_functions_from_request_body(request_body)
    (
        request_body,
        _adapted_namespace_tools,
    ) = _adapt_codex_namespace_tools_to_functions_from_request_body(request_body)
    (
        request_body,
        _tool_description_patch_events,
    ) = _apply_codex_tool_description_patches_to_request_body(request_body)
    (
        request_body,
        _unsupported_hosted_tools,
    ) = _drop_unsupported_codex_hosted_tools_from_request_body(request_body)
    (
        request_body,
        _unsupported_input_items,
    ) = _drop_unsupported_codex_input_items_from_request_body(request_body)
    (
        request_body,
        _removed_tool_choice,
    ) = _drop_tool_choice_without_tools_from_request_body(request_body)
    _reject_opencode_go_lossy_capability_adaptation_if_needed(
        adapter_model=adapter_model,
        use_alias_candidate_probe=use_alias_candidate_probe,
        unsupported_hosted_tools=_unsupported_hosted_tools,
        unsupported_input_items=_unsupported_input_items,
        removed_tool_choice=_removed_tool_choice,
    )
    request_input = request_body.get("input", "")
    responses_api_request = {
        key: value
        for key, value in request_body.items()
        if key not in {"input", "model", "litellm_metadata"}
    }
    litellm_metadata = dict(request_body.get("litellm_metadata") or {})
    litellm_metadata["caller_managed_hidden_retry"] = True
    client_requested_stream = bool(request_body.get("stream"))
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.opencode_go_streaming import (
        OPENCODE_GO_CONNECT_TIMEOUT_SECONDS,
        build_opencode_go_stream_timeout,
        close_opencode_go_stream_resource,
    )

    go_retained_history = await resolve_opencode_go_retained_history(
        previous_response_id=extract_opencode_go_previous_response_id(
            responses_api_request
        ),
        current_input=request_input,
        current_instructions=responses_api_request.get("instructions"),
        request=request,
        request_body=canonical_request_body,
    )
    drop_opencode_go_previous_response_id(responses_api_request)
    completion_kwargs = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=adapter_model,
        input=request_input,
        responses_api_request=responses_api_request,
        custom_llm_provider="openai",
        stream=True if client_requested_stream else False,
        metadata=litellm_metadata,
    )
    completion_kwargs["model"] = adapter_model
    completion_kwargs["stream"] = bool(client_requested_stream)
    (
        target_base_url,
        target_url,
        api_key,
        custom_headers,
    ) = await _prepare_opencode_go_preflight_egress(
        request=request,
        endpoint="/v1/chat/completions",
        opencode_session_identity=opencode_session_identity,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )
    completion_kwargs = await apply_opencode_go_retained_chat_history(
        completion_kwargs=completion_kwargs,
        decision=go_retained_history,
    )
    plan = _build_opencode_go_egress_plan(
        request=request,
        canonical_model=adapter_model,
        canonical_request_body=canonical_request_body,
        provider_bound_body=completion_kwargs,
        endpoint="/v1/chat/completions",
        api_key=api_key,
        client_requested_stream=client_requested_stream,
        transport_mode="chat_completions",
        litellm_metadata=litellm_metadata,
        completion_kwargs=completion_kwargs,
        request_input=request_input,
        responses_api_request=responses_api_request,
        advertised_tools=advertised_tools,
        is_known_free_direct=is_known_free_direct,
        use_alias_candidate_probe=use_alias_candidate_probe,
        opencode_session_identity=opencode_session_identity,
        alias_probe_timeout_seconds=_go_probe_timeout_seconds,
        target_base=target_base_url,
        target_url=target_url,
        headers=custom_headers,
    )
    target_url = plan.target_url
    rollup_kwargs = _build_adapted_route_rollup_kwargs(plan.litellm_metadata)
    _emit_opencode_go_plan_access_log(request, plan, rollup_kwargs)
    completion_call_kwargs = _opencode_go_completion_call_kwargs(plan)
    completion_call_kwargs["timeout"] = build_opencode_go_stream_timeout()
    perform = globals().get("_perform_opencode_zen_completion_call")
    stream_fn = globals().get("_stream_opencode_go_chat_completions_response")
    completion_response: Any = None
    try:
        if callable(perform):
            completion_awaitable = perform(
                completion_call_kwargs=completion_call_kwargs,
                litellm_metadata=plan.litellm_metadata,
                accepted_trace_user_id=None,
                is_known_free_direct=plan.is_known_free_direct,
            )
        else:
            completion_awaitable = litellm.acompletion(**completion_call_kwargs)
        if plan.use_alias_candidate_probe:
            completion_response = await asyncio.wait_for(
                completion_awaitable,
                timeout=plan.retry_timeout.alias_probe_timeout_seconds,
            )
        elif client_requested_stream:
            completion_response = await asyncio.wait_for(
                completion_awaitable,
                timeout=OPENCODE_GO_CONNECT_TIMEOUT_SECONDS,
            )
        else:
            completion_response = await completion_awaitable
    except Exception as exc:
        await close_opencode_go_stream_resource(completion_response)
        evidence = _build_opencode_go_provider_rejection_evidence(
            target_url=plan.target_url,
            exc=exc,
            advertised_tools=plan.advertised_tools,
            completion_tools=(plan.completion_kwargs or {}).get("tools"),
            api_key=plan.api_key,
            local_timeout=(
                    plan.use_alias_candidate_probe
                    and isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException))
            ),
            request=request,
            expected_target_family=plan.expected_target_family,
            failure_phase="provider_attempt",
            call_mode="alias" if use_alias_candidate_probe else "direct",
        )
        _record_opencode_go_provider_rejection_evidence(
            request,
            evidence,
            exc=exc,
            adapter_model=adapter_model,
            request_body=canonical_request_body,
        )
        setattr(exc, "attempted_provider_call", True)
        if evidence["error"]["status"] in {401, 403}:
            setattr(exc, "_aawm_provider_returned", True)
        raise
    if client_requested_stream:
        if not callable(stream_fn):
            stream_fn = _stream_opencode_go_chat_completions_response
        try:
            return await stream_fn(
                completion_response=completion_response,
                adapter_model=adapter_model,
                request_input=request_input,
                responses_api_request=responses_api_request,
                litellm_metadata=litellm_metadata,
                canonical_request_body=canonical_request_body,
                request=request,
                target_url=target_url,
                rollup_kwargs=rollup_kwargs,
                use_alias_candidate_probe=use_alias_candidate_probe,
                first_event_timeout_seconds=_go_probe_timeout_seconds,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            evidence = _build_opencode_go_provider_rejection_evidence(
                target_url=target_url,
                exc=exc,
                advertised_tools=advertised_tools,
                completion_tools=completion_kwargs.get("tools"),
                api_key=api_key,
                local_timeout=(
                    use_alias_candidate_probe
                    and isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException))
                ),
            )
            _record_opencode_go_provider_rejection_evidence(request, evidence)
            if use_alias_candidate_probe:
                _raise_opencode_go_alias_candidate_upstream_timeout(exc)
            raise
    if isinstance(completion_response, dict):
        from litellm.types.utils import ModelResponse

        completion_response = ModelResponse(**completion_response)
    # D1-574/OC-031: mirror the OpenCode Zen free-model behavior. The
    # generic cost lookup cannot resolve openai/<model> to the
    # opencode/<model> zero-price entry, so stamp the explicit zero onto
    # the response's hidden params for the Logging -> Langfuse path.
    if is_known_free_direct:
        _hidden = getattr(completion_response, "_hidden_params", None)
        if isinstance(_hidden, dict):
            _hidden["response_cost"] = 0.0
    responses_api_response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        chat_completion_response=completion_response,
        request_input=request_input,
        responses_api_request=responses_api_request,
    )
    try:
        responses_api_response.object = "response"
    except Exception:
        pass
    serialized = _serialize_go_response(responses_api_response)
    try:
        response_body = json.loads(serialized)
    except (TypeError, ValueError, NameError):
        response_body = None
    if not isinstance(response_body, dict):
        import json as _json

        try:
            response_body = _json.loads(serialized)
        except (TypeError, ValueError):
            response_body = {"id": getattr(completion_response, "id", "resp_opencode_go")}
    response_body["object"] = "response"
    restore_custom = globals().get("_restore_adapted_custom_tool_calls_in_response_body")
    if callable(restore_custom):
        restored_body, restored_custom_count, _custom_tool_adapter_error = restore_custom(
            response_body,
            request_body=canonical_request_body,
            adapter_model=adapter_model,
        )
        if restored_custom_count:
            response_body = restored_body
    restore_namespace = globals().get(
        "_restore_adapted_namespace_tool_calls_in_response_body"
    )
    if callable(restore_namespace):
        restored_body, restored_namespace_count = restore_namespace(
            response_body,
            request_body=canonical_request_body,
            adapter_model=adapter_model,
        )
        if restored_namespace_count:
            response_body = restored_body
    _is_codex_auto_agent_empty_success_responses_body.__globals__.setdefault(
        "_is_empty_success_responses_body",
        _go_is_empty_success_responses_body,
    )
    _raise_codex_auto_agent_empty_success_response.__globals__.setdefault(
        "_build_empty_success_responses_diagnostic",
        _go_build_empty_success_diagnostic,
    )
    if _is_codex_auto_agent_empty_success_responses_body(response_body):
        _raise_codex_auto_agent_empty_success_response(
            response_body=response_body,
            adapter_model=adapter_model,
            adapter="codex_opencode_go_adapter",
            adapter_label="OpenCode Go",
        )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="OpenCode Go",
    )
    return _build_responses_response_from_adapter_response(
        response_body,
        request_body=(
            canonical_request_body
            if isinstance(canonical_request_body, dict)
            else request_body
            if isinstance(request_body, dict)
            else None
        ),
    )


async def _handle_codex_nous_chat_completions_adapter_route(  # noqa: PLR0915
    *,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Any,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> Response:
    import copy as _copy
    import json as _json

    from fastapi.responses import StreamingResponse

    import litellm
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
        _serialize_responses_adapter_response as _serialize_nous_response,
    )
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )
    from litellm.secret_managers.credential_error_sanitizer import (
        sanitize_credential_error_message,
    )
    from litellm.secret_managers.hermes_nous_auth import (
        NousAccessTokenRejected,
        NousCredentialPreflightError,
        load_nous_invoke_jwt,
    )

    _ = endpoint, fastapi_response, user_api_key_dict
    request_body = dict(prepared_request_body)
    qualified_candidate_model = request_body.get("model")
    request_body["model"] = adapter_model

    def _policy_helper(name: str) -> Any:
        helper = globals().get(name)
        if callable(helper):
            return helper
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as _lpe,
        )

        return getattr(_lpe, name)

    raw_tool_choice = request_body.get("tool_choice")
    nous_auto_tool_choice = (
        isinstance(raw_tool_choice, str) and raw_tool_choice == "auto"
    )

    canonical_request_body = _copy.deepcopy(request_body)
    if (
        isinstance(qualified_candidate_model, str)
        and qualified_candidate_model.strip()
    ):
        canonical_request_body["model"] = qualified_candidate_model
    adapted_request_body = _copy.deepcopy(canonical_request_body)
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        carry_pc16_server_workload,
    )

    carry_pc16_server_workload(request_body, adapted_request_body)
    adapt_custom_tools = _policy_helper(
        "_adapt_codex_custom_tools_to_functions_from_request_body"
    )
    adapt_namespace_tools = _policy_helper(
        "_adapt_codex_namespace_tools_to_functions_from_request_body"
    )
    apply_tool_description_patches = _policy_helper(
        "_apply_codex_tool_description_patches_to_request_body"
    )
    drop_hosted_tools = _policy_helper(
        "_drop_unsupported_codex_hosted_tools_from_request_body"
    )
    drop_input_items = _policy_helper(
        "_drop_unsupported_codex_input_items_from_request_body"
    )
    drop_request_params = _policy_helper(
        "_drop_unsupported_codex_request_params_from_request_body"
    )
    drop_tool_choice = _policy_helper(
        "_drop_tool_choice_without_tools_from_request_body"
    )
    (
        adapted_request_body,
        _adapted_custom_tools,
    ) = adapt_custom_tools(
        adapted_request_body
    )
    (
        adapted_request_body,
        _adapted_namespace_tools,
    ) = adapt_namespace_tools(
        adapted_request_body
    )
    (
        adapted_request_body,
        _tool_description_patch_events,
    ) = apply_tool_description_patches(adapted_request_body)
    (
        adapted_request_body,
        _unsupported_hosted_tools,
    ) = drop_hosted_tools(adapted_request_body)
    (
        adapted_request_body,
        _unsupported_input_items,
    ) = drop_input_items(adapted_request_body)
    (
        adapted_request_body,
        _unsupported_request_params,
    ) = drop_request_params(adapted_request_body)
    # Judge the caller's choice before drop_tool_choice removes a substantive
    # tool_choice that arrived without tool definitions.
    caller_tool_choice = adapted_request_body.get("tool_choice")
    (
        adapted_request_body,
        _removed_tool_choice,
    ) = drop_tool_choice(adapted_request_body)
    if nous_auto_tool_choice:
        adapted_request_body.pop("tool_choice", None)
    # Keep the qualified candidate identity for catalog-backed policy lookups,
    # but send the resolver's stripped model name to Nous egress.
    adapted_request_body["model"] = adapter_model
    # Nous does not advertise native parallel tool calling. Keep the original
    # request for provenance, but omit this optional field from provider egress.
    adapted_request_body.pop("parallel_tool_calls", None)
    request_body = adapted_request_body

    effective_capability_params = litellm.NousChatConfig.effective_capability_params(
        request_body
    )
    if (
        "tool_choice" not in effective_capability_params
        and caller_tool_choice is not None
    ):
        effective_capability_params["tool_choice"] = caller_tool_choice
    client_requested_stream = bool(effective_capability_params.get("stream"))
    requested_tools = bool(effective_capability_params.get("tools"))
    adapted_tool_choice = effective_capability_params.get("tool_choice")
    requested_tool_choice = adapted_tool_choice is not None and not (
        isinstance(adapted_tool_choice, str) and adapted_tool_choice == "auto"
    )
    if client_requested_stream or requested_tools or requested_tool_choice:
        unsupported_capabilities = _nous_alias_probe_unsupported_capabilities(
            client_requested_stream=client_requested_stream,
            requested_tools=requested_tools,
            requested_tool_choice=requested_tool_choice,
            model_info=_nous_catalog_capability_info(
                adapter_model=adapter_model,
            ),
        )
        if unsupported_capabilities:
            if use_alias_candidate_probe:
                diagnostic_request_body = request_body
                judged_tool_choice = effective_capability_params.get("tool_choice")
                if "tool_choice" not in request_body and judged_tool_choice is not None:
                    diagnostic_request_body = {
                        **request_body,
                        "tool_choice": judged_tool_choice,
                    }
                _raise_nous_alias_probe_contract_incompatible(
                    unsupported_capabilities=unsupported_capabilities,
                    request_body=diagnostic_request_body,
                )
            else:
                _raise_nous_direct_dispatch_unsupported(
                    unsupported_capabilities=unsupported_capabilities,
                )

    request_input = request_body.get("input", "")
    responses_api_request = {
        key: value
        for key, value in request_body.items()
        if key not in {"input", "model", "litellm_metadata"}
    }
    litellm_metadata = dict(request_body.get("litellm_metadata") or {})
    completion_kwargs = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=adapter_model,
        input=request_input,
        responses_api_request=responses_api_request,
        custom_llm_provider="nous",
        stream=True if client_requested_stream else None,
        metadata=litellm_metadata,
    )
    completion_kwargs["model"] = adapter_model
    if not request_body.get("tools"):
        completion_kwargs.pop("tools", None)
    previous_response_id = responses_api_request.get("previous_response_id")
    if isinstance(previous_response_id, str) and previous_response_id:
        completion_kwargs = (
            await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
                previous_response_id=previous_response_id,
                litellm_completion_request=completion_kwargs,
            )
        )
    target_url = "https://inference-api.nousresearch.com/v1/chat/completions"
    try:
        api_key = load_nous_invoke_jwt()
    except (NousCredentialPreflightError, NousAccessTokenRejected) as exc:
        from litellm.proxy._types import ProxyException

        message = "Nous credential preflight failed."
        phase = getattr(exc, "phase", None) or "credential_preflight"
        proxy_exc = ProxyException(
            message=message,
            type="invalid_request_error",
            param="model",
            code=400,
        )
        setattr(proxy_exc, "status_code", 400)
        setattr(proxy_exc, "failure_phase", phase)
        setattr(proxy_exc, "attempted_provider_call", False)
        setattr(proxy_exc, "provider_cooldown", False)
        setattr(proxy_exc, "provider_attempt_charge", False)
        setattr(
            proxy_exc,
            "detail",
            {
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "code": "nous_credential_preflight",
                    "phase": phase,
                    "attempted_provider_call": False,
                }
            },
        )
        raise proxy_exc from None
    except Exception:
        from litellm.proxy._types import ProxyException

        message = (
            "Nous Codex auto-agent candidate is unavailable: "
            "Hermes Nous Portal invoke JWT could not be loaded."
        )
        exc = ProxyException(
            message=message,
            type="rate_limit_error",
            param="model",
            code=429,
        )
        setattr(
            exc,
            "detail",
            {
                "error": {
                    "message": message,
                    "code": "aawm_codex_auto_agent_candidate_unavailable",
                }
            },
        )
        raise exc from None
    custom_headers = BaseOpenAIPassThroughHandler._assemble_headers(
        api_key=api_key,
        request=request,
    )
    HttpPassThroughEndpointHelpers.validate_outgoing_egress(
        url=target_url,
        headers=custom_headers,
        credential_family="nous",
        expected_target_family="nous",
    )
    _annotate_request_scope_for_adapted_access_log(request, httpx.URL(target_url))
    rollup_kwargs = _build_adapted_route_rollup_kwargs(litellm_metadata)
    _emit_adapted_route_access_log(
        request=request,
        target_url=target_url,
        request_body=request_body,
        rollup_kwargs=rollup_kwargs,
        adapter_label="Nous",
        provider_bound_body=completion_kwargs,
    )
    completion_call_kwargs = {
        **completion_kwargs,
        "api_key": api_key,
        "api_base": "https://inference-api.nousresearch.com/v1",
        "litellm_metadata": litellm_metadata,
    }
    _watermark_metadata = litellm_metadata if isinstance(litellm_metadata, dict) else {}
    _watermark_egress = apply_request_watermark_egress(
        body=completion_call_kwargs,
        intake=getattr(getattr(request, "state", None), "watermark_intake", None),
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions", target_url),
        direction="request",
        metadata=_watermark_metadata,
        litellm_metadata=_watermark_metadata,
    )
    if isinstance(getattr(_watermark_egress, "body", None), dict):
        completion_call_kwargs = _watermark_egress.body
    # Empty logging headers are not the trust source. The reduced context is.
    _validation_metadata_seen: set[int] = set()
    for _validation_metadata in (
        completion_call_kwargs.get("litellm_metadata"),
        completion_call_kwargs.get("metadata"),
    ):
        if (
            isinstance(_validation_metadata, dict)
            and id(_validation_metadata) not in _validation_metadata_seen
        ):
            _validation_metadata_seen.add(id(_validation_metadata))
            stamp_pc16_server_validation_marker(
                _validation_metadata,
                getattr(request, "headers", None),
                request=request,
            )
    if not _validation_metadata_seen:
        stamp_pc16_server_validation_marker(
            {},
            getattr(request, "headers", None),
            request=request,
        )
    _proxy_server_request = {"headers": {}, "body": request_body}
    place_pc16_reduced_server_context(_proxy_server_request, request)
    completion_call_kwargs["proxy_server_request"] = _proxy_server_request
    for _header_field in ("headers", "extra_headers"):
        _egress_headers = completion_call_kwargs.get(_header_field)
        if not isinstance(_egress_headers, dict):
            continue
        for _header_name in list(_egress_headers):
            if (
                isinstance(_header_name, str)
                and _header_name.lower() == "x-aawm-cache-validation"
            ):
                _egress_headers.pop(_header_name, None)
    try:
        completion_response = await litellm.acompletion(**completion_call_kwargs)
    except Exception as exc:
        status_code = int(getattr(exc, "status_code", 0) or 0)
        if status_code == 0:
            response = getattr(exc, "response", None)
            status_code = int(getattr(response, "status_code", 0) or 0)
        raw = str(getattr(exc, "detail", "") or exc)
        if api_key:
            raw = raw.replace(api_key, "[REDACTED]")
        detail = sanitize_credential_error_message(raw)
        if status_code == 0:
            raise type(exc)(detail) from None
        setattr(exc, "status_code", status_code)
        setattr(exc, "detail", detail)
        if hasattr(exc, "args"):
            try:
                exc.args = (detail, *exc.args[1:])
            except Exception:
                pass
        raise
    response: Response
    if client_requested_stream:
        response = StreamingResponse(
            _responses_sse_from_iterator(
                LiteLLMCompletionStreamingIterator(
                    model=adapter_model,
                    litellm_custom_stream_wrapper=completion_response,
                    request_input=request_input,
                    responses_api_request=responses_api_request,
                    custom_llm_provider="nous",
                    litellm_metadata=litellm_metadata,
                ),
                request_body=canonical_request_body,
            ),
            media_type="text/event-stream",
        )
    else:
        if isinstance(completion_response, dict):
            from litellm.types.utils import ModelResponse

            completion_response = ModelResponse(**completion_response)
        responses_api_response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            chat_completion_response=completion_response,
            request_input=request_input,
            responses_api_request=responses_api_request,
        )
        try:
            responses_api_response.object = "response"
        except Exception:
            pass
        serialized = _serialize_nous_response(responses_api_response)
        try:
            response_body = _json.loads(serialized)
        except (TypeError, ValueError, NameError):
            response_body = None
        if not isinstance(response_body, dict):
            try:
                response_body = _json.loads(serialized)
            except (TypeError, ValueError):
                response_body = {
                    "id": getattr(completion_response, "id", "resp_nous")
                }
        response_body["object"] = "response"
        restore_custom = globals().get(
            "_restore_adapted_custom_tool_calls_in_response_body"
        )
        if callable(restore_custom):
            restored_body, restored_custom_count, _custom_tool_adapter_error = (
                restore_custom(
                    response_body,
                    request_body=canonical_request_body,
                    adapter_model=canonical_request_body.get(
                        "model", adapter_model
                    ),
                )
            )
            if restored_custom_count:
                response_body = restored_body
        restore_namespace = globals().get(
            "_restore_adapted_namespace_tool_calls_in_response_body"
        )
        if callable(restore_namespace):
            restored_body, restored_namespace_count = restore_namespace(
                response_body,
                request_body=canonical_request_body,
                adapter_model=canonical_request_body.get(
                    "model", adapter_model
                ),
            )
            if restored_namespace_count:
                response_body = restored_body
        response = _build_responses_response_from_adapter_response(
            response_body,
            request_body=(
                canonical_request_body
                if isinstance(canonical_request_body, dict)
                else (
                    {"litellm_metadata": litellm_metadata}
                    if isinstance(litellm_metadata, dict)
                    else None
                )
            ),
        )

    intake_context_builder = globals().get(
        "_build_malformed_tool_call_intake_context"
    )
    intake_context = (
        intake_context_builder(
            request,
            canonical_request_body,
            adapter="codex_nous_chat_completions_adapter",
            upstream_url=target_url,
            provider="nous",
        )
        if callable(intake_context_builder)
        else None
    )
    if isinstance(response, StreamingResponse):
        bind_timeout = globals().get(
            "_bind_responses_stream_timeout_terminalizer"
        )
        if callable(bind_timeout):
            response = bind_timeout(
                response,
                adapter_model=adapter_model,
                adapter_label="Nous",
                provider="nous",
                intake_context=intake_context,
                rollup_kwargs=rollup_kwargs,
            )
    validate_response = globals().get(
        "_validate_codex_auto_agent_responses_payload"
    )
    validated_response = (
        await validate_response(
            response,
            adapter_model=canonical_request_body.get("model", adapter_model),
            adapter="codex_nous_chat_completions_adapter",
            adapter_label="Nous",
            intake_context=intake_context,
            request_body=canonical_request_body,
        )
        if callable(validate_response)
        else response
    )
    if isinstance(validated_response, StreamingResponse):
        bind_wire = globals().get("_bind_responses_wire_stream")
        if callable(bind_wire):
            validated_response = bind_wire(
                validated_response,
                request=request,
                adapter_model=adapter_model,
            )
        record_stream = globals().get(
            "_record_adapted_completed_route_rollup_after_stream"
        )
        if callable(record_stream):
            return record_stream(
                validated_response,
                rollup_kwargs,
                adapter_label="Nous",
            )
        return validated_response
    record_turn = globals().get("_record_adapted_completed_route_rollup_turn")
    if callable(record_turn):
        record_turn(
            rollup_kwargs,
            adapter_label="Nous",
        )
    return validated_response


async def _perform_codex_auto_agent_openrouter_completion_request(  # noqa: PLR0915
    *,
    request: Request,
    adapter_model: str,
    request_body: dict[str, Any],
    use_alias_candidate_probe: bool = False,
) -> Response:
    from litellm.proxy.pass_through_endpoints.providers.openrouter.runtime import (
        _require_openrouter_api_key,
        _require_openrouter_target_base,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    openrouter_api_key = _require_openrouter_api_key(_get_openrouter_api_key())

    if isinstance(request_body, dict):
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_body import (
            sanitize_wire_envelope,
        )

        sanitized_request_body, _ = sanitize_wire_envelope(
            request_body,
            preserve_top_level_keys=("litellm_metadata",),
        )
        if sanitized_request_body is not request_body and isinstance(
            sanitized_request_body, dict
        ):
            request_body.clear()
            request_body.update(sanitized_request_body)
    requested_model = request_body.get("model")
    upstream_adapter_model = _get_openrouter_completion_adapter_upstream_model(adapter_model) or adapter_model
    route_family = "codex_openrouter_completion_adapter"
    request_body = _merge_litellm_metadata(
        _add_route_family_logging_metadata(request_body, route_family),
        tags_to_add=[
            "codex-openrouter-completion-adapter",
            f"codex-adapter-model:{adapter_model}",
            "codex-adapter-target:openrouter:/v1/chat/completions",
        ],
        extra_fields={
            "codex_adapter_model": adapter_model,
            "codex_adapter_original_model": requested_model,
            "codex_adapter_target_endpoint": "openrouter:/v1/chat/completions",
            "codex_adapter_input_shape": "openai_responses",
            "codex_adapter_output_shape": "openai_responses",
            "langfuse_spans": [
                _build_langfuse_span_descriptor(
                    name="codex.openrouter_completion_adapter",
                    metadata={
                        "requested_model": requested_model,
                        "adapter_model": adapter_model,
                        "stream": bool(request_body.get("stream")),
                    },
                )
            ],
        },
    )
    # Restore dispatchable tool identities before the chat-completion
    # transformation. Match the Cohere/Kimi/Alibaba Responses prep order:
    # adapt custom tools, flatten namespace tools, apply description
    # patches, drop unsupported hosted tools and input items, then clean
    # incompatible tool_choice. Upstream chat-completions (including
    # OpenRouter -> Cohere) accept only function tools.
    # Retain the canonical (namespaced) body for response validation so
    # tool_call_restore can reconstruct the original namespace map.
    canonical_request_body = request_body
    (
        request_body,
        _adapted_custom_tools,
    ) = _adapt_codex_custom_tools_to_functions_from_request_body(request_body)
    (
        request_body,
        _adapted_namespace_tools,
    ) = _adapt_codex_namespace_tools_to_functions_from_request_body(request_body)
    (
        request_body,
        _tool_description_patch_events,
    ) = _apply_codex_tool_description_patches_to_request_body(request_body)
    (
        request_body,
        _unsupported_hosted_tools,
    ) = _drop_unsupported_codex_hosted_tools_from_request_body(request_body)
    (
        request_body,
        _unsupported_input_items,
    ) = _drop_unsupported_codex_input_items_from_request_body(request_body)
    (
        request_body,
        _removed_tool_choice,
    ) = _drop_tool_choice_without_tools_from_request_body(request_body)
    request_input = request_body.get("input") or ""
    responses_api_request = cast(
        ResponsesAPIOptionalRequestParams,
        {key: value for key, value in request_body.items() if key not in {"input", "model", "litellm_metadata"}},
    )
    litellm_metadata = dict(request_body.get("litellm_metadata") or {})
    completion_kwargs = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=upstream_adapter_model,
        input=request_input,
        responses_api_request=responses_api_request,
        custom_llm_provider=litellm.LlmProviders.OPENROUTER.value,
        stream=bool(request_body.get("stream")),
        metadata=litellm_metadata,
    )
    completion_kwargs["metadata"] = litellm_metadata
    (
        request_body,
        completion_kwargs,
        litellm_metadata,
    ) = _apply_openrouter_completion_message_sanitization(
        request_body=request_body,
        completion_kwargs=completion_kwargs,
        litellm_metadata=litellm_metadata,
        span_name="codex_openrouter.chat_message_shape_sanitized",
        tag="openrouter-chat-message-shape-sanitized",
    )

    target_base_url = _require_openrouter_target_base(_get_openrouter_target_base())
    target_url = f"{target_base_url.rstrip('/')}/v1/chat/completions"
    validation_headers = {
        **_build_openrouter_default_headers(),
        "Authorization": f"Bearer {openrouter_api_key}",
    }
    HttpPassThroughEndpointHelpers.validate_outgoing_egress(
        url=target_url,
        headers=validation_headers,
        credential_family="openrouter",
        expected_target_family="openrouter",
    )
    _annotate_request_scope_for_adapted_access_log(request, httpx.URL(target_url))
    rollup_kwargs = _build_adapted_route_rollup_kwargs(litellm_metadata)
    # D1-521: pass the exact final translated/clamped completion kwargs as
    # provider_bound_body while retaining request_body for model label.
    _emit_adapted_route_access_log(
        request=request,
        target_url=target_url,
        request_body=request_body,
        rollup_kwargs=rollup_kwargs,
        adapter_label="OpenRouter chat-completions",
        provider_bound_body=completion_kwargs,
    )
    _watermark_intake = None
    try:
        _watermark_intake = getattr(getattr(request, "state", None), "watermark_intake", None)
    except Exception:
        _watermark_intake = None
    _watermark_metadata = litellm_metadata if isinstance(litellm_metadata, dict) else {}
    _watermark_egress = apply_request_watermark_egress(
        body=completion_kwargs,
        intake=_watermark_intake,
        config=_get_runtime_text_watermark_config(),
        endpoint=_watermark_endpoint_from_path("chat/completions", target_url),
        direction="request",
        metadata=_watermark_metadata,
        litellm_metadata=_watermark_metadata,
    )
    if isinstance(getattr(_watermark_egress, "body", None), dict):
        completion_kwargs = _watermark_egress.body

    completion_response = await _perform_openrouter_completion_adapter_operation(
        adapter_model=upstream_adapter_model,
        operation=lambda: litellm.acompletion(
            **completion_kwargs,
            api_key=openrouter_api_key,
            api_base=f"{target_base_url.rstrip('/')}/v1",
            headers=_build_openrouter_default_headers(),
            litellm_metadata=litellm_metadata,
            proxy_server_request=_completion_adapter_proxy_server_request(
                request=request,
                body=request_body,
                litellm_metadata=litellm_metadata,
                headers=getattr(request, "headers", None),
            ),
            shared_session=_get_proxy_shared_aiohttp_session(),
        ),
        log_warnings=not use_alias_candidate_probe,
        use_alias_candidate_probe=use_alias_candidate_probe,
    )
    intake_context = _build_malformed_tool_call_intake_context(
        request,
        request_body,
        adapter="codex_auto_agent_openrouter_completion_adapter",
        upstream_url=target_url,
        provider="openrouter",
    )
    if bool(request_body.get("stream")):
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        stream_response = StreamingResponse(
            _responses_sse_from_iterator(
                LiteLLMCompletionStreamingIterator(
                    model=upstream_adapter_model,
                    litellm_custom_stream_wrapper=completion_response,
                    request_input=request_input,
                    responses_api_request=responses_api_request,
                    custom_llm_provider=litellm.LlmProviders.OPENROUTER.value,
                    litellm_metadata=litellm_metadata,
                ),
            ),
            media_type="text/event-stream",
        )
        stream_response = _bind_responses_stream_timeout_terminalizer(
            stream_response,
            adapter_model=adapter_model,
            adapter_label="OpenRouter chat-completions",
            provider="openrouter",
            intake_context=intake_context,
            rollup_kwargs=rollup_kwargs,
        )
        validated_response = await _validate_codex_auto_agent_responses_payload(
            stream_response,
            adapter_model=adapter_model,
            adapter="codex_auto_agent_openrouter_completion_adapter",
            adapter_label="OpenRouter chat-completions",
            intake_context=intake_context,
            codex_request=request,
            request_body=canonical_request_body,
        )
        if isinstance(validated_response, StreamingResponse):
            validated_response = _bind_responses_wire_stream(
                validated_response, request=request, adapter_model=adapter_model
            )
            return _record_adapted_completed_route_rollup_after_stream(
                validated_response,
                rollup_kwargs,
                adapter_label="OpenRouter chat-completions",
            )
        _record_adapted_completed_route_rollup_turn(
            rollup_kwargs,
            adapter_label="OpenRouter chat-completions",
        )
        return validated_response

    responses_api_response = (
        LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            chat_completion_response=completion_response,
            request_input=request_input,
            responses_api_request=responses_api_request,
        )
    )
    response_body = json.loads(_serialize_responses_adapter_response(responses_api_response))
    if _is_codex_auto_agent_empty_success_responses_body(response_body):
        _raise_codex_auto_agent_empty_success_response(
            response_body=response_body,
            adapter_model=adapter_model,
            adapter="codex_auto_agent_openrouter_completion_adapter",
            adapter_label="OpenRouter chat-completions",
        )
    built_response = _build_responses_response_from_adapter_response(
        responses_api_response,
        request_body=(
            canonical_request_body
            if isinstance(canonical_request_body, dict)
            else request_body if isinstance(request_body, dict) else None
        ),
    )
    validated_response = await _validate_codex_auto_agent_responses_payload(
        built_response,
        adapter_model=adapter_model,
        adapter="codex_auto_agent_openrouter_completion_adapter",
        adapter_label="OpenRouter chat-completions",
        intake_context=intake_context,
        codex_request=request,
        request_body=canonical_request_body,
    )
    _record_adapted_completed_route_rollup_turn(
        rollup_kwargs,
        adapter_label="OpenRouter chat-completions",
    )
    return validated_response
