"""Codex V2 collaboration dispatch normalization for LiteLLM egress.

Codex V2 advertises collaboration ``message`` arguments as encrypted even
though the value is ordinary task text. LiteLLM removes that annotation only
from recognized V2 collaboration schemas and requires an explicit, versioned
plaintext frame in the string argument. Assignments which cannot be proven
readable fail closed before provider egress.

This module owns neither encrypted reasoning nor encrypted function-output
state. Tool-schema handling is deliberately limited to the advertised
``tools``/``functions`` definitions; arbitrary nested request data is never
rewritten.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping, MutableSequence, Optional

from fastapi import HTTPException

from litellm.responses.function_name_sanitization import (
    ResponsesFunctionIdentity,
)


COLLABORATION_MESSAGE_PROPERTY = "message"
COLLABORATION_FRAME_VERSION = 1
COLLABORATION_TEXT_ENCODING = "text"
ASSIGNMENT_UNREADABLE_ERROR_CODE = "aawm_codex_assignment_unreadable"
SEND_MESSAGE_NORMALIZATION_FAILURE_PHASE = (
    "codex_collaboration_send_message_normalization"
)
CODEX_COLLABORATION_TOOL_IDENTITIES_STATE_FIELD = (
    "_aawm_codex_collaboration_tool_identities"
)
CODEX_CAPTURE_EVIDENCE_STATE_FIELD = (
    "_aawm_cfg072_verified_capture"
)
CFG072_REJECT_MARKER = "__cfg072_reject_requires_exact_cfg047_text_frame"
CFG072_SEND_MESSAGE_OUTPUT_REJECTED_CODE = (
    "aawm_cfg072_send_message_output_rejected"
)

_MAX_FRAME_CHARS = 4 * 1024 * 1024
_COLLABORATION_NAMESPACES = frozenset(
    {
        "collaboration",
        "functions.collaboration",
    }
)
# Closed collaboration exchanges a stock fork inherits from its parent. Each
# is readable history once its output has arrived; only the terminal
# ``spawn_agent`` pair (the child's own, still unfinished) is special-cased.
_STOCK_FORK_PORTABLE_COLLABORATION_CALLS = frozenset(
    {
        "spawn_agent",
        "wait_agent",
        "wait",
        "send_message",
        "followup_task",
        "close_agent",
        "list_agents",
        "interrupt_agent",
        "resume_agent",
        "shutdown_agent",
    }
)
# A stock client exposes its hosted JavaScript REPL as the ``js`` function
# tool in the ``mcp__cua_repl`` namespace. A closed exchange is plain
# readable text history in the same way a completed ``exec`` exchange is.
_STOCK_FORK_PORTABLE_JS_NAMESPACE = "mcp__cua_repl"
_STOCK_FORK_PORTABLE_JS_TOOL_NAME = "js"
# A stock client yields a long-running ``exec`` by closing its output with
# a plain string that names the background cell, then polls it with the
# unnamespaced native ``wait`` function. Both are closed readable history.
_STOCK_FORK_YIELDED_EXEC_OUTPUT_PATTERN = re.compile(
    r"\AScript running with cell ID (?:[A-Za-z0-9_]+:\d+|\d+)\n"
    r"Wall time \d+(?:\.\d+)? seconds\n"
    r"Output:\n\Z"
)
_STOCK_FORK_WAIT_ALLOWED_ARGUMENT_KEYS = frozenset(
    {"cell_id", "max_tokens", "terminate", "yield_time_ms"}
)
_STOCK_FORK_WAIT_CELL_ID_PATTERN = re.compile(r"\A(?:[A-Za-z0-9_]+:\d+|\d+)\Z")
_STOCK_FORK_INLINE_PNG_URL_PREFIX = "data:image/png;base64,"
_STOCK_FORK_BASE64_CHARACTER_PATTERN = re.compile(r"[A-Za-z0-9+/]*={0,2}")
_STOCK_FORK_PNG_SIGNATURE_BASE64 = "iVBORw0KGgo"
_V1_NAMESPACES = frozenset(
    {
        "multi_agent_v1",
        "functions.multi_agent_v1",
    }
)
COLLABORATION_TOOL_NAMES = frozenset(
    {
        "spawn_agent",
        "followup_task",
        "send_message",
    }
)
_QUALIFIED_COLLABORATION_TOOL_NAMES = frozenset(
    f"{namespace}.{name}"
    for namespace in _COLLABORATION_NAMESPACES
    for name in COLLABORATION_TOOL_NAMES
)
_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "$ref",
        "$dynamicRef",
        "allOf",
        "anyOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
    }
)
_MESSAGE_FRAME_INSTRUCTION = (
    'The message argument must be a plaintext JSON frame of the form '
    '{"cfg047":1,"encoding":"text","text":"<the exact assignment text>"}. '
    "Do not encrypt this argument."
)
_CODEX_ENVELOPE_PATTERN = re.compile(
    r"\AMessage Type: (NEW_TASK|MESSAGE|FINAL_ANSWER)\n"
    r"Task name: ([^\n]+)\n"
    r"Sender: ([^\n]+)\n"
    r"Payload:\n"
)
_FRAME_PREFIX_PATTERN = re.compile(r'\A\{\s*"cfg047"\s*:')
_OPAQUE_PREFIXES = (
    "aawm_erp:",
    "litellm_enc:",
)


class CodexCollaborationDispatchError(ValueError):
    """A collaboration assignment or schema is not safely readable."""

    def __init__(self, reason: str):
        super().__init__(f"unsupported Codex collaboration assignment: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class _CodexVerifiedCaptureEvidence:
    sender_message: str
    sender_message_sha256: str
    sender_session_id: str
    sender_call_id: str
    sender_agent_path: str
    target: str
    receiver_session_id: str
    receiver_item_id: str
    author: str
    recipient: str
    header_task_name: str
    capture_name: str


class _NormalizedCodexAgentMessage(dict[str, Any]):
    """Python-only marker for an already materialized collaboration payload."""


@dataclass(frozen=True)
class CodexCollaborationToolAlias:
    """A validated client identity and its native OpenAI wire alias."""

    original: ResponsesFunctionIdentity
    upstream_name: str


def bind_codex_collaboration_tool_identities(
    request: Any,
    identities: MutableSequence[ResponsesFunctionIdentity]
    | tuple[ResponsesFunctionIdentity, ...],
) -> None:
    """Keep validated collaboration identities beside, never inside, the body."""
    if not identities:
        return
    state = getattr(request, "state", None)
    if state is None:
        return
    existing = getattr(
        state,
        CODEX_COLLABORATION_TOOL_IDENTITIES_STATE_FIELD,
        (),
    )
    if not isinstance(existing, tuple):
        existing = ()
    merged = tuple(dict.fromkeys((*existing, *identities)))
    try:
        setattr(
            state,
            CODEX_COLLABORATION_TOOL_IDENTITIES_STATE_FIELD,
            merged,
        )
    except Exception:
        return


def get_bound_codex_collaboration_tool_identities(
    request: Any,
) -> tuple[ResponsesFunctionIdentity, ...]:
    """Return request-local validated identities without exposing body state."""
    state = getattr(request, "state", None)
    identities = getattr(
        state,
        CODEX_COLLABORATION_TOOL_IDENTITIES_STATE_FIELD,
        (),
    )
    if not isinstance(identities, tuple):
        return ()
    return tuple(
        identity
        for identity in identities
        if isinstance(identity, ResponsesFunctionIdentity)
    )


def _codex_alias_token(value: Optional[str], *, fallback: str) -> str:
    if value is None:
        return fallback
    token = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")
    return token or fallback


def build_codex_collaboration_wire_aliases(
    identities: tuple[ResponsesFunctionIdentity, ...]
    | list[ResponsesFunctionIdentity],
    *,
    reserved_names: Optional[set[str] | frozenset[str]] = None,
) -> tuple[CodexCollaborationToolAlias, ...]:
    """Build stable, nonreserved aliases for validated V2 tool identities."""
    aliases: list[CodexCollaborationToolAlias] = []
    used_upstream_names: set[str] = set()
    reserved_names = reserved_names or frozenset()
    for identity in sorted(
        set(identities),
        key=lambda value: (value.namespace or "", value.name),
    ):
        namespace_token = _codex_alias_token(
            identity.namespace,
            fallback="default",
        )
        name_token = _codex_alias_token(identity.name, fallback="tool")
        candidate = f"aawm_cfg047_v1_{namespace_token}_{name_token}"
        if len(candidate) > 64:
            digest = hashlib.sha256(
                f"{identity.namespace or ''}\0{identity.name}".encode("utf-8")
            ).hexdigest()[:16]
            candidate = f"aawm_cfg047_v1_{digest}"
        if candidate in used_upstream_names or candidate in reserved_names:
            raise_codex_assignment_unreadable(
                reason="collaboration_tool_alias_collision"
            )
        used_upstream_names.add(candidate)
        aliases.append(
            CodexCollaborationToolAlias(
                original=identity,
                upstream_name=candidate,
            )
        )
    return tuple(aliases)


def collect_codex_collaboration_advertised_tool_names(
    body: Mapping[str, Any],
) -> frozenset[str]:
    """Return function names advertised by the request's tool definitions."""
    names: set[str] = set()

    def visit(tool: Any, *, allow_legacy_function: bool) -> None:
        if not isinstance(tool, dict):
            return
        if tool.get("type") == "namespace":
            children = tool.get("tools")
            if isinstance(children, list):
                for child in children:
                    visit(child, allow_legacy_function=False)
            return
        tool_type = tool.get("type")
        if tool_type is not None and tool_type != "function":
            return
        function = tool.get("function")
        name = (
            function.get("name")
            if isinstance(function, dict)
            else tool.get("name")
        )
        if isinstance(name, str):
            names.add(name)
        elif allow_legacy_function:
            legacy_name = tool.get("name")
            if isinstance(legacy_name, str):
                names.add(legacy_name)

    for key in ("tools", "functions"):
        definitions = body.get(key)
        if not isinstance(definitions, list):
            continue
        allow_legacy_function = key == "functions"
        for tool in definitions:
            visit(tool, allow_legacy_function=allow_legacy_function)
    return frozenset(names)


def raise_codex_assignment_unreadable(
    *,
    reason: str,
    failure_phase: str = "codex_collaboration_dispatch_preflight",
) -> None:
    """Fail before provider egress with a regenerate-required contract."""
    raise HTTPException(
        status_code=409,
        detail={
            "error": {
                "message": (
                    "The Codex collaboration assignment cannot be read by the "
                    "selected route. Regenerate the agent assignment."
                ),
                "type": "invalid_request_error",
                "code": ASSIGNMENT_UNREADABLE_ERROR_CODE,
                "reason": reason,
            },
            "reason": reason,
            "attempted_provider_call": False,
            "failure_phase": failure_phase,
            "non_resumable": True,
            "regenerate_assignment_required": True,
        },
    )


def is_codex_collaboration_send_message_identity(
    identity: Any,
) -> bool:
    """Return whether an identity is the validated V2 send-message tool."""
    return (
        isinstance(identity, ResponsesFunctionIdentity)
        and identity.name == "send_message"
        and identity.namespace in _COLLABORATION_NAMESPACES
    )


def canonicalize_codex_send_message_argument(value: Any) -> str:
    """Wrap readable generated text in the strict CFG-047 message frame.

    A strict frame is returned unchanged. Plain readable text is preserved
    exactly inside a newly allocated frame. Frame-looking values other than a
    strict frame are rejected rather than guessed at; this deliberately covers
    four-key near-frames until their recipient semantics are verified.
    """
    if not isinstance(value, str) or not value:
        raise CodexCollaborationDispatchError("invalid_envelope")
    if _is_opaque_representation(value):
        raise CodexCollaborationDispatchError("opaque")
    if _FRAME_PREFIX_PATTERN.match(value):
        # A strict frame is already canonical; validate and preserve its exact
        # serialized bytes instead of re-encoding it.
        parse_codex_collaboration_text_frame(value)
        return value
    canonical = json.dumps(
        {
            "cfg047": COLLABORATION_FRAME_VERSION,
            "encoding": COLLABORATION_TEXT_ENCODING,
            "text": value,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if len(canonical) > _MAX_FRAME_CHARS:
        raise CodexCollaborationDispatchError("invalid_envelope")
    if parse_codex_collaboration_text_frame(canonical) != value:
        raise CodexCollaborationDispatchError("invalid_envelope")
    return canonical


def _decode_complete_json(value: str) -> tuple[Any, int]:
    try:
        decoded, remainder = json.JSONDecoder(
            object_pairs_hook=_duplicate_rejecting_object,
        ).raw_decode(value)
    except CodexCollaborationDispatchError:
        raise
    except (RecursionError, TypeError, ValueError):
        raise CodexCollaborationDispatchError("unknown_representation") from None
    return decoded, remainder


def gate_generated_codex_send_message_call_arguments(
    value: Any,
    upstream_names: Any,
) -> Any:
    """Gate generated response send-message calls without changing history."""
    if not isinstance(upstream_names, (set, frozenset)) or not upstream_names:
        return value
    if not isinstance(value, list):
        return value
    result: list[Any] = []
    changed = False
    for item in value:
        if (
            not isinstance(item, dict)
            or item.get("type") != "function_call"
            or item.get("name") not in upstream_names
        ):
            result.append(item)
            continue
        try:
            arguments = canonicalize_generated_codex_send_message_call_arguments(
                item.get("arguments")
            )
        except CodexCollaborationDispatchError as exc:
            raise_codex_send_message_output_rejected(exc.reason)
        if arguments == item.get("arguments"):
            result.append(item)
            continue
        updated_item = dict(item)
        updated_item["arguments"] = arguments
        result.append(updated_item)
        changed = True
    return result if changed else value


def _duplicate_rejecting_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CodexCollaborationDispatchError("invalid_envelope")
        result[key] = value
    return result


def parse_codex_collaboration_text_frame(value: Any) -> str:
    """Return exact assignment text from a CFG-047 frame or fail closed."""
    if not isinstance(value, str) or not value or len(value) > _MAX_FRAME_CHARS:
        raise CodexCollaborationDispatchError("invalid_envelope")

    try:
        decoded, remainder = json.JSONDecoder(
            object_pairs_hook=_duplicate_rejecting_object,
        ).raw_decode(value)
    except CodexCollaborationDispatchError:
        raise
    except (RecursionError, TypeError, ValueError):
        raise CodexCollaborationDispatchError("unknown_representation") from None

    if remainder != len(value):
        raise CodexCollaborationDispatchError("invalid_envelope")
    if not isinstance(decoded, dict) or set(decoded) != {
        "cfg047",
        "encoding",
        "text",
    }:
        raise CodexCollaborationDispatchError("unknown_representation")
    frame_version = decoded.get("cfg047")
    if (
        not isinstance(frame_version, int)
        or isinstance(frame_version, bool)
        or frame_version != COLLABORATION_FRAME_VERSION
    ):
        raise CodexCollaborationDispatchError("unknown_representation")
    if decoded.get("encoding") != COLLABORATION_TEXT_ENCODING:
        raise CodexCollaborationDispatchError("unknown_representation")
    text = decoded.get("text")
    if not isinstance(text, str) or not text:
        raise CodexCollaborationDispatchError("invalid_envelope")
    if _is_opaque_representation(text):
        raise CodexCollaborationDispatchError("opaque")
    return text


def _parse_codex_collaboration_payload(value: Any) -> str:
    """Validate visible task text; encrypted slots require a complete frame."""
    if not isinstance(value, str) or not value or len(value) > _MAX_FRAME_CHARS:
        raise CodexCollaborationDispatchError("invalid_envelope")
    if _is_opaque_representation(value):
        raise CodexCollaborationDispatchError("opaque")
    if _FRAME_PREFIX_PATTERN.match(value):
        return parse_codex_collaboration_text_frame(value)
    return value


def _is_opaque_representation(value: str) -> bool:
    stripped = value.strip()
    return any(stripped.startswith(prefix) for prefix in _OPAQUE_PREFIXES) or (
        len(stripped) >= 64
        and stripped.startswith("gAAAA")
        and re.fullmatch(r"[A-Za-z0-9_=-]+", stripped) is not None
    )


def _is_provider_owned_opaque_representation(value: Any) -> bool:
    """Recognize opaque Codex ciphertext that the selected native route owns."""
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if any(stripped.startswith(prefix) for prefix in _OPAQUE_PREFIXES):
        # AAWM or affinity routing may retain native ciphertext behind a
        # provenance wrapper. The wrapper and ciphertext are one opaque value
        # for the native Codex route and must remain byte-for-byte intact.
        return ";" in stripped
    return (
        len(stripped) >= 64
        and stripped.startswith("gAAAA")
        and re.fullmatch(r"[A-Za-z0-9_=-]+", stripped) is not None
    )


def _schema_has_unsupported_composition(schema: Mapping[str, Any]) -> bool:
    return any(key in schema for key in _UNSUPPORTED_SCHEMA_KEYS)


def _schema_properties(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        raise CodexCollaborationDispatchError("unsupported_collaboration_message_schema")
    if _schema_has_unsupported_composition(parameters):
        raise CodexCollaborationDispatchError("unsupported_collaboration_message_schema")
    if parameters.get("type") != "object":
        raise CodexCollaborationDispatchError("unsupported_collaboration_message_schema")
    properties = parameters.get("properties")
    if not isinstance(properties, dict):
        raise CodexCollaborationDispatchError("unsupported_collaboration_message_schema")
    return properties


def _is_required(parameters: Mapping[str, Any], name: str) -> bool:
    required = parameters.get("required")
    return isinstance(required, list) and name in required


def _is_string_schema(schema: Any) -> bool:
    return (
        isinstance(schema, dict)
        and not _schema_has_unsupported_composition(schema)
        and schema.get("type") == "string"
    )


def _message_schema(
    parameters: Any,
    *,
    tool_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    properties = _schema_properties(parameters)
    message_schema = properties.get(COLLABORATION_MESSAGE_PROPERTY)
    if not _is_string_schema(message_schema):
        raise CodexCollaborationDispatchError(
            "unsupported_collaboration_message_schema"
        )
    if (
        "encrypted" in message_schema
        and not isinstance(message_schema["encrypted"], bool)
    ):
        raise CodexCollaborationDispatchError(
            "unsupported_collaboration_message_schema"
        )

    if tool_name == "spawn_agent":
        # V1 has ``items``/``fork_context`` and no required ``task_name``.
        # V2 requires both ``task_name`` and ``message`` and uses
        # ``fork_turns`` instead of the V1 context switch.
        task_schema = properties.get("task_name")
        if (
            not _is_string_schema(task_schema)
            or "items" in properties
            or "fork_context" in properties
            or not _is_required(parameters, "task_name")
            or not _is_required(parameters, COLLABORATION_MESSAGE_PROPERTY)
        ):
            raise CodexCollaborationDispatchError(
                "unsupported_collaboration_message_schema"
            )
    else:
        target_schema = properties.get("target")
        if (
            not _is_string_schema(target_schema)
            or not _is_required(parameters, "target")
            or not _is_required(parameters, COLLABORATION_MESSAGE_PROPERTY)
        ):
            raise CodexCollaborationDispatchError(
                "unsupported_collaboration_message_schema"
            )
    return properties, message_schema


def _append_frame_instruction(description: Any) -> str:
    if not isinstance(description, str) or not description:
        return _MESSAGE_FRAME_INSTRUCTION
    if _MESSAGE_FRAME_INSTRUCTION in description:
        return description
    separator = "" if description.endswith((" ", "\n")) else " "
    return f"{description}{separator}{_MESSAGE_FRAME_INSTRUCTION}"


def _normalize_targeted_parameters(
    parameters: Any,
    *,
    tool_name: str,
) -> tuple[dict[str, Any], bool]:
    properties, message_schema = _message_schema(
        parameters,
        tool_name=tool_name,
    )
    description = message_schema.get("description")
    if (
        "encrypted" not in message_schema
        and isinstance(description, str)
        and _MESSAGE_FRAME_INSTRUCTION in description
    ):
        return parameters, False

    normalized_message = dict(message_schema)
    normalized_message.pop("encrypted", None)
    normalized_message["description"] = _append_frame_instruction(
        normalized_message.get("description")
    )
    normalized_properties = dict(properties)
    normalized_properties[COLLABORATION_MESSAGE_PROPERTY] = normalized_message
    normalized_parameters = dict(parameters)
    normalized_parameters["properties"] = normalized_properties
    return normalized_parameters, True


def _function_tool_parts(
    tool: dict[str, Any],
    *,
    allow_legacy_function: bool = False,
) -> Optional[tuple[dict[str, Any], dict[str, Any], str, Any]]:
    if tool.get("type") == "namespace":
        return None
    if tool.get("type") != "function" and not (
        allow_legacy_function and tool.get("type") is None
    ):
        return None
    function = tool.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        if isinstance(name, str):
            return tool, function, name, function.get("parameters")
        return None
    name = tool.get("name")
    if isinstance(name, str):
        return tool, tool, name, tool.get("parameters")
    return None


def _tool_namespace(tool: Mapping[str, Any], function: Mapping[str, Any]) -> Any:
    namespace = tool.get("namespace")
    if namespace is None:
        namespace = function.get("namespace")
    return namespace


def _collaboration_identity_parts(
    name: str,
    *,
    explicit_namespace: Any,
    namespace_context: Optional[str],
) -> tuple[str, Optional[str], Optional[str], Optional[str]]:
    namespace = (
        explicit_namespace
        if explicit_namespace is not None
        else namespace_context
    )
    if namespace is not None:
        return name, namespace if isinstance(namespace, str) else None, None, None
    if "." in name:
        qualified_namespace, qualified_name = name.rsplit(".", 1)
        if qualified_namespace in _COLLABORATION_NAMESPACES:
            return qualified_name, qualified_namespace, name, None
    return name, None, None, None


def _is_v1_spawn_schema(parameters: Any) -> bool:
    if not isinstance(parameters, dict):
        return False
    properties = parameters.get("properties")
    return (
        isinstance(properties, dict)
        and "task_name" not in properties
        and ("items" in properties or "fork_context" in properties)
    )


def _has_encrypted_message_marker(parameters: Any) -> bool:
    if not isinstance(parameters, dict):
        return False
    properties = parameters.get("properties")
    if not isinstance(properties, dict):
        return False
    message_schema = properties.get(COLLABORATION_MESSAGE_PROPERTY)
    return (
        isinstance(message_schema, dict)
        and message_schema.get("encrypted") is True
    )


def _is_canonical_v2_tool_schema(
    parameters: Any,
    *,
    tool_name: str,
) -> bool:
    """Recognize the stock schema and our already prepared plaintext schema."""
    if not _has_encrypted_message_marker(parameters):
        if not isinstance(parameters, dict):
            return False
        properties = parameters.get("properties")
        message = properties.get("message") if isinstance(properties, dict) else None
        if (
            not isinstance(message, dict)
            or "encrypted" in message
            or not isinstance(message.get("description"), str)
            or _MESSAGE_FRAME_INSTRUCTION not in message["description"]
        ):
            return False
    _message_schema(parameters, tool_name=tool_name)
    return True


def _targeted_tool_name(
    *,
    name: str,
    namespace: Any,
    parameters: Any,
    namespace_context: Optional[str] = None,
) -> Optional[str]:
    if namespace is not None and (
        not isinstance(namespace, str)
        or namespace not in _COLLABORATION_NAMESPACES
    ):
        # An explicit non-Codex namespace owns its bare tool names.
        return None
    if namespace_context in _V1_NAMESPACES:
        return None

    if namespace_context in _COLLABORATION_NAMESPACES:
        if name in COLLABORATION_TOOL_NAMES:
            return name
        return None

    if name in _QUALIFIED_COLLABORATION_TOOL_NAMES:
        return name.rsplit(".", 1)[-1]
    if namespace in _COLLABORATION_NAMESPACES and name in COLLABORATION_TOOL_NAMES:
        return name
    if namespace in _V1_NAMESPACES:
        return None
    if name in {"followup_task", "send_message"}:
        return (
            name
            if _is_canonical_v2_tool_schema(parameters, tool_name=name)
            else None
        )
    if name == "spawn_agent":
        if _is_v1_spawn_schema(parameters):
            return None
        return (
            name
            if _is_canonical_v2_tool_schema(parameters, tool_name=name)
            else None
        )
    return None


def _normalize_function_tool(
    tool: dict[str, Any],
    *,
    namespace_context: Optional[str] = None,
    allow_legacy_function: bool = False,
    identity_collector: Optional[
        MutableSequence[ResponsesFunctionIdentity]
    ] = None,
) -> tuple[dict[str, Any], bool]:
    parts = _function_tool_parts(
        tool,
        allow_legacy_function=allow_legacy_function,
    )
    if parts is None:
        return tool, False
    _, function, name, parameters = parts
    explicit_namespaces = [
        namespace
        for namespace in (tool.get("namespace"), function.get("namespace"))
        if namespace is not None
    ]
    if any(
        not isinstance(namespace, str)
        or namespace not in _COLLABORATION_NAMESPACES
        for namespace in explicit_namespaces
    ) or len(set(explicit_namespaces)) > 1:
        # Foreign, V1, malformed, or conflicting namespace evidence is
        # outside this normalizer's ownership.
        return tool, False
    target_name = _targeted_tool_name(
        name=name,
        namespace=_tool_namespace(tool, function),
        parameters=parameters,
        namespace_context=namespace_context,
    )
    if target_name is None:
        return tool, False

    normalized_parameters, changed = _normalize_targeted_parameters(
        parameters,
        tool_name=target_name,
    )
    if identity_collector is not None:
        explicit_namespace = _tool_namespace(tool, function)
        (
            identity_name,
            identity_namespace,
            original_name,
            original_namespace,
        ) = _collaboration_identity_parts(
            name,
            explicit_namespace=explicit_namespace,
            namespace_context=namespace_context,
        )
        identity_collector.append(
            ResponsesFunctionIdentity(
                name=identity_name,
                namespace=identity_namespace,
                original_name=original_name,
                original_namespace=original_namespace,
            )
        )

    # Alias discovery must survive repeated preparation and copied requests;
    # it is not a side effect of removing the encryption annotation.
    if not changed:
        return tool, False

    normalized_tool = dict(tool)
    if function is tool:
        normalized_tool["parameters"] = normalized_parameters
    else:
        normalized_function = dict(function)
        normalized_function["parameters"] = normalized_parameters
        normalized_tool["function"] = normalized_function
    return normalized_tool, True


def _normalize_namespace_tool(
    tool: dict[str, Any],
    *,
    identity_collector: Optional[
        MutableSequence[ResponsesFunctionIdentity]
    ] = None,
) -> tuple[dict[str, Any], bool]:
    namespace = tool.get("name")
    if namespace not in _COLLABORATION_NAMESPACES:
        return tool, False
    children = tool.get("tools")
    if not isinstance(children, list):
        raise CodexCollaborationDispatchError(
            "unsupported_collaboration_message_schema"
        )

    normalized_children = list(children)
    changed = False
    for index, child in enumerate(children):
        if not isinstance(child, dict) or child.get("type") != "function":
            continue
        normalized_child, child_changed = _normalize_function_tool(
            child,
            namespace_context=namespace,
            identity_collector=identity_collector,
        )
        if child_changed:
            normalized_children[index] = normalized_child
            changed = True
    if not changed:
        return tool, False
    normalized_tool = dict(tool)
    normalized_tool["tools"] = normalized_children
    return normalized_tool, True


def _normalize_tool_definition(
    tool: Any,
    *,
    allow_legacy_function: bool = False,
    identity_collector: Optional[
        MutableSequence[ResponsesFunctionIdentity]
    ] = None,
) -> tuple[Any, bool]:
    if not isinstance(tool, dict):
        return tool, False
    if tool.get("type") == "namespace":
        return _normalize_namespace_tool(
            tool,
            identity_collector=identity_collector,
        )
    return _normalize_function_tool(
        tool,
        allow_legacy_function=allow_legacy_function,
        identity_collector=identity_collector,
    )


def _normalize_tool_list(
    tools: Any,
    *,
    allow_legacy_function: bool = False,
    identity_collector: Optional[
        MutableSequence[ResponsesFunctionIdentity]
    ] = None,
) -> tuple[Any, bool]:
    if not isinstance(tools, list):
        return tools, False
    normalized_tools = list(tools)
    changed = False
    for index, tool in enumerate(tools):
        normalized_tool, tool_changed = _normalize_tool_definition(
            tool,
            allow_legacy_function=allow_legacy_function,
            identity_collector=identity_collector,
        )
        if tool_changed:
            normalized_tools[index] = normalized_tool
            changed = True
    return (normalized_tools if changed else tools), changed


def _has_unsupported_hosted_tools(tools: Any) -> bool:
    return any(
        not isinstance(tool, dict) or tool.get("type") != "web_search"
        for tool in tools
    )


def _has_standard_responses_tool_catalog(tools: list[Any]) -> bool:
    if any(
        not isinstance(tool, dict)
        or tool.get("type")
        not in ("function", "namespace", "custom", "tool_search", "web_search")
        for tool in tools
    ):
        return False
    return any(
        isinstance(tool.get("name"), str)
        and (
            (tool.get("type") == "function" and isinstance(tool.get("parameters"), dict))
            or (tool.get("type") == "namespace" and isinstance(tool.get("tools"), list))
        )
        for tool in tools
    )


_CODEX_INCREMENTAL_UPDATE_NOTICE = (
    "This is an incremental tools update. Previously declared tools remain "
    "available for direct calls unless explicitly marked unavailable. If a tool "
    "is redefined here, its latest definition replaces the earlier one."
)
_CODEX_WITHDRAWN_NAMESPACE_HEADER = (
    "The following namespaces are no longer available. Do not call tools "
    "in them unless those tools are declared in a later update:"
)
_CODEX_WITHDRAWN_TOOL_HEADER = (
    "The following tools are no longer available. Do not call them:"
)


def _codex_catalog_notice_text(item: dict[str, Any]) -> Optional[str]:
    content = item.get("content")
    if not isinstance(content, list) or len(content) != 1:
        return None
    part = content[0]
    if not isinstance(part, dict) or part.get("type") != "input_text":
        return None
    notice = part.get("text")
    return notice if isinstance(notice, str) else None


def _codex_catalog_notice_kind_from_text(notice: str) -> Optional[str]:
    """Recognize stock Codex notice copy after kinds metadata is stripped.

    Custom-provider routes call ``clear_content_item_kinds()`` and leave only
    the developer notice text. Match the stock lead sentence and withdrawal
    headers, not arbitrary developer prose.
    """
    stripped = notice.strip()
    if stripped.startswith(_CODEX_INCREMENTAL_UPDATE_NOTICE):
        return "update"
    for section in stripped.split("\n\n"):
        header = section.splitlines()[0] if section else ""
        if header in (
            _CODEX_WITHDRAWN_NAMESPACE_HEADER,
            _CODEX_WITHDRAWN_TOOL_HEADER,
        ):
            return "withdrawal"
    return None


def _codex_catalog_notice_kind(item: dict[str, Any]) -> Optional[str]:
    if item.get("type") != "message" or item.get("role") != "developer":
        return None
    metadata = item.get("internal_chat_message_metadata_passthrough")
    if isinstance(metadata, dict):
        kinds = metadata.get("content_item_kinds")
        if kinds == ["tools.incremental_update"]:
            return "update"
        if kinds == ["tools.removed_definition"]:
            return "withdrawal"
    notice = _codex_catalog_notice_text(item)
    if notice is None:
        return None
    return _codex_catalog_notice_kind_from_text(notice)


def _codex_tool_key(tool: Any) -> str:
    key = tool.get("name", tool.get("type")) if isinstance(tool, dict) else None
    if not isinstance(key, str) or not key:
        raise CodexCollaborationDispatchError("unsupported_collaboration_message_schema")
    return key


def _apply_codex_tool_withdrawal(
    catalog: dict[str, dict[str, Any]], item: dict[str, Any]
) -> None:
    notice = _codex_catalog_notice_text(item)
    if notice is None:
        return
    # The stock client uses separate sections for whole namespaces and tools.
    # Granular functions.exec definition notices share the metadata kind.
    for section in notice.strip().split("\n\n"):
        if not section:
            continue
        header, *lines = section.splitlines()
        if header == _CODEX_WITHDRAWN_NAMESPACE_HEADER:
            for line in lines:
                if not line.startswith("- "):
                    continue
                key = line[2:]
                if catalog.get(key, {}).get("type") == "namespace":
                    catalog.pop(key)
        elif header == _CODEX_WITHDRAWN_TOOL_HEADER:
            for line in lines:
                if not line.startswith("- "):
                    continue
                key = line[2:]
                namespace, separator, name = key.rpartition(".")
                if not separator:
                    if catalog.get(key, {}).get("type") != "namespace":
                        catalog.pop(key, None)
                    continue
                tool = catalog.get(namespace)
                if tool is not None and tool.get("type") == "namespace":
                    members = [
                        member for member in tool["tools"]
                        if _codex_tool_key(member) != name
                    ]
                    if members:
                        catalog[namespace] = {**tool, "tools": members}
                    else:
                        catalog.pop(namespace)


def _responses_lite_catalog(
    items: list[Any], declaration_indexes: set[int], latest_tools: list[Any]
) -> list[Any]:
    notices = {
        index: kind
        for index, item in enumerate(items)
        if isinstance(item, dict) and (kind := _codex_catalog_notice_kind(item))
    }
    if not notices:
        return latest_tools

    catalog: dict[str, dict[str, Any]] = {}
    incremental = False
    for index, item in enumerate(items):
        if index in declaration_indexes:
            tools = item.get("tools")
            if not isinstance(tools, list):
                raise CodexCollaborationDispatchError("unsupported_collaboration_message_schema")
            if not incremental:
                catalog.clear()
            for tool in tools:
                key = _codex_tool_key(tool)
                previous = catalog.get(key)
                if tool.get("type") == "namespace":
                    members = tool.get("tools")
                    if not isinstance(members, list):
                        raise CodexCollaborationDispatchError("unsupported_collaboration_message_schema")
                    if previous is not None and previous.get("type") == "namespace":
                        merged = {
                            _codex_tool_key(member): member
                            for member in previous["tools"]
                        }
                        merged.update(
                            (_codex_tool_key(member), member) for member in members
                        )
                        tool = {**tool, "tools": list(merged.values())}
                catalog[key] = tool
        elif index in notices:
            # Stock Codex can append built-in deltas and exec restores without
            # a new update notice once it starts emitting incremental history.
            incremental = True
            if notices[index] == "withdrawal":
                _apply_codex_tool_withdrawal(catalog, item)
    return list(catalog.values())


def _normalize_tool_schemas_without_error_mapping(
    body: dict[str, Any],
    *,
    identity_collector: Optional[
        MutableSequence[ResponsesFunctionIdentity]
    ] = None,
) -> dict[str, Any]:
    normalized_body = body
    changed = False
    # Materialize Responses Lite declarations before schema and alias handling.
    input_items = body.get("input")
    if isinstance(input_items, list) and input_items:
        declaration_indexes = [
            index
            for index, item in enumerate(input_items)
            if isinstance(item, dict)
            and item.get("type") == "additional_tools"
            and item.get("role") == "developer"
        ]
        if declaration_indexes:
            declaration_index = declaration_indexes[-1]
            declaration = input_items[declaration_index]
            tools = declaration.get("tools")
            hosted_tools = body.get("tools")
            if not isinstance(tools, list) or not isinstance(
                hosted_tools, (list, type(None))
            ):
                raise CodexCollaborationDispatchError(
                    "unsupported_collaboration_message_schema"
                )
            normalized_body = dict(body)
            declaration_indexes_set = set(declaration_indexes)
            if hosted_tools is not None and _has_unsupported_hosted_tools(hosted_tools):
                # A stock full-history fork can inherit a Lite declaration and
                # send the standard child's active tool catalog at top level.
                if not _has_standard_responses_tool_catalog(hosted_tools):
                    raise CodexCollaborationDispatchError(
                        "unsupported_collaboration_message_schema"
                    )
            else:
                normalized_body["tools"] = (hosted_tools or []) + _responses_lite_catalog(
                    input_items, declaration_indexes_set, tools
                )
            normalized_body["input"] = [
                item
                for index, item in enumerate(input_items)
                if index not in declaration_indexes_set
            ]
            changed = True
    for key in ("tools", "functions"):
        normalized_tools, tools_changed = _normalize_tool_list(
            normalized_body.get(key),
            allow_legacy_function=key == "functions",
            identity_collector=identity_collector,
        )
        if not tools_changed:
            continue
        if not changed:
            normalized_body = dict(body)
            changed = True
        normalized_body[key] = normalized_tools
    return normalized_body


def normalize_codex_collaboration_tool_schemas(
    body: dict[str, Any],
    *,
    identity_collector: Optional[
        MutableSequence[ResponsesFunctionIdentity]
    ] = None,
) -> dict[str, Any]:
    """Normalize only recognized V2 collaboration message schemas."""
    try:
        return _normalize_tool_schemas_without_error_mapping(
            body,
            identity_collector=identity_collector,
        )
    except CodexCollaborationDispatchError as exc:
        raise_codex_assignment_unreadable(reason=exc.reason)
    raise AssertionError("unreachable")


def _parse_collaboration_envelope(text: str) -> Optional[tuple[str, str, str, int]]:
    if not text.startswith("Message Type: "):
        return None
    match = _CODEX_ENVELOPE_PATTERN.match(text)
    if match is None:
        raise CodexCollaborationDispatchError("invalid_envelope")
    return (
        match.group(1),
        match.group(2),
        match.group(3),
        match.end(),
    )


@dataclass(frozen=True)
class PortableStockForkContext:
    """A verified stock fork's classification view and excluded parent state.

    ``body`` is for classification only. ``opaque_reasoning_indexes`` locate
    inherited parent-only reasoning items in the original input list; the
    provider body must drop them because a fresh child has no owner that
    could restore them on any route.
    """

    body: dict[str, Any]
    opaque_reasoning_indexes: tuple[int, ...]
    goal_output_indexes: tuple[int, ...] = ()
    # Exclusive end of the verified inherited prefix in the original input
    # list. ``None`` means the whole input, which is the fresh-fork case.
    prefix_end: int | None = None


def _is_stock_fork_exec_exchange(
    call: Mapping[str, Any],
    output: Mapping[str, Any],
) -> bool:
    """Match one completed stock ``exec`` exchange by call id and order.

    A finished exec returns a list of plain text or inline PNG parts. A
    yielded exec is also completed, but its result is the plain string
    naming the background cell that the native ``wait`` function later polls.
    """
    call_id = call.get("call_id")
    return (
        call.get("type") == "custom_tool_call"
        and call.get("name") == "exec"
        and call.get("status") == "completed"
        and isinstance(call_id, str)
        and bool(call_id)
        and isinstance(call.get("input"), str)
        and isinstance(call.get("id"), str)
        and set(call) - {"type", "id", "call_id", "name", "input", "status"} == set()
        and (
            _is_stock_fork_completed_tool_output(
                output, call_id=call_id, output_type="custom_tool_call_output"
            )
            or _is_stock_fork_yielded_exec_output(output, call_id=call_id)
        )
    )


def _is_stock_fork_yielded_exec_output(
    output: Mapping[str, Any],
    *,
    call_id: str,
) -> bool:
    """Match a yielded ``exec`` result, the stock cell placeholder string."""
    return (
        output.get("type") == "custom_tool_call_output"
        and output.get("call_id") == call_id
        and isinstance(output.get("id"), str)
        and isinstance(output.get("output"), str)
        and _STOCK_FORK_YIELDED_EXEC_OUTPUT_PATTERN.match(output["output"]) is not None
        and set(output) - {"type", "id", "call_id", "output"} == set()
    )


def _is_stock_fork_inline_png_part(part: Mapping[str, Any]) -> bool:
    """Match a closed stock inline PNG part without decoding or copying it."""
    if set(part) != {"type", "image_url", "detail"} or part.get("type") != "input_image":
        return False
    image_url = part.get("image_url")
    prefix_length = len(_STOCK_FORK_INLINE_PNG_URL_PREFIX)
    if (
        not isinstance(image_url, str)
        or not image_url.startswith(_STOCK_FORK_INLINE_PNG_URL_PREFIX)
        or part.get("detail") != "original"
    ):
        return False
    encoded_length = len(image_url) - prefix_length
    return (
        encoded_length > 0
        and encoded_length % 4 == 0
        and image_url.startswith(_STOCK_FORK_PNG_SIGNATURE_BASE64, prefix_length)
        and _STOCK_FORK_BASE64_CHARACTER_PATTERN.fullmatch(image_url, prefix_length)
        is not None
    )


def _is_stock_fork_completed_tool_output(
    output: Mapping[str, Any],
    *,
    call_id: str,
    output_type: str,
    allow_images: bool = True,
) -> bool:
    """Match a closed output whose result is a list of readable tool parts.

    Stock tool results carry text parts and, for ``exec`` and the native
    ``wait``, optional inline PNG parts. ``mcp__cua_repl.js`` stays text-only.
    """
    return (
        output.get("type") == output_type
        and output.get("call_id") == call_id
        and isinstance(output.get("id"), str)
        and isinstance(output.get("output"), list)
        and all(
            isinstance(part, dict)
            and (
                (
                    part.get("type") == "input_text"
                    and isinstance(part.get("text"), str)
                    and set(part) == {"type", "text"}
                )
                or (allow_images and _is_stock_fork_inline_png_part(part))
            )
            for part in output["output"]
        )
        and set(output) - {"type", "id", "call_id", "output"} == set()
    )


def _is_stock_fork_js_exchange(
    call: Mapping[str, Any],
    output: Mapping[str, Any],
) -> bool:
    """Match one completed stock ``mcp__cua_repl.js`` exchange by call id."""
    call_id = call.get("call_id")
    return (
        call.get("type") == "function_call"
        and call.get("namespace") == _STOCK_FORK_PORTABLE_JS_NAMESPACE
        and call.get("name") == _STOCK_FORK_PORTABLE_JS_TOOL_NAME
        and call.get("status") == "completed"
        and isinstance(call_id, str)
        and bool(call_id)
        and isinstance(call.get("arguments"), str)
        and isinstance(call.get("id"), str)
        and set(call)
        - {"type", "id", "call_id", "name", "namespace", "arguments", "status"}
        == set()
        and _is_stock_fork_completed_tool_output(
            output, call_id=call_id, output_type="function_call_output", allow_images=False
        )
    )


def _is_stock_fork_native_wait_call(call: Mapping[str, Any]) -> bool:
    """Match the unnamespaced native ``wait`` used to poll a yielded cell."""
    if (
        call.get("type") != "function_call"
        or call.get("name") != "wait"
        or call.get("namespace") is not None
        or call.get("status") != "completed"
        or set(call)
        - {"type", "id", "call_id", "name", "namespace", "arguments", "status"}
        != set()
        or not isinstance(call.get("id"), str)
        or not isinstance(call.get("call_id"), str)
        or not call["call_id"]
        or not isinstance(call.get("arguments"), str)
    ):
        return False
    try:
        args = json.loads(
            call["arguments"], object_pairs_hook=_duplicate_rejecting_object
        )
    except (TypeError, ValueError, RecursionError, CodexCollaborationDispatchError):
        return False
    return (
        isinstance(args, dict)
        and "cell_id" in args
        and args.keys() - _STOCK_FORK_WAIT_ALLOWED_ARGUMENT_KEYS == set()
        and isinstance(args["cell_id"], str)
        and _STOCK_FORK_WAIT_CELL_ID_PATTERN.match(args["cell_id"]) is not None
        and _is_stock_fork_wait_number(args, "max_tokens")
        and _is_stock_fork_wait_number(args, "yield_time_ms")
        and ("terminate" not in args or isinstance(args["terminate"], bool))
    )


def _is_stock_fork_wait_number(args: Mapping[str, Any], name: str) -> bool:
    return name not in args or (
        isinstance(args[name], (int, float))
        and not isinstance(args[name], bool)
        and math.isfinite(args[name])
    )


def _is_stock_fork_native_wait_output(
    output: Mapping[str, Any],
    call: Mapping[str, Any],
) -> bool:
    """Match a completed native ``wait`` result, a list of readable tool parts."""
    return _is_stock_fork_completed_tool_output(
        output, call_id=call["call_id"], output_type="function_call_output"
    )


def _pair_stock_fork_control_items(
    control_items: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]] | None:
    """Pair every inherited tool call with its immediately following output.

    Each completed pair is portable history: the parent's ``exec`` and
    ``mcp__cua_repl.js`` exchanges and its earlier collaboration calls
    (spawns, waits, messages) all closed before this fork was created. Only
    the final pair may be the child's own ``spawn_agent`` call, whose output
    is the stock ``aborted`` placeholder; it is validated against the
    terminal assignment by the caller. Any unmatched call, unmatched output,
    or non-adjacent pair is rejected.
    """
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    index = 0
    while index + 1 < len(control_items):
        call = control_items[index]
        output = control_items[index + 1]
        if call.get("type") == "custom_tool_call":
            if not _is_stock_fork_exec_exchange(call, output):
                return None
            pairs.append((call, output))
            index += 2
            continue
        if _is_stock_fork_native_wait_call(call):
            # The native wait polls a background exec cell. It is never the
            # terminal spawn pair and has already closed with text and
            # optional inline PNG parts. Its yielded exec may be absent
            # when the client compacted earlier history, so the pair is
            # validated alone.
            if not _is_stock_fork_native_wait_output(output, call):
                return None
            pairs.append((call, output))
            index += 2
            continue
        if call.get("type") == "function_call" and (
            call.get("namespace") == _STOCK_FORK_PORTABLE_JS_NAMESPACE
        ):
            # A ``js`` call is never the terminal spawn pair, so it must
            # already have closed with plain text parts.
            if not _is_stock_fork_js_exchange(call, output):
                return None
            pairs.append((call, output))
            index += 2
            continue
        is_final_pair = index + 2 == len(control_items)
        if is_final_pair:
            # The child's own spawn is still open in the parent; the stock
            # client fills its result with the ``aborted`` placeholder.
            if not _is_stock_fork_spawn_call(call) or not _is_stock_fork_spawn_output(
                output, call
            ):
                return None
        elif not _is_stock_fork_completed_output(output, call):
            return None
        pairs.append((call, output))
        index += 2
    return pairs if index == len(control_items) else None


def _is_stock_fork_spawn_call(call: Mapping[str, Any]) -> bool:
    return _is_stock_fork_collaboration_call(call, name="spawn_agent")


def _is_stock_fork_collaboration_call(
    call: Mapping[str, Any],
    *,
    name: str,
) -> bool:
    """Match one stock collaboration call by name, namespace, and shape."""
    namespace = call.get("namespace")
    return (
        call.get("type") == "function_call"
        and call.get("name") == name
        and isinstance(namespace, str)
        and namespace in _COLLABORATION_NAMESPACES
        and call.get("status") == "completed"
        and set(call)
        - {
            "type",
            "id",
            "name",
            "namespace",
            "status",
            "call_id",
            "arguments",
        }
        == set()
        and isinstance(call.get("id"), str)
        and isinstance(call.get("arguments"), str)
        and isinstance(call.get("call_id"), str)
        and bool(call["call_id"])
    )


def _is_stock_fork_completed_output(
    output: Mapping[str, Any],
    call: Mapping[str, Any],
) -> bool:
    """Match a closed collaboration exchange that is plain readable history."""
    return (
        call.get("name") in _STOCK_FORK_PORTABLE_COLLABORATION_CALLS
        and _is_stock_fork_collaboration_call(call, name=call["name"])
        and output.get("type") == "function_call_output"
        and output.get("call_id") == call.get("call_id")
        and isinstance(output.get("id"), str)
        and set(output) - {"type", "id", "call_id", "output"} == set()
        and isinstance(output.get("output"), str)
        and output.get("output") != "aborted"
    )


def _is_stock_fork_spawn_output(
    output: Mapping[str, Any],
    call: Mapping[str, Any],
) -> bool:
    """Match the child's own unfinished spawn call by its stock placeholder."""
    return (
        output.get("type") == "function_call_output"
        and output.get("call_id") == call.get("call_id")
        and isinstance(output.get("id"), str)
        and set(output) - {"type", "id", "call_id", "output"} == set()
        and output.get("output") == "aborted"
    )


def _is_stock_fork_history_report(
    item: Mapping[str, Any],
    *,
    recipient: str,
) -> bool:
    """Match one earlier sibling report addressed to the terminal sender.

    A plain ``FINAL_ANSWER`` keeps its original text. A normalized
    ``MESSAGE`` already contains its decoded text, so this does not parse
    that payload again. The sender must be another child of the recipient.
    """
    content = item.get("content")
    if (
        item.get("recipient") != recipient
        or set(item) != {"type", "id", "author", "recipient", "content"}
        or not isinstance(content, list)
        or len(content) != 1
        or not isinstance(content[0], dict)
        or content[0].get("type") != "input_text"
        or set(content[0]) != {"type", "text"}
        or not isinstance(content[0].get("text"), str)
        or not content[0]["text"]
    ):
        return False
    text = content[0]["text"]
    if _is_opaque_representation(text):
        return False
    envelope = _parse_collaboration_envelope(text)
    if envelope is None:
        return False
    kind, task, sender, offset = envelope
    payload = text[offset:]
    if not payload or _is_opaque_representation(payload):
        return False
    if not (
        sender.startswith(f"{recipient}/")
        and sender != f"{recipient}/"
        and "/" not in sender[len(recipient) + 1 :]
    ):
        return False
    try:
        _validate_envelope_identity(item, task_name=task, sender=sender)
    except CodexCollaborationDispatchError:
        return False
    if kind == "FINAL_ANSWER":
        return not isinstance(item, _NormalizedCodexAgentMessage)
    return (
        kind == "MESSAGE"
        and isinstance(item, _NormalizedCodexAgentMessage)
        and not _FRAME_PREFIX_PATTERN.match(payload)
    )


def portable_stock_fork_context(
    body: dict[str, Any],
) -> PortableStockForkContext | None:
    """Project a stock fork's local spawn exchange out of state detection.

    The returned view is for classification only. Route the original body so
    the provider sees the complete inherited conversation, minus the
    parent-only opaque reasoning that no fresh child can continue.
    """
    items = body.get("input")
    if (
        not isinstance(items, list)
        or set(body) - {
            "client_metadata", "include", "input", "instructions",
            "litellm_metadata", "model", "parallel_tool_calls",
            "prompt_cache_key", "reasoning", "store", "stream", "text",
            "tool_choice", "tools",
        }
    ):
        return None
    plain_items: list[dict[str, Any]] = []
    control_items: list[dict[str, Any]] = []
    assignments: list[tuple[int, dict[str, Any]]] = []
    opaque_reasoning_indexes: list[int] = []
    goal_output_indexes: list[int] = []
    last_spawn_index: int | None = None
    for item_index, item in enumerate(items):
        if not isinstance(item, dict):
            return None
        item_type = item.get("type")
        if item_type == "message":
            content = item.get("content")
            if (
                set(item) - {"type", "id", "role", "status", "phase", "content"}
                or item.get("role") not in ("system", "developer", "user", "assistant")
                or not isinstance(content, list)
                or any(
                    not isinstance(part, dict)
                    or set(part) - {"type", "text", "annotations", "logprobs"}
                    or part.get("type") not in ("input_text", "output_text")
                    or not isinstance(part.get("text"), str)
                    or part.get("annotations")
                    or part.get("logprobs")
                    for part in content
                )
            ):
                return None
            plain_items.append(item)
        elif item_type == "additional_tools":
            # The route normalizer materializes these declarations into the
            # top-level catalog before selection; a surviving declaration is
            # only plain tool history, never provider continuation state.
            if (
                item.get("role") != "developer"
                or set(item) - {"type", "id", "role", "tools"}
                or not isinstance(item.get("tools"), list)
            ):
                return None
            plain_items.append(item)
        elif (
            item_type == "function_call_output"
            and item.get("name") == "goal_objective"
        ):
            # A stock fork inherits the parent's goal tool result as a bare
            # agent-namespace output with no call id. It is readable history,
            # so it stays out of the classification view, whose state
            # detectors treat any function_call_output as continuation state.
            if (
                item.get("namespace") != "agent"
                or item.get("call_id") is not None
                or set(item) - {"type", "id", "name", "namespace", "output"}
                or not isinstance(item.get("output"), str)
            ):
                return None
            goal_output_indexes.append(item_index)
        elif item_type in (
            "custom_tool_call",
            "custom_tool_call_output",
            "function_call",
            "function_call_output",
        ):
            # Tool exchanges are validated structurally by pairing below and
            # stay out of the classification view, whose state detectors treat
            # any call id as continuation state.
            if (
                item.get("type") == "function_call"
                and item.get("name") == "spawn_agent"
            ):
                last_spawn_index = item_index
            control_items.append(item)
        elif item_type == "reasoning" and isinstance(
            item.get("encrypted_content"), str
        ):
            # Parent-only opaque reasoning. It is excluded from the routed
            # body rather than trusted across routes. Also kept out of the
            # classification view for the same reason as the control items.
            if set(item) - {
                "type",
                "id",
                "summary",
                "content",
                "encrypted_content",
            }:
                return None
            opaque_reasoning_indexes.append(item_index)
        elif item_type == "agent_message":
            assignments.append((item_index, item))
        else:
            return None

    control_pairs = _pair_stock_fork_control_items(control_items)
    if (
        control_pairs is None
        or not control_pairs
        or not assignments
        or items[-1] is not assignments[-1][1]
    ):
        return None
    spawn, output = control_pairs[-1]
    history_reports = assignments[:-1]
    assignment = assignments[-1][1]
    if (
        not _is_stock_fork_spawn_call(spawn)
        or not _is_stock_fork_spawn_output(output, spawn)
        or not isinstance(assignment, _NormalizedCodexAgentMessage)
        or set(assignment) != {"type", "id", "author", "recipient", "content"}
        or last_spawn_index is None
        or items[last_spawn_index] is not spawn
    ):
        return None

    try:
        visible_text = assignment["content"][0]["text"]
        raw_args = spawn["arguments"]
        if not isinstance(raw_args, str) or len(raw_args) > _MAX_FRAME_CHARS:
            return None
        args = json.loads(raw_args, object_pairs_hook=_duplicate_rejecting_object)
        envelope = _parse_collaboration_envelope(visible_text)
        if (
            not isinstance(args, dict)
            or not {"task_name", "message"} <= args.keys()
            or args.keys() - {"task_name", "fork_turns", "message", "agent_type"}
            or not all(isinstance(value, str) for value in args.values())
            # An omitted fork_turns inherits the parent's turns, the same as
            # the explicit stock default.
            or args.get("fork_turns", "all") != "all"
            or envelope is None
        ):
            return None
        kind, task, sender, offset = envelope
        _validate_envelope_identity(assignment, task_name=task, sender=sender)
        if any(
            report_index > last_spawn_index
            or not _is_stock_fork_history_report(report, recipient=sender)
            for report_index, report in history_reports
        ):
            return None
        if (
            kind != "NEW_TASK"
            or "/" in args["task_name"]
            or args["task_name"] in ("", ".", "..")
            or task != f'{sender}/{args["task_name"]}'
            or visible_text[offset:]
            != parse_codex_collaboration_text_frame(args["message"])
        ):
            return None
    except (IndexError, KeyError, TypeError, ValueError, RecursionError):
        return None
    return PortableStockForkContext(
        body={**body, "input": [*plain_items, assignment]},
        opaque_reasoning_indexes=tuple(opaque_reasoning_indexes),
        goal_output_indexes=tuple(goal_output_indexes),
        prefix_end=len(items),
    )


def stock_fork_continuation_context(
    body: dict[str, Any],
) -> PortableStockForkContext | None:
    """Return the verified inherited prefix of an owned fork continuation.

    A stock client replays the whole thread on every turn, so after the
    child's first request its body is ``[inherited prefix, NEW_TASK, *child
    items]``. The child now owns a session record and the fresh-fork
    classification no longer runs, which would reintroduce the parent-only
    opaque reasoning that the first request dropped. The assignment is
    bound to its spawn call by the fresh-fork validator's envelope checks,
    so this tries each ``agent_message`` as the terminal assignment and
    validates everything up to and including it with that validator, so
    both paths accept exactly the same inherited history. The returned
    ``prefix_end`` is exclusive and covers the assignment. Items after the
    assignment are the child's own and are never inspected.
    """
    items = body.get("input")
    if not isinstance(items, list) or len(items) < 3:
        return None
    for assignment_index in range(2, len(items)):
        item = items[assignment_index]
        if (
            not isinstance(item, dict)
            or item.get("type") != "agent_message"
        ):
            continue
        context = portable_stock_fork_context(
            {**body, "input": list(items[: assignment_index + 1])}
        )
        if context is not None:
            return replace(context, prefix_end=assignment_index + 1)
    return None


def stock_fork_goal_output_message(output: str) -> dict[str, Any]:
    """Frame a bare ``agent.goal_objective`` output as readable history.

    The stock fork inherits the parent's goal tool result as an output with
    no call id. Provider transformers drop such an output because they
    cannot build a tool message without one, which loses the goal text the
    child was dispatched under. A ``user``-role message carries the text
    without a call id and without elevating tool output to an instruction.
    """
    return {
        "type": "message",
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": (
                    "Historical output of the agent.goal_objective tool, "
                    "inherited from the parent thread:\n"
                    f"{output}"
                ),
            }
        ],
    }


def canonicalize_generated_codex_send_message_call_arguments(
    value: Any,
) -> str:
    """Transform one safely representable generated targeted call."""
    if not isinstance(value, str) or not value:
        raise CodexCollaborationDispatchError("invalid_envelope")
    try:
        decoded = _decode_generated_codex_send_message_outer_arguments(value)
    except CodexCollaborationDispatchError:
        raise
    if not isinstance(decoded, dict):
        raise CodexCollaborationDispatchError("invalid_envelope")
    if CFG072_REJECT_MARKER in decoded:
        raise CodexCollaborationDispatchError("marker_collision")
    if not set(decoded).issubset({"message", "target"}):
        raise CodexCollaborationDispatchError("unknown_representation")

    target = decoded.get("target")
    message = decoded.get("message")
    if (
        isinstance(message, str)
        and message
        and not _is_opaque_representation(message)
    ):
        if _is_generated_codex_frame_like(message):
            if (
                isinstance(target, str)
                and target
                and _is_valid_generated_codex_strict_frame(message)
            ):
                return value
            if isinstance(target, str) and target:
                projected = _project_generated_four_key_frame(
                    message,
                    target=target,
                )
                if projected is not None:
                    return json.dumps(
                        {"message": projected, "target": target},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
            return _serialize_generated_codex_send_message_rejection(decoded)

    if not isinstance(target, str) or not target or not isinstance(message, str):
        return _serialize_generated_codex_send_message_rejection(decoded)

    try:
        canonical_message = canonicalize_codex_send_message_argument(message)
    except CodexCollaborationDispatchError:
        return _serialize_generated_codex_send_message_rejection(decoded)
    return json.dumps(
        {"message": canonical_message, "target": target},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _decode_generated_codex_send_message_outer_arguments(
    value: str,
) -> Any:
    try:
        return json.loads(
            value,
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=_reject_generated_json_constant,
        )
    except CodexCollaborationDispatchError:
        raise
    except (RecursionError, TypeError, ValueError):
        raise CodexCollaborationDispatchError("unknown_representation") from None


def _reject_generated_json_constant(_value: str) -> Any:
    raise CodexCollaborationDispatchError("invalid_envelope")


def _is_generated_codex_frame_like(value: str) -> bool:
    try:
        decoded, remainder = _decode_complete_json(value)
    except CodexCollaborationDispatchError:
        return (
            value.lstrip().startswith("{")
            and re.search(r'"(?:cfg047|task_name)"\s*:', value) is not None
        )
    if remainder != len(value) or not isinstance(decoded, dict):
        return (
            value.lstrip().startswith("{")
            and re.search(r'"(?:cfg047|task_name)"\s*:', value) is not None
        )
    return bool({"cfg047", "task_name"} & decoded.keys())


def _is_valid_generated_codex_strict_frame(value: str) -> bool:
    if not value or len(value) > _MAX_FRAME_CHARS:
        return False
    try:
        decoded, remainder = _decode_complete_json(value)
    except CodexCollaborationDispatchError:
        return False
    if (
        remainder != len(value)
        or not isinstance(decoded, dict)
        or set(decoded) != {"cfg047", "encoding", "text"}
    ):
        return False
    frame_version = decoded.get("cfg047")
    text = decoded.get("text")
    if (
        not isinstance(frame_version, int)
        or isinstance(frame_version, bool)
        or frame_version != COLLABORATION_FRAME_VERSION
        or decoded.get("encoding") != COLLABORATION_TEXT_ENCODING
        or not isinstance(text, str)
        or not text
        or _is_opaque_representation(text)
    ):
        return False
    canonical = json.dumps(
        {
            "cfg047": COLLABORATION_FRAME_VERSION,
            "encoding": COLLABORATION_TEXT_ENCODING,
            "text": text,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    try:
        return parse_codex_collaboration_text_frame(canonical) == text
    except CodexCollaborationDispatchError:
        return False


def _serialize_generated_codex_send_message_rejection(
    arguments: Mapping[str, Any],
) -> str:
    rejected: dict[str, Any] = {CFG072_REJECT_MARKER: True}
    for key in ("message", "target"):
        if key in arguments:
            rejected[key] = arguments[key]
    return json.dumps(
        rejected,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _project_generated_four_key_frame(
    value: str,
    *,
    target: str,
) -> Optional[str]:
    """Project only a valid four-key frame whose task target matches."""
    try:
        decoded, remainder = _decode_complete_json(value)
    except CodexCollaborationDispatchError:
        return None
    if remainder != len(value) or not isinstance(decoded, dict):
        return None
    if set(decoded) != {"cfg047", "encoding", "text", "task_name"}:
        return None
    frame_version = decoded.get("cfg047")
    if (
        not isinstance(frame_version, int)
        or isinstance(frame_version, bool)
        or frame_version != COLLABORATION_FRAME_VERSION
        or decoded.get("encoding") != COLLABORATION_TEXT_ENCODING
    ):
        return None
    text = decoded.get("text")
    task_name = decoded.get("task_name")
    if (
        not isinstance(text, str)
        or not text
        or _is_opaque_representation(text)
        or not isinstance(task_name, str)
        or not task_name
        or task_name != target
    ):
        return None
    canonical = json.dumps(
        {
            "cfg047": COLLABORATION_FRAME_VERSION,
            "encoding": COLLABORATION_TEXT_ENCODING,
            "text": text,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if len(canonical) > _MAX_FRAME_CHARS:
        return None
    if parse_codex_collaboration_text_frame(canonical) != text:
        return None
    return canonical


def raise_codex_send_message_output_rejected(reason: str) -> None:
    """Reject unsafe generated output through the local wire policy path."""
    exc = CodexCollaborationDispatchError(reason)
    setattr(
        exc,
        "_aawm_policy_failure",
        {
            "failure_phase": SEND_MESSAGE_NORMALIZATION_FAILURE_PHASE,
            "policy_failure_code": CFG072_SEND_MESSAGE_OUTPUT_REJECTED_CODE,
            "policy_failure_kind": "generated_send_message_output_rejected",
            "policy_failure_reason": reason,
        },
    )
    raise exc from None


def validate_codex_message_capture_evidence(
    evidence: Any,
    *,
    item: Mapping[str, Any],
    payload: str,
    task_name: str,
    sender: str,
) -> Optional[str]:
    """Validate the complete captured slot before projecting its contents."""
    if (
        not isinstance(evidence, _CodexVerifiedCaptureEvidence)
        or not isinstance(item, Mapping)
        or not isinstance(payload, str)
        or not payload
        or not isinstance(sender, str)
        or not sender
    ):
        return None
    if (
        evidence.sender_message != payload
        or evidence.sender_message_sha256
        != hashlib.sha256(payload.encode("utf-8")).hexdigest()
    ):
        return None
    author = item.get("author")
    recipient = item.get("recipient")
    if (
        not isinstance(author, str)
        or not author
        or not isinstance(recipient, str)
        or not recipient
        or item.get("id") != evidence.receiver_item_id
        or author != evidence.author
        or author != evidence.sender_agent_path
        or recipient != evidence.recipient
        or recipient != evidence.target
        or evidence.header_task_name != recipient
        or task_name != recipient
        or sender != author
    ):
        return None
    return _project_captured_codex_message_payload(
        payload,
        target=evidence.target,
    )


def _project_captured_codex_message_payload(
    payload: str,
    *,
    target: str,
) -> Optional[str]:
    """Project bound prose or a target-matched four-key frame to CFG-047."""
    if (
        not payload
        or len(payload) > _MAX_FRAME_CHARS
        or _is_opaque_representation(payload)
    ):
        return None

    try:
        decoded, remainder = _decode_complete_json(payload)
    except CodexCollaborationDispatchError:
        if payload.lstrip().startswith("{") and re.search(
            r'"(?:cfg047|encoding|task_name)"\s*:',
            payload,
        ):
            return None
        try:
            return canonicalize_codex_send_message_argument(payload)
        except CodexCollaborationDispatchError:
            return None

    if remainder != len(payload):
        return None
    if isinstance(decoded, dict):
        keys = set(decoded)
        if keys == {"cfg047", "encoding", "text"}:
            try:
                parse_codex_collaboration_text_frame(payload)
            except CodexCollaborationDispatchError:
                return None
            return payload
        if keys == {"cfg047", "encoding", "text", "task_name"}:
            return _project_generated_four_key_frame(payload, target=target)
        if keys.intersection({"cfg047", "encoding", "task_name"}):
            return None

    try:
        return canonicalize_codex_send_message_argument(payload)
    except CodexCollaborationDispatchError:
        return None


def _capture_row_payload(
    record: Any,
    *,
    expected_type: str,
) -> Optional[Mapping[str, Any]]:
    if (
        not isinstance(record, Mapping)
        or record.get("type") != "response_item"
        or not isinstance(record.get("payload"), Mapping)
        or record["payload"].get("type") != expected_type
    ):
        return None
    return record["payload"]


def _capture_session_matches(entry: Any, record: Any) -> bool:
    if (
        not isinstance(entry, Mapping)
        or not isinstance(record, Mapping)
        or record.get("type") != "session_meta"
        or not isinstance(record.get("payload"), Mapping)
    ):
        return False
    metadata = record["payload"]
    return (
        entry.get("id") == entry.get("session_id") == metadata.get("id")
        and entry.get("thread_source") == metadata.get("thread_source")
        and entry.get("parent_thread_id") == metadata.get("parent_thread_id")
        and entry.get("agent_path") == metadata.get("agent_path")
        and entry.get("agent_role") == metadata.get("agent_role")
    )


def _validate_codex_verified_capture_pair_records(
    request_body: Mapping[str, Any],
    *,
    capture_manifest: Any,
    capture_name: str,
    sender_session_record: Any,
    sender_record: Any,
    receiver_session_record: Any,
    receiver_record: Any,
) -> tuple[
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
]:
    if (
        not isinstance(capture_manifest, Mapping)
        or capture_manifest.get("schema") != "cfg072-verified-captures-v1"
        or capture_manifest.get("raw_message_contents_included") is not False
        or not isinstance(capture_name, str)
        or not capture_name
        or not isinstance(request_body, Mapping)
    ):
        raise CodexCollaborationDispatchError("capture_binding")

    pairs = capture_manifest.get("pairs")
    if not isinstance(pairs, list):
        raise CodexCollaborationDispatchError("capture_binding")
    matching_pairs = [
        pair
        for pair in pairs
        if isinstance(pair, Mapping) and pair.get("name") == capture_name
    ]
    if len(matching_pairs) != 1:
        raise CodexCollaborationDispatchError("capture_binding")
    pair = matching_pairs[0]
    capture_origin = pair.get("capture_origin")
    if (
        not isinstance(capture_origin, Mapping)
        or capture_origin.get("method")
        != "local session JSONL physical-line extraction"
        or capture_origin.get("source_contents_trusted_for_local_replay_only")
        is not True
    ):
        raise CodexCollaborationDispatchError("capture_binding")

    sender_entry = pair.get("sender")
    receiver_entry = pair.get("receiver")
    if not isinstance(sender_entry, Mapping) or not isinstance(
        receiver_entry, Mapping
    ):
        raise CodexCollaborationDispatchError("capture_binding")
    if not _capture_session_matches(sender_entry, sender_session_record):
        raise CodexCollaborationDispatchError("capture_binding")
    if not _capture_session_matches(receiver_entry, receiver_session_record):
        raise CodexCollaborationDispatchError("capture_binding")

    sender = _capture_row_payload(sender_record, expected_type="function_call")
    receiver = _capture_row_payload(
        receiver_record,
        expected_type="agent_message",
    )
    if sender is None or receiver is None:
        raise CodexCollaborationDispatchError("capture_binding")
    if (
        sender_record.get("timestamp") != sender_entry.get("timestamp")
        or receiver_record.get("timestamp") != receiver_entry.get("timestamp")
    ):
        raise CodexCollaborationDispatchError("capture_binding")
    return sender_entry, receiver_entry, sender, receiver


def admit_codex_verified_capture_replay(
    request: Any,
    request_body: Mapping[str, Any],
    *,
    capture_manifest: Any,
    capture_name: str,
    sender_session_record: Any,
    sender_record: Any,
    receiver_session_record: Any,
    receiver_record: Any,
) -> bool:
    """Admit one operator-selected local capture pair onto this request only.

    The caller supplies the untouched JSONL rows selected by the operator.
    Request-body fields never establish trust, and no capture is retained
    outside this request.
    """
    try:
        evidence = _build_codex_verified_capture_evidence(
            request_body,
            capture_manifest=capture_manifest,
            capture_name=capture_name,
            sender_session_record=sender_session_record,
            sender_record=sender_record,
            receiver_session_record=receiver_session_record,
            receiver_record=receiver_record,
        )
    except CodexCollaborationDispatchError:
        return False

    state = getattr(request, "state", None)
    if state is None:
        return False
    if getattr(state, CODEX_CAPTURE_EVIDENCE_STATE_FIELD, None) is not None:
        return False
    try:
        setattr(state, CODEX_CAPTURE_EVIDENCE_STATE_FIELD, evidence)
    except Exception:
        return False
    return True


def _build_codex_verified_capture_evidence(
    request_body: Mapping[str, Any],
    *,
    capture_manifest: Any,
    capture_name: str,
    sender_session_record: Any,
    sender_record: Any,
    receiver_session_record: Any,
    receiver_record: Any,
) -> _CodexVerifiedCaptureEvidence:
    (
        sender_entry,
        receiver_entry,
        sender,
        receiver,
    ) = _validate_codex_verified_capture_pair_records(
        request_body,
        capture_manifest=capture_manifest,
        capture_name=capture_name,
        sender_session_record=sender_session_record,
        sender_record=sender_record,
        receiver_session_record=receiver_session_record,
        receiver_record=receiver_record,
    )

    sender_tool = sender_entry.get("tool")
    outer_arguments = sender_entry.get("outer_arguments")
    if (
        not isinstance(sender_tool, Mapping)
        or sender_tool.get("name") != "send_message"
        or not isinstance(sender_tool.get("call_id"), str)
        or not sender_tool.get("call_id")
        or not isinstance(outer_arguments, Mapping)
        or outer_arguments.get("additional_outer_keys") != []
        or outer_arguments.get("message_type") != "string"
        or outer_arguments.get("target_type") != "string"
        or sender.get("name") != "send_message"
        or sender.get("namespace") not in _COLLABORATION_NAMESPACES
        or sender.get("call_id") != sender_tool.get("call_id")
    ):
        raise CodexCollaborationDispatchError("capture_binding")

    arguments_value = sender.get("arguments")
    if not isinstance(arguments_value, str):
        raise CodexCollaborationDispatchError("capture_binding")
    arguments, remainder = _decode_complete_json(arguments_value)
    if (
        remainder != len(arguments_value)
        or not isinstance(arguments, dict)
        or set(arguments) != {"message", "target"}
        or not isinstance(arguments.get("message"), str)
        or not arguments["message"]
        or not isinstance(arguments.get("target"), str)
        or not arguments["target"].startswith("/")
    ):
        raise CodexCollaborationDispatchError("capture_binding")
    sender_message = arguments["message"]
    target = arguments["target"]
    sender_path = sender_entry.get("agent_path")
    receiver_author = receiver.get("author")
    recipient = receiver.get("recipient")
    message_hash = hashlib.sha256(sender_message.encode("utf-8")).hexdigest()
    delivered_slot = receiver_entry.get("delivered_slot")
    if (
        not isinstance(sender_path, str)
        or not sender_path
        or sender_path != sender_session_record["payload"].get("agent_path")
        or receiver_author != sender_path
        or not isinstance(recipient, str)
        or recipient != target
        or target != outer_arguments.get("target")
        or outer_arguments.get("message_length") != len(sender_message)
        or outer_arguments.get("message_sha256") != message_hash
        or not isinstance(delivered_slot, Mapping)
        or delivered_slot.get("type") != "encrypted_content"
        or delivered_slot.get("length") != len(sender_message)
        or delivered_slot.get("sha256") != message_hash
    ):
        raise CodexCollaborationDispatchError("capture_binding")

    content = receiver.get("content")
    if (
        not isinstance(content, list)
        or len(content) != 2
        or not isinstance(content[0], Mapping)
        or set(content[0]) != {"type", "text"}
        or content[0].get("type") not in {"input_text", "text"}
        or not isinstance(content[0].get("text"), str)
        or not isinstance(content[1], Mapping)
        or set(content[1]) != {"type", "encrypted_content"}
        or content[1].get("type") != "encrypted_content"
        or content[1].get("encrypted_content") != sender_message
    ):
        raise CodexCollaborationDispatchError("capture_binding")
    envelope = _parse_collaboration_envelope(content[0]["text"])
    if (
        envelope is None
        or envelope[0] != "MESSAGE"
        or envelope[1] != recipient
        or envelope[2] != receiver_author
        or envelope[3] != len(content[0]["text"])
    ):
        raise CodexCollaborationDispatchError("capture_binding")

    receiver_item_id = receiver_entry.get("item_id")
    receiver_session_id = receiver_entry.get("session_id")
    sender_session_id = sender_entry.get("session_id")
    if (
        not isinstance(receiver_item_id, str)
        or not receiver_item_id
        or receiver.get("id") != receiver_item_id
        or not isinstance(receiver_session_id, str)
        or not receiver_session_id
        or not isinstance(sender_session_id, str)
        or not sender_session_id
    ):
        raise CodexCollaborationDispatchError("capture_binding")

    input_items = request_body.get("input")
    if not isinstance(input_items, list):
        raise CodexCollaborationDispatchError("capture_binding")
    matching_items = [
        item
        for item in input_items
        if isinstance(item, Mapping) and item.get("id") == receiver_item_id
    ]
    if len(matching_items) != 1 or matching_items[0] != receiver:
        raise CodexCollaborationDispatchError("capture_binding")

    return _CodexVerifiedCaptureEvidence(
        sender_message=sender_message,
        sender_message_sha256=message_hash,
        sender_session_id=sender_session_id,
        sender_call_id=sender_tool["call_id"],
        sender_agent_path=sender_path,
        target=target,
        receiver_session_id=receiver_session_id,
        receiver_item_id=receiver_item_id,
        author=receiver_author,
        recipient=recipient,
        header_task_name=envelope[1],
        capture_name=capture_name,
    )


def _take_codex_verified_capture(
    request: Any,
) -> Optional[_CodexVerifiedCaptureEvidence]:
    state = getattr(request, "state", None)
    evidence = getattr(state, CODEX_CAPTURE_EVIDENCE_STATE_FIELD, None)
    if state is not None and isinstance(evidence, _CodexVerifiedCaptureEvidence):
        try:
            setattr(state, CODEX_CAPTURE_EVIDENCE_STATE_FIELD, None)
        except Exception:
            return None
        return evidence
    return None


def _validate_envelope_identity(
    item: Mapping[str, Any],
    *,
    task_name: str,
    sender: str,
) -> None:
    author = item.get("author")
    recipient = item.get("recipient")
    if author is None and recipient is None:
        return
    if (
        not isinstance(author, str)
        or not author
        or not isinstance(recipient, str)
        or not recipient
        or task_name != recipient
        or sender != author
    ):
        raise CodexCollaborationDispatchError("invalid_envelope")


def _replay_canonical_codex_message_payload(
    item: Mapping[str, Any],
    visible_text: str,
    payload: Any,
    *,
    capture_evidence: Any = None,
) -> Optional[str]:
    """Return a strict frame only for evidence-bound captured history."""
    if not isinstance(payload, str):
        return None
    envelope = _parse_collaboration_envelope(visible_text)
    if envelope is None:
        return None
    return validate_codex_message_capture_evidence(
        capture_evidence,
        item=item,
        payload=payload,
        task_name=envelope[1],
        sender=envelope[2],
    )


def _normalize_codex_message_payload(
    item: dict[str, Any],
    visible_part: dict[str, Any],
    visible_text: str,
    payload: Any,
    *,
    capture_evidence: Any = None,
) -> tuple[dict[str, Any], bool]:
    # Codex 0.166 can carry a provider-owned Fernet assignment in the
    # encrypted slot.  LiteLLM cannot decrypt or safely reinterpret that
    # value; leave the complete agent_message intact so the native route can
    # consume it.  Local CFG-047 frames still go through strict validation
    # below.
    if _is_provider_owned_opaque_representation(payload):
        return item, False
    normalized_payload = _replay_canonical_codex_message_payload(
        item,
        visible_text,
        payload,
        capture_evidence=capture_evidence,
    )
    assignment = (
        parse_codex_collaboration_text_frame(normalized_payload)
        if normalized_payload is not None
        else _parse_codex_collaboration_payload(payload)
    )
    normalized_item = _NormalizedCodexAgentMessage(item)
    normalized_item["content"] = [
        {
            "type": visible_part["type"],
            "text": f"{visible_text}{assignment}",
        }
    ]
    return normalized_item, True


def _validate_visible_agent_message(
    item: dict[str, Any],
    visible_part: dict[str, Any],
) -> Optional[dict[str, Any]]:
    visible_text = visible_part.get("text")
    if not isinstance(visible_text, str):
        raise CodexCollaborationDispatchError("invalid_envelope")
    envelope = _parse_collaboration_envelope(visible_text)
    if envelope is None:
        return None

    message_type, task_name, sender, payload_offset = envelope
    _validate_envelope_identity(item, task_name=task_name, sender=sender)
    remainder = visible_text[payload_offset:]
    if message_type not in {"NEW_TASK", "MESSAGE"}:
        # A child result is content, even when its text happens to begin with
        # a representation-looking prefix. Never reinterpret it as a task.
        return None
    if not remainder:
        raise CodexCollaborationDispatchError("invalid_envelope")
    if remainder:
        if _is_provider_owned_opaque_representation(remainder):
            return None
        assignment = _parse_codex_collaboration_payload(remainder)
        normalized_item = _NormalizedCodexAgentMessage(item)
        normalized_item["content"] = [
            {
                "type": visible_part["type"],
                "text": f"{visible_text[:payload_offset]}{assignment}",
            }
        ]
        return normalized_item
    return None


def _normalize_agent_message_item(  # noqa: PLR0915
    item: dict[str, Any],
    *,
    capture_evidence: Any = None,
) -> tuple[dict[str, Any], bool]:
    if isinstance(item, _NormalizedCodexAgentMessage):
        return item, False

    content = item.get("content")
    if not isinstance(content, list):
        return item, False

    encrypted_parts = [
        part
        for part in content
        if isinstance(part, dict) and part.get("type") == "encrypted_content"
    ]
    if encrypted_parts:
        if len(content) != 2 or len(encrypted_parts) != 1:
            raise CodexCollaborationDispatchError("invalid_envelope")
        visible_part, payload_part = content
        if (
            not isinstance(visible_part, dict)
            or set(visible_part) != {"type", "text"}
            or visible_part.get("type") not in {"input_text", "text"}
            or not isinstance(payload_part, dict)
            or set(payload_part) != {"type", "encrypted_content"}
            or payload_part.get("type") != "encrypted_content"
        ):
            raise CodexCollaborationDispatchError("invalid_envelope")
        visible_text = visible_part.get("text")
        if not isinstance(visible_text, str):
            raise CodexCollaborationDispatchError("invalid_envelope")
        envelope = _parse_collaboration_envelope(visible_text)
        if envelope is None:
            raise CodexCollaborationDispatchError("invalid_envelope")
        message_type, task_name, sender, payload_offset = envelope
        if payload_offset != len(visible_text):
            raise CodexCollaborationDispatchError("invalid_envelope")
        _validate_envelope_identity(item, task_name=task_name, sender=sender)
        if message_type == "MESSAGE":
            return _normalize_codex_message_payload(
                item,
                visible_part,
                visible_text,
                payload_part.get("encrypted_content"),
                capture_evidence=capture_evidence,
            )
        if message_type != "NEW_TASK":
            return item, False
        payload = payload_part.get("encrypted_content")
        if not isinstance(payload, str) or not payload:
            raise CodexCollaborationDispatchError("invalid_envelope")
        if _is_provider_owned_opaque_representation(payload):
            return item, False
        assignment = _parse_codex_collaboration_payload(payload)
        normalized_item = _NormalizedCodexAgentMessage(item)
        normalized_item["content"] = [
            {
                "type": visible_part["type"],
                "text": f"{visible_text}{assignment}",
            }
        ]
        return normalized_item, True

    if len(content) != 1:
        for part in content:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if not isinstance(text, str) or not text.startswith("Message Type: "):
                continue
            if part.get("type") not in {"input_text", "text"}:
                raise CodexCollaborationDispatchError("invalid_envelope")
            raise CodexCollaborationDispatchError("invalid_envelope")

    if len(content) == 1 and isinstance(content[0], dict):
        visible_part = content[0]
        visible_text = visible_part.get("text")
        if isinstance(visible_text, str) and visible_text.startswith("Message Type: "):
            if visible_part.get("type") not in {"input_text", "text"}:
                raise CodexCollaborationDispatchError("invalid_envelope")
        if visible_part.get("type") in {"input_text", "text"}:
            if set(visible_part) != {"type", "text"}:
                raise CodexCollaborationDispatchError("invalid_envelope")
            if isinstance(visible_text, str) and _is_opaque_representation(
                visible_text
            ):
                raise CodexCollaborationDispatchError("opaque")
            normalized_item = _validate_visible_agent_message(item, visible_part)
            if normalized_item is not None:
                return normalized_item, True
    return item, False


def _normalize_input_without_error_mapping(
    body: dict[str, Any],
    *,
    capture_evidence: Any = None,
) -> dict[str, Any]:
    input_items = body.get("input")
    if not isinstance(input_items, list):
        return body

    normalized_items = list(input_items)
    changed = False
    for index, item in enumerate(input_items):
        if not isinstance(item, dict) or item.get("type") != "agent_message":
            continue
        normalized_item, item_changed = _normalize_agent_message_item(
            item,
            capture_evidence=capture_evidence,
        )
        if item_changed:
            normalized_items[index] = normalized_item
            changed = True
    if not changed:
        return body
    normalized_body = dict(body)
    normalized_body["input"] = normalized_items
    return normalized_body


def codex_new_task_quota_view(body: dict[str, Any]) -> dict[str, Any]:
    """Recognize a single framed assignment for initial account ranking only."""
    items = body.get("input")
    if not isinstance(items, list):
        return body
    messages = [
        item for item in items
        if isinstance(item, dict) and item.get("type") == "agent_message"
    ]
    if len(messages) != 1:
        return body
    parts = messages[0].get("content")
    if not isinstance(parts, list) or len(parts) != 2:
        return body
    header, payload = parts
    if not (
        isinstance(header, dict)
        and isinstance(text := header.get("text"), str)
        and text.startswith("Message Type: NEW_TASK\n")
        and isinstance(payload, dict)
        and isinstance(frame := payload.get("encrypted_content"), str)
        and _FRAME_PREFIX_PATTERN.match(frame)
    ):
        return body
    # Stock Codex uses the encrypted_content slot for a plaintext CFG-047
    # assignment. Validate the envelope and frame as on egress. Leave every
    # other item available to the ordinary continuation checks.
    try:
        return _normalize_input_without_error_mapping(body)
    except CodexCollaborationDispatchError:
        return body


def normalize_codex_collaboration_input(body: dict[str, Any]) -> dict[str, Any]:
    """Normalize validated collaboration envelopes and reject opaque payloads."""
    try:
        return _normalize_input_without_error_mapping(body)
    except CodexCollaborationDispatchError as exc:
        raise_codex_assignment_unreadable(reason=exc.reason)
    raise AssertionError("unreachable")


def normalize_codex_collaboration_dispatch_body(
    request_body: Mapping[str, Any],
    *,
    identity_collector: Optional[
        MutableSequence[ResponsesFunctionIdentity]
    ] = None,
    request: Any = None,
) -> dict[str, Any]:
    """Normalize schemas and assignments, failing closed before provider send."""
    capture_evidence = _take_codex_verified_capture(request)
    try:
        if not isinstance(request_body, dict):
            if isinstance(request_body, Mapping):
                return dict(request_body)
            return {}
        body = _normalize_tool_schemas_without_error_mapping(
            request_body,
            identity_collector=identity_collector,
        )
        return _normalize_input_without_error_mapping(
            body,
            capture_evidence=capture_evidence,
        )
    except CodexCollaborationDispatchError as exc:
        raise_codex_assignment_unreadable(reason=exc.reason)
        raise AssertionError("unreachable") from exc


def restore_codex_agent_message_payloads_for_openai_egress(
    request_body: Mapping[str, Any],
) -> dict[str, Any]:
    """Compatibility wrapper for the former restore-only entry point."""
    return normalize_codex_collaboration_dispatch_body(request_body)
