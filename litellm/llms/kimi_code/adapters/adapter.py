"""OpenAI Responses and Anthropic Messages ingress for managed Kimi Code.

The managed Kimi provider owns authentication and the exact chat-completions
egress URL. These adapters only translate ingress shapes and construct the
shared AAWM completion route plan; they never copy, refresh, or replace the
CLI credential.
"""

from __future__ import annotations

import json
from contextlib import suppress
from copy import deepcopy
from inspect import isawaitable
from typing import Any, AsyncIterator, Iterable, Optional, cast

from fastapi import HTTPException

from litellm.integrations.aawm_session_history.grok_prompt_cache import (
    _digest,
    _prefix_evidence,
)
from litellm.llms.kimi_code import (
    KimiCodeManagedEndpoint,
    classify_kimi_code_exception,
    is_k3_model_id,
)
from litellm.secret_managers.kimi_native_contract import (
    KimiNativeContractError,
    resolve_contract,
    resolve_endpoint_url,
    KIMI_NATIVE_BASE_URL,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    adapter_config,
    adapter_driver,
    policy,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

KIMI_CODE_MANAGED_CREDENTIAL_SENTINEL = "managed-kimi-code-credential"
_K3_REASONING_EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}
_K3_VARIANT_EFFORTS = {
    "kimi_code/k3-low": "low",
    "kimi_code/k3-high": "high",
    "kimi_code/k3-max": "max",
}
def _resolve_kimi_contract_or_fail():
    """Resolve the native contract, raising HTTPException when required but absent."""
    try:
        return resolve_contract()
    except KimiNativeContractError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": {
                    "message": (
                        "Managed Kimi Code native contract descriptor is "
                        "unavailable or invalid."
                    ),
                    "type": "service_unavailable",
                    "code": "kimi_code_contract_unavailable",
                }
            },
        ) from exc


def normalize_kimi_code_chat_completions_adapter_model_name(
    model: Any,
    *,
    allowed_models: Iterable[str] = (),
) -> Optional[str]:
    """Normalize canonical `kimi_code/<model-id>` direct routes.

    Explicit `kimi_code/<nonempty-model-id>` routes are admitted without a
    Python model enumeration; `allowed_models` is retained for source
    compatibility and is not consulted.
    """

    _ = allowed_models
    return policy.normalize_kimi_code_chat_completions_adapter_model_name(model)


def _resolve_adapter_selection(adapter_key: str) -> tuple[str, Optional[str]]:
    normalized_key = policy.normalize_kimi_code_chat_completions_adapter_model_name(
        adapter_key
    )
    if normalized_key is None:
        raise ValueError(f"Unsupported managed Kimi Code adapter key {adapter_key!r}.")
    forced_effort = _K3_VARIANT_EFFORTS.get(adapter_key)
    upstream_model = adapter_key.removeprefix("kimi_code/")
    if forced_effort is not None:
        upstream_model = "k3"
    return upstream_model, forced_effort


def _add_adapter_metadata(
    *,
    request_body: dict[str, Any],
    config: adapter_config.AnthropicCompletionAdapterConfig,
    adapter_key: str,
    upstream_model: str,
    ingress: str,
) -> dict[str, Any]:
    updated_body = dict(request_body)
    metadata = dict(updated_body.get("litellm_metadata") or {})
    existing_tags = metadata.get("tags")
    tags = list(existing_tags) if isinstance(existing_tags, list) else []
    for tag in (
        f"route:{config.route_family}",
        config.tag_prefix,
        f"{config.tag_prefix}-model:{adapter_key}",
        f"{config.tag_prefix}-target:{config.target_endpoint_label}",
    ):
        if tag not in tags:
            tags.append(tag)

    existing_spans = metadata.get("langfuse_spans")
    spans = list(existing_spans) if isinstance(existing_spans, list) else []
    spans.append(
        {
            "name": config.span_name,
            "metadata": {
                "requested_model": request_body.get("model"),
                "adapter_key": adapter_key,
                "upstream_model": upstream_model,
                "stream": bool(request_body.get("stream")),
            },
        }
    )

    metadata.update(
        {
            "tags": tags,
            "langfuse_spans": spans,
            "passthrough_route_family": config.route_family,
            "route_family": config.route_family,
            "kimi_code_adapter_key": adapter_key,
            "kimi_code_adapter_candidate": adapter_key,
            "kimi_code_upstream_model": upstream_model,
            f"{ingress}_adapter_model": adapter_key,
            f"{ingress}_adapter_original_model": request_body.get("model"),
            f"{ingress}_adapter_target_endpoint": config.target_endpoint_label,
        }
    )
    updated_body["litellm_metadata"] = metadata
    return updated_body


_ABSENT_REASONING_EFFORT_VALUES = frozenset({"none", "off"})


def _normalize_explicit_reasoning_effort_token(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.lower() in _ABSENT_REASONING_EFFORT_VALUES:
        return None
    return cleaned


def _extract_explicit_responses_reasoning_effort(
    request_body: dict[str, Any],
) -> Optional[str]:
    reasoning_effort = _normalize_explicit_reasoning_effort_token(
        request_body.get("reasoning_effort")
    )
    if reasoning_effort is not None:
        return reasoning_effort
    reasoning = request_body.get("reasoning")
    if isinstance(reasoning, dict):
        return _normalize_explicit_reasoning_effort_token(reasoning.get("effort"))
    return None


def _record_mapped_kimi_effort(completion_kwargs: dict[str, Any]) -> None:
    """Store the effort Kimi will send. The value itself is not stored."""
    metadata = completion_kwargs.get("metadata")
    if not isinstance(metadata, dict):
        return
    mapped_effort = completion_kwargs.get("reasoning_effort")
    if isinstance(mapped_effort, str) and mapped_effort.strip():
        metadata["reasoning_effort_digest"] = _digest(mapped_effort.strip())
        return
    metadata.pop("reasoning_effort_digest", None)


def _apply_kimi_reasoning_effort(
    *,
    request_body: dict[str, Any],
    upstream_model: str,
    forced_effort: Optional[str],
    completion_kwargs: dict[str, Any],
) -> None:
    """Map explicit K3 Responses effort without inventing effort for K2.7."""

    if not is_k3_model_id(upstream_model):
        completion_kwargs.pop("reasoning_effort", None)
        _record_mapped_kimi_effort(completion_kwargs)
        return
    if forced_effort is not None:
        completion_kwargs["reasoning_effort"] = forced_effort
        _record_mapped_kimi_effort(completion_kwargs)
        return
    explicit_effort = _extract_explicit_responses_reasoning_effort(request_body)
    leftover_effort = completion_kwargs.get("reasoning_effort")
    if _normalize_explicit_reasoning_effort_token(leftover_effort) is None:
        completion_kwargs.pop("reasoning_effort", None)
    if explicit_effort is None:
        _record_mapped_kimi_effort(completion_kwargs)
        return
    mapped_effort = _K3_REASONING_EFFORT_MAP.get(explicit_effort)
    if mapped_effort is not None:
        completion_kwargs["reasoning_effort"] = mapped_effort
    _record_mapped_kimi_effort(completion_kwargs)


def _kimi_named_tool_choice_name(tool_choice: Any) -> Optional[str]:
    """Return the forced function name, or the Kimi ``specified`` marker.

    Kimi's chat contract forces one function with
    ``{"type": "function", "function": {"name": "<name>"}}``. Responses and
    custom ingress use a top-level ``name`` on ``function``, ``custom``, or
    ``tool``. The string ``specified`` is Kimi's name for that same forced
    shape. ``auto``, ``none``, ``required``, and omitted choices are not named.
    """

    if tool_choice == "specified":
        return "specified"
    if not isinstance(tool_choice, dict):
        return None
    tool_name = None
    function = tool_choice.get("function")
    if isinstance(function, dict):
        tool_name = function.get("name")
    elif (
        tool_choice.get("type") in {"custom", "function", "tool"}
        and "name" in tool_choice
    ):
        tool_name = tool_choice.get("name")
    if isinstance(tool_name, str) and tool_name:
        return tool_name
    return None


def _reject_incompatible_kimi_named_tool_choice(
    *,
    completion_kwargs: dict[str, Any],
    upstream_model: str,
    original_tool_choice: Any = None,
) -> None:
    """Reject a named Kimi tool choice before egress.

    K3 always thinks. Kimi documents ``auto``, ``none``, and ``required`` for
    that model. The forced-function object
    ``{"type": "function", "function": {"name": "<name>"}}`` is the only
    named representation, and Kimi returns 400
    ``tool_choice 'specified' is incompatible with thinking enabled`` for it.
    ``auto`` and ``required`` drop the named target, so they are not
    substitutes. ``auto``, ``none``, ``required``, and an omitted choice are
    left unchanged.
    """

    if not is_k3_model_id(upstream_model):
        return

    tool_choice = original_tool_choice
    if tool_choice is None:
        tool_choice = completion_kwargs.get("tool_choice")
    if _kimi_named_tool_choice_name(tool_choice) is None:
        return

    raise HTTPException(
        status_code=400,
        detail={
            "error": {
                "message": (
                    "Kimi K3 cannot force a named tool while thinking is "
                    "enabled."
                ),
                "type": "invalid_request_error",
                "code": "kimi_named_tool_choice_incompatible_with_thinking",
            }
        },
    )


def _get_kimi_message_field(message: Any, field: str) -> Any:
    if isinstance(message, dict):
        return message.get(field)
    return getattr(message, field, None)


def _is_kimi_empty_text_content(content: Any) -> bool:
    if content is None:
        return True
    if isinstance(content, str):
        return content.strip() == ""
    if not isinstance(content, list):
        return False
    if not content:
        return True
    for part in content:
        if isinstance(part, str):
            if part.strip():
                return False
            continue
        if not isinstance(part, dict):
            return False
        part_type = part.get("type")
        if part_type not in (None, "text", "output_text"):
            return False
        text = part.get("text")
        if not isinstance(text, str) or text.strip():
            return False
    return True


def _kimi_message_has_tool_call(message: Any) -> bool:
    tool_calls = _get_kimi_message_field(message, "tool_calls")
    if isinstance(tool_calls, list) and bool(tool_calls):
        return True
    return bool(_get_kimi_message_field(message, "function_call"))


def _copy_kimi_message_without_content(message: Any) -> Any:
    if isinstance(message, dict):
        updated_message = dict(message)
    else:
        model_dump = getattr(message, "model_dump", None)
        if not callable(model_dump):
            return message
        updated_message = model_dump()
    updated_message.pop("content", None)
    return updated_message


_KIMI_EMPTY_CONTENT_PRESERVE_ROLES = frozenset(
    {"system", "developer", "user", "tool"}
)


def _kimi_message_includes_content(message: Any) -> bool:
    if isinstance(message, dict):
        return "content" in message
    return hasattr(message, "content")


def _kimi_message_as_mapping(message: Any) -> Optional[dict[str, Any]]:
    if isinstance(message, dict):
        return message
    model_dump = getattr(message, "model_dump", None)
    if not callable(model_dump):
        return None
    dumped = model_dump()
    if isinstance(dumped, dict):
        return dumped
    return None


def _kimi_field_is_meaningful(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) > 0
    return True


def _is_exact_empty_assistant_list_artifact(message: Any) -> bool:
    """Replay placeholder `{role: assistant, content: []}` with no other payload.

    Continuation history can append this empty assistant list after a finished
    tool exchange. Removal requires the whole message: empty `content`, no tool
    call, and no other meaningful field such as `reasoning_content` or
    `refusal`. Anything else stays in place or is rejected.
    """

    role = _get_kimi_message_field(message, "role")
    content = _get_kimi_message_field(message, "content")
    if role != "assistant" or _kimi_message_has_tool_call(message):
        return False
    if not isinstance(content, list) or len(content) != 0:
        return False
    fields = _kimi_message_as_mapping(message)
    if fields is None:
        return False
    return not any(
        key not in {"role", "content"} and _kimi_field_is_meaningful(value)
        for key, value in fields.items()
    )


def _kimi_empty_content_action(
    *,
    message: Any,
    role: Any,
    content: Any,
    has_tool_call: bool,
    includes_content: bool,
) -> str:
    """Choose preserve, strip, remove, or reject for one history message.

    Empty, whitespace, list, null, tool-call, and ordinary content resolve by
    role:

    - assistant + tool call + present empty content: strip `content`. Kimi
      rejects an assistant tool-call message that still carries explicit empty
      content (`text content is empty`).
    - assistant + `content: []`, no tool call, and no other meaningful field:
      remove that replay artifact.
    - system, developer, user, tool, and every other assistant shape: preserve
      the message, including empty content that still carries reasoning,
      refusal, or another payload.
    - any other role with empty content: reject. Do not drop it.
    """

    if (
        role == "assistant"
        and has_tool_call
        and includes_content
        and _is_kimi_empty_text_content(content)
    ):
        return "strip"
    if _is_exact_empty_assistant_list_artifact(message):
        return "remove"
    if role in _KIMI_EMPTY_CONTENT_PRESERVE_ROLES or role == "assistant":
        return "preserve"
    if _is_kimi_empty_text_content(content):
        return "reject"
    return "preserve"


def _sanitize_kimi_chat_messages(
    messages: list[Any],
) -> tuple[list[Any], dict[str, Any]]:
    """Drop only the proven empty assistant artifact; keep other role boundaries."""

    updated_messages: list[Any] = []
    removed_empty_message_count = 0
    stripped_tool_call_content_count = 0
    for message in messages:
        role = _get_kimi_message_field(message, "role")
        content = _get_kimi_message_field(message, "content")
        has_tool_call = _kimi_message_has_tool_call(message)
        action = _kimi_empty_content_action(
            message=message,
            role=role,
            content=content,
            has_tool_call=has_tool_call,
            includes_content=_kimi_message_includes_content(message),
        )
        if action == "strip":
            message = _copy_kimi_message_without_content(message)
            stripped_tool_call_content_count += 1
            updated_messages.append(message)
            continue
        if action == "remove":
            removed_empty_message_count += 1
            continue
        if action == "reject":
            raise ValueError(
                "Kimi Code request history contains empty content for role "
                f"{role!r}. Empty content is preserved for system, developer, "
                "user, and tool messages, and removed only for the assistant "
                "replay artifact with content []."
            )
        updated_messages.append(message)

    if (
        removed_empty_message_count == 0
        and stripped_tool_call_content_count == 0
    ):
        return messages, {}
    return updated_messages, {
        "kimi_code_chat_message_shape_sanitized": True,
        "kimi_code_chat_message_shape_messages_from_count": len(messages),
        "kimi_code_chat_message_shape_messages_to_count": len(updated_messages),
        "kimi_code_chat_message_shape_removed_empty_message_count": (
            removed_empty_message_count
        ),
        "kimi_code_chat_message_shape_stripped_tool_call_content_count": (
            stripped_tool_call_content_count
        ),
    }


def normalize_kimi_code_custom_tool_outputs(
    request_body: dict[str, Any],
) -> dict[str, Any]:
    """Preserve paired Codex custom-tool exchanges for Kimi's function tools."""

    input_items = request_body.get("input")
    if not isinstance(input_items, list):
        return request_body

    updated_input_items: list[Any] = []
    changed = False
    for item in input_items:
        if (
            isinstance(item, dict)
            and item.get("type") == "custom_tool_call"
            and isinstance(item.get("call_id"), str)
            and item["call_id"].strip()
            and isinstance(item.get("name"), str)
            and item["name"].strip()
            and item.get("namespace") is None
            and isinstance(item.get("input"), str)
        ):
            updated_item = dict(item)
            updated_item["type"] = "function_call"
            updated_item["arguments"] = json.dumps(
                {"input": updated_item.pop("input")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            updated_input_items.append(updated_item)
            changed = True
            continue
        if (
            isinstance(item, dict)
            and item.get("type") == "custom_tool_call_output"
            and isinstance(item.get("call_id"), str)
            and item["call_id"].strip()
        ):
            updated_item = dict(item)
            updated_item["type"] = "function_call_output"
            updated_input_items.append(updated_item)
            changed = True
            continue
        updated_input_items.append(item)

    if not changed:
        return request_body

    updated_body = dict(request_body)
    updated_body["input"] = updated_input_items
    return updated_body


def _restore_kimi_codex_agent_message_payloads(
    request_body: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize Codex collaboration assignments through the shared owner."""
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
        restore_codex_agent_message_payloads_for_openai_egress,
    )

    updated_body = restore_codex_agent_message_payloads_for_openai_egress(
        request_body,
    )
    if updated_body is request_body:
        return request_body, {}
    return updated_body, {
        "kimi_code_codex_agent_task_payload_normalized": True,
    }


def _kimi_assistant_tool_call_ids(message: Any) -> Optional[list[str]]:
    if _get_kimi_message_field(message, "role") != "assistant":
        return None
    tool_calls = _get_kimi_message_field(message, "tool_calls")
    if not tool_calls:
        return None
    if not isinstance(tool_calls, list):
        raise ValueError("Kimi Code continuation history contains invalid assistant tool_calls.")
    call_ids: list[str] = []
    for tool_call in tool_calls:
        call_id = _get_kimi_message_field(tool_call, "id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError(
                "Kimi Code continuation history contains an assistant tool call " "without a valid id."
            )
        call_ids.append(call_id)
    return call_ids


def _kimi_tool_result_call_id(message: Any) -> Optional[str]:
    if _get_kimi_message_field(message, "role") != "tool":
        return None
    tool_call_id = _get_kimi_message_field(message, "tool_call_id")
    if not isinstance(tool_call_id, str) or not tool_call_id.strip():
        raise ValueError(
            "Kimi Code continuation history contains a tool result without a " "valid tool_call_id."
        )
    return tool_call_id


def _format_kimi_tool_call_ids(call_ids: set[str]) -> str:
    return ", ".join(repr(call_id) for call_id in sorted(call_ids))


def _raise_kimi_open_tool_results(
    messages: list[Any],
    start_index: int,
    pending_ids: set[str],
) -> None:
    """Reject a still-open tool turn without moving later results."""

    for message in messages[start_index:]:
        tool_call_id = _kimi_tool_result_call_id(message)
        if tool_call_id in pending_ids:
            raise ValueError(
                "Kimi Code continuation history cannot represent an intervening turn "
                "before tool results for "
                f"tool_call_id(s): {_format_kimi_tool_call_ids(pending_ids)}."
            )
    raise ValueError(
        "Kimi Code continuation history is missing tool results for "
        f"tool_call_id(s): {_format_kimi_tool_call_ids(pending_ids)}."
    )


def _normalize_kimi_tool_result_adjacency(messages: list[Any]) -> list[Any]:
    """Keep representable tool-result chronology unchanged.

    Adjacent results stay in their existing order. Unknown, duplicate, missing,
    and intervening-turn histories raise instead of being rewritten.
    """

    assistant_call_ids_by_index: dict[int, list[str]] = {}
    assistant_call_ids: set[str] = set()
    for index, message in enumerate(messages):
        call_ids = _kimi_assistant_tool_call_ids(message)
        if not call_ids:
            continue
        for call_id in call_ids:
            if call_id in assistant_call_ids:
                raise ValueError(
                    "Kimi Code continuation history contains duplicate assistant " f"tool_call_id {call_id!r}."
                )
            assistant_call_ids.add(call_id)
        assistant_call_ids_by_index[index] = call_ids

    pending_ids: set[str] = set()
    seen_result_ids: set[str] = set()
    for index, message in enumerate(messages):
        if index in assistant_call_ids_by_index:
            if pending_ids:
                _raise_kimi_open_tool_results(messages, index, pending_ids)
            pending_ids = set(assistant_call_ids_by_index[index])
            continue

        tool_call_id = _kimi_tool_result_call_id(message)
        if tool_call_id is None:
            if pending_ids:
                _raise_kimi_open_tool_results(messages, index, pending_ids)
            continue
        if tool_call_id not in assistant_call_ids:
            raise ValueError(
                "Kimi Code continuation history contains a tool result for unknown "
                f"tool_call_id {tool_call_id!r}."
            )
        if tool_call_id in seen_result_ids:
            raise ValueError(
                "Kimi Code continuation history contains duplicate tool results for "
                f"tool_call_id {tool_call_id!r}."
            )
        if tool_call_id not in pending_ids:
            raise ValueError(
                "Kimi Code continuation history cannot represent an intervening turn "
                f"before the tool result for tool_call_id {tool_call_id!r}."
            )
        pending_ids.remove(tool_call_id)
        seen_result_ids.add(tool_call_id)

    if pending_ids:
        raise ValueError(
            "Kimi Code continuation history is missing tool results for "
            f"tool_call_id(s): {_format_kimi_tool_call_ids(pending_ids)}."
        )
    return messages


def _clone_kimi_stream_chunk(chunk: Any) -> Any:
    model_copy = getattr(chunk, "model_copy", None)
    if callable(model_copy):
        return model_copy(deep=True)
    copy_method = getattr(chunk, "copy", None)
    if callable(copy_method):
        return copy_method(deep=True)
    return deepcopy(chunk)


def _split_kimi_anthropic_stream_chunk(chunk: Any) -> tuple[Any, ...]:
    """Separate Kimi reasoning/text/tool deltas for the shared Anthropic wrapper."""

    choices = getattr(chunk, "choices", None)
    if not isinstance(choices, list) or len(choices) != 1:
        return (chunk,)
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return (chunk,)

    reasoning_content = getattr(delta, "reasoning_content", None)
    text_content = getattr(delta, "content", None)
    tool_calls = getattr(delta, "tool_calls", None)
    has_reasoning = isinstance(reasoning_content, str) and bool(reasoning_content)
    has_text = isinstance(text_content, str) and bool(text_content)
    has_tools = isinstance(tool_calls, list) and bool(tool_calls)
    if sum((has_reasoning, has_text, has_tools)) <= 1:
        return (chunk,)

    split_chunks: list[Any] = []
    if has_reasoning:
        reasoning_chunk = _clone_kimi_stream_chunk(chunk)
        reasoning_delta = reasoning_chunk.choices[0].delta
        reasoning_delta.content = None
        reasoning_delta.tool_calls = None
        split_chunks.append(reasoning_chunk)
    if has_text:
        text_chunk = _clone_kimi_stream_chunk(chunk)
        text_delta = text_chunk.choices[0].delta
        text_delta.reasoning_content = None
        text_delta.thinking_blocks = None
        text_delta.tool_calls = None
        split_chunks.append(text_chunk)
    if has_tools:
        tool_chunk = _clone_kimi_stream_chunk(chunk)
        tool_delta = tool_chunk.choices[0].delta
        tool_delta.reasoning_content = None
        tool_delta.thinking_blocks = None
        tool_delta.content = None
        split_chunks.append(tool_chunk)

    for index, split_chunk in enumerate(split_chunks):
        if index:
            split_chunk.choices[0].delta.role = None
        if index < len(split_chunks) - 1:
            split_chunk.choices[0].finish_reason = None
            if hasattr(split_chunk, "usage"):
                split_chunk.usage = None
    return tuple(split_chunks)


def _kimi_anthropic_stream_block_type(chunk: Any) -> Optional[str]:
    choices = getattr(chunk, "choices", None)
    if not isinstance(choices, list) or len(choices) != 1:
        return None
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return None
    tool_calls = getattr(delta, "tool_calls", None)
    if isinstance(tool_calls, list) and tool_calls:
        return "tool_use"
    thinking_blocks = getattr(delta, "thinking_blocks", None)
    reasoning_content = getattr(delta, "reasoning_content", None)
    if (isinstance(thinking_blocks, list) and thinking_blocks) or (
        isinstance(reasoning_content, str) and reasoning_content
    ):
        return "thinking"
    content = getattr(delta, "content", None)
    if isinstance(content, str) and content:
        return "text"
    return None


def _build_kimi_anthropic_stream_transition_chunk(chunk: Any, *, block_type: str) -> Any:
    transition_chunk = _clone_kimi_stream_chunk(chunk)
    transition_choice = transition_chunk.choices[0]
    transition_delta = transition_choice.delta
    transition_delta.content = None
    transition_delta.reasoning_content = None
    transition_delta.tool_calls = None
    transition_delta.role = None
    transition_delta.thinking_blocks = (
        [{"type": "thinking", "thinking": "", "signature": ""}] if block_type == "thinking" else None
    )
    transition_choice.finish_reason = None
    if hasattr(transition_chunk, "usage"):
        transition_chunk.usage = None
    return transition_chunk


async def normalize_anthropic_kimi_completion_stream(
    completion_stream: Any,
) -> AsyncIterator[Any]:
    """Preserve all combined Kimi deltas before shared Anthropic SSE conversion."""

    current_block_type: Optional[str] = None
    try:
        async for chunk in completion_stream:
            for normalized_chunk in _split_kimi_anthropic_stream_chunk(chunk):
                block_type = _kimi_anthropic_stream_block_type(normalized_chunk)
                if (
                    block_type in {"text", "thinking"}
                    and current_block_type is not None
                    and block_type != current_block_type
                ):
                    yield _build_kimi_anthropic_stream_transition_chunk(
                        normalized_chunk,
                        block_type=block_type,
                    )
                yield normalized_chunk
                if block_type is not None:
                    current_block_type = block_type
    finally:
        close_fn = getattr(completion_stream, "aclose", None)
        if not callable(close_fn):
            close_fn = getattr(completion_stream, "close", None)
        if callable(close_fn):
            with suppress(Exception):
                close_result = close_fn()
                if isawaitable(close_result):
                    await close_result


def _classify_kimi_adapter_failure(
    exc: Exception,
    *,
    adapter_model: str,
) -> dict[str, object]:
    """Return only the safe managed-Kimi classifier fields."""

    metadata = classify_kimi_code_exception(
        exc,
        upstream_id=adapter_model,
        endpoint=KimiCodeManagedEndpoint.CHAT_COMPLETIONS,
    )
    return metadata.to_safe_metadata()


def _handle_kimi_adapter_exception(
    exc: Exception,
    *,
    adapter_model: str,
    use_alias_candidate_probe: bool,
) -> None:
    """Preserve alias metadata while bounding direct managed-auth failures."""

    metadata = _classify_kimi_adapter_failure(
        exc,
        adapter_model=adapter_model,
    )
    if use_alias_candidate_probe:
        if (
            metadata.get("kind") == "malformed"
            and metadata.get("status_code") in {400, 422}
        ):
            setattr(
                exc,
                "detail",
                {
                    "error": {
                        "message": "Managed Kimi Code rejected the request shape.",
                        "type": "invalid_request_error",
                        "code": "kimi_code_invalid_request",
                    }
                },
            )
        setattr(exc, "kimi_code_probe_failure_metadata", metadata)
        return
    if (
        metadata.get("kind") == "malformed"
        and metadata.get("status_code") in {400, 422}
    ):
        raise HTTPException(
            status_code=int(cast(int, metadata["status_code"])),
            detail={
                "error": {
                    "message": "Managed Kimi Code rejected the request shape.",
                    "type": "invalid_request_error",
                    "code": "kimi_code_invalid_request",
                }
            },
        ) from exc
    if (
        metadata.get("kind") == "refresh_required_auth"
        and metadata.get("scope") == "managed_account"
    ):
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": (
                        "Managed Kimi Code authentication requires the shared "
                        "credential to be refreshed."
                    ),
                    "type": "authentication_error",
                    "code": "kimi_code_auth_refresh_required",
                }
            },
        ) from exc
    if (
        metadata.get("kind") == "quota"
        and metadata.get("scope") == "managed_account"
    ):
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "message": "Managed Kimi Code usage quota is exhausted.",
                    "type": "rate_limit_error",
                    "code": "kimi_code_quota_exhausted",
                }
            },
        ) from exc


def _validated_kimi_responses_output_limit(value: Any) -> Optional[int]:
    """Return a caller Responses output cap, or None when the caller set none.

    Missing and JSON null are absent caps. A limit of one is preserved.
    Every other value is rejected before conversion.
    """

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            "Kimi Code max_output_tokens must be an integer greater than or equal to 1."
        )
    return value


def _capture_kimi_responses_output_limit(
    request_body: dict[str, Any],
) -> Optional[int]:
    if "max_output_tokens" not in request_body:
        return None
    return _validated_kimi_responses_output_limit(request_body.get("max_output_tokens"))


def _store_final_request_prefix(
    litellm_metadata: dict[str, Any],
    request_input: Any,
    messages: Any,
    tools: Any = None,
    model: Any = None,
) -> None:
    """Store closed prefix types and fingerprints, never the items.

    Codex bodies carry ``input``. Chat-completion egress carries
    ``messages``; the shared helper still reads ``input``. Outbound
    ``tools`` and ``model`` are digested with the messages.
    """
    source = request_input if isinstance(request_input, list) else messages
    if not isinstance(source, list):
        return
    body: dict[str, Any] = {"input": source}
    if isinstance(tools, list) and tools:
        body["tools"] = tools
    if isinstance(model, str) and model.strip():
        body["model"] = model
    evidence = _prefix_evidence(body)
    for key in (
        "prefix_item_types",
        "prefix_item_fingerprints",
        "prefix_truncated",
        "model_digest",
        "tools_digest",
    ):
        if key in evidence:
            litellm_metadata[key] = evidence[key]


def _drop_inbound_prompt_cache_key(
    responses_api_request: dict[str, Any],
    completion_kwargs: dict[str, Any],
    litellm_metadata: dict[str, Any],
) -> None:
    """Drop the Codex prompt_cache_key before Kimi egress.

    Direct chat callers may still pass the key as a chat param. This only
    removes the Responses-ingress key, and records presence without the value.
    """
    inbound_key = responses_api_request.pop("prompt_cache_key", None)
    completion_kwargs.pop("prompt_cache_key", None)
    inbound_present = isinstance(inbound_key, str) and bool(inbound_key.strip())
    litellm_metadata["prompt_cache_key_present_at_ingress"] = inbound_present
    litellm_metadata["prompt_cache_key_present_on_final_provider_body"] = False


def _apply_kimi_responses_output_limit(
    completion_kwargs: dict[str, Any],
    output_limit: Optional[int],
) -> None:
    """Keep the current request cap and drop obsolete token-limit fields."""

    completion_kwargs.pop("max_output_tokens", None)
    completion_kwargs.pop("max_tokens", None)
    if output_limit is None:
        completion_kwargs.pop("max_completion_tokens", None)
        return
    completion_kwargs["max_completion_tokens"] = output_limit


async def prepare_codex_kimi_chat_completions_adapter_route(
    *,
    request: object,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> adapter_driver.CompletionAdapterRoutePlan:
    """Translate OpenAI Responses ingress to managed Kimi chat completions."""

    _ = request
    upstream_model, forced_effort = _resolve_adapter_selection(adapter_model)
    config = adapter_config.CODEX_KIMI_CHAT_COMPLETIONS
    prepared_request_body, task_payload_changes = (
        _restore_kimi_codex_agent_message_payloads(prepared_request_body)
    )
    request_body = _add_adapter_metadata(
        request_body=prepared_request_body,
        config=config,
        adapter_key=adapter_model,
        upstream_model=upstream_model,
        ingress="codex",
    )
    if task_payload_changes:
        task_payload_metadata = dict(request_body.get("litellm_metadata") or {})
        tags = list(task_payload_metadata.get("tags") or [])
        tag = "codex-kimi-agent-task-payload-normalized"
        if tag not in tags:
            tags.append(tag)
        task_payload_metadata["tags"] = tags
        task_payload_metadata.update(task_payload_changes)
        request_body["litellm_metadata"] = task_payload_metadata
    output_limit = _capture_kimi_responses_output_limit(request_body)
    request_body.pop("max_output_tokens", None)
    request_input = request_body.get("input", "")
    responses_api_request = cast(
        ResponsesAPIOptionalRequestParams,
        {key: value for key, value in request_body.items() if key not in {"input", "model", "litellm_metadata"}},
    )
    responses_api_request.pop("max_output_tokens", None)
    litellm_metadata = dict(request_body.get("litellm_metadata") or {})
    completion_kwargs = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=upstream_model,
        input=request_input,
        responses_api_request=responses_api_request,
        custom_llm_provider="kimi_code",
        stream=bool(request_body.get("stream")),
        metadata=litellm_metadata,
    )
    _drop_inbound_prompt_cache_key(
        responses_api_request,
        completion_kwargs,
        litellm_metadata,
    )
    completion_kwargs["metadata"] = litellm_metadata
    completion_kwargs["custom_llm_provider"] = "kimi_code"
    completion_kwargs["num_retries"] = 0
    previous_response_id = responses_api_request.get("previous_response_id")
    if isinstance(previous_response_id, str) and previous_response_id:
        completion_kwargs = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id=previous_response_id,
            litellm_completion_request=completion_kwargs,
        )
    _apply_kimi_responses_output_limit(completion_kwargs, output_limit)
    messages = completion_kwargs.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Kimi Code request history must contain a messages list.")
    try:
        normalized_messages = _normalize_kimi_tool_result_adjacency(messages)
    except ValueError as exc:
        error = HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "kimi_code_invalid_tool_result_history",
                    "param": "input",
                }
            },
        )
        setattr(error, "attempted_provider_call", False)
        raise error from exc
    normalized_messages, sanitization_changes = _sanitize_kimi_chat_messages(
        normalized_messages
    )
    completion_kwargs["messages"] = normalized_messages
    _store_final_request_prefix(
        litellm_metadata,
        None,
        normalized_messages,
        tools=completion_kwargs.get("tools"),
        model=completion_kwargs.get("model"),
    )
    request_body["litellm_metadata"] = litellm_metadata
    completion_kwargs["metadata"] = litellm_metadata
    if sanitization_changes:
        litellm_metadata.update(sanitization_changes)
        request_body["litellm_metadata"] = litellm_metadata
        completion_kwargs["metadata"] = litellm_metadata
    _apply_kimi_reasoning_effort(
        request_body=request_body,
        upstream_model=upstream_model,
        forced_effort=forced_effort,
        completion_kwargs=completion_kwargs,
    )
    request_body["litellm_metadata"] = litellm_metadata
    _reject_incompatible_kimi_named_tool_choice(
        completion_kwargs=completion_kwargs,
        upstream_model=upstream_model,
        original_tool_choice=request_body.get("tool_choice"),
    )

    def handle_exception(exc: Exception) -> None:
        _handle_kimi_adapter_exception(
            exc,
            adapter_model=upstream_model,
            use_alias_candidate_probe=use_alias_candidate_probe,
        )

    contract = _resolve_kimi_contract_or_fail()
    return adapter_driver.CompletionAdapterRoutePlan(
        config=config,
        prepared_request_body=request_body,
        target_url=resolve_endpoint_url(contract, "chat_completions"),
        api_key=KIMI_CODE_MANAGED_CREDENTIAL_SENTINEL,
        api_base=contract.base_url if contract is not None else KIMI_NATIVE_BASE_URL,
        client_requested_stream=bool(request_body.get("stream")),
        perform_kwargs={
            "completion_kwargs": completion_kwargs,
            "request_input": request_input,
            "responses_api_request": responses_api_request,
            "litellm_metadata": litellm_metadata,
            "upstream_model": upstream_model,
        },
        handle_exception=handle_exception,
    )


async def prepare_anthropic_kimi_chat_completions_adapter_route(
    *,
    request: object,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> adapter_driver.CompletionAdapterRoutePlan:
    """Prepare Anthropic Messages ingress for the shared completion adapter."""

    _ = request
    upstream_model, forced_effort = _resolve_adapter_selection(adapter_model)
    config = adapter_config.ANTHROPIC_KIMI_CHAT_COMPLETIONS
    request_body = _add_adapter_metadata(
        request_body=prepared_request_body,
        config=config,
        adapter_key=adapter_model,
        upstream_model=upstream_model,
        ingress="anthropic",
    )
    # K2.7 is always-thinking but has no explicit K3 effort control. Removing
    # the source thinking request prevents the shared transformer from
    # synthesizing an unsupported `reasoning_effort`.
    if not is_k3_model_id(upstream_model) or forced_effort is not None:
        request_body.pop("thinking", None)

    def handle_exception(exc: Exception) -> None:
        _handle_kimi_adapter_exception(
            exc,
            adapter_model=upstream_model,
            use_alias_candidate_probe=use_alias_candidate_probe,
        )

    extra_handler_kwargs: dict[str, Any] = {}
    extra_handler_kwargs["num_retries"] = 0
    if forced_effort is not None:
        extra_handler_kwargs["reasoning_effort"] = forced_effort
    parallel_tool_calls = request_body.get("parallel_tool_calls")
    if isinstance(parallel_tool_calls, bool):
        extra_handler_kwargs["parallel_tool_calls"] = parallel_tool_calls

    contract = _resolve_kimi_contract_or_fail()
    return adapter_driver.CompletionAdapterRoutePlan(
        config=config,
        prepared_request_body=request_body,
        target_url=resolve_endpoint_url(contract, "chat_completions"),
        api_key=KIMI_CODE_MANAGED_CREDENTIAL_SENTINEL,
        api_base=contract.base_url if contract is not None else KIMI_NATIVE_BASE_URL,
        client_requested_stream=bool(request_body.get("stream")),
        perform_kwargs={
            "custom_llm_provider": "kimi_code",
            "model_for_upstream": upstream_model,
            "extra_handler_kwargs": extra_handler_kwargs,
            "completion_stream_normalizer": normalize_anthropic_kimi_completion_stream,
        },
        handle_exception=handle_exception,
    )
