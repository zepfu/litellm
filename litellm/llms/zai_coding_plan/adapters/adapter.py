"""OpenAI Responses ingress for Z.AI Coding Plan chat completions."""

from __future__ import annotations

from typing import Any, Iterable, Optional, cast

from litellm.integrations.aawm_session_history.grok_prompt_cache import (
    _digest,
    _prefix_evidence,
)
from litellm.llms.zai_coding_plan.chat.transformation import (
    ZAI_CODING_PLAN_API_BASE,
    ZAI_CODING_PLAN_CHAT_COMPLETIONS_URL,
    ZAICodingPlanChatConfig,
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

ZAI_CODING_PLAN_CREDENTIAL_SENTINEL = "canonical-zai-coding-plan-credential"
_ZAI_CODING_PLAN_SUPPORTED_TOOL_TYPES = frozenset({"function"})


def _zai_coding_plan_tool_type(tool: Any) -> str:
    if isinstance(tool, dict):
        tool_type = tool.get("type")
        if isinstance(tool_type, str) and tool_type.strip():
            return tool_type.strip()
    return "unknown"


def _zai_coding_plan_tool_name(tool: Any) -> Optional[str]:
    if not isinstance(tool, dict):
        return None
    for key in ("name", "tool_name", "server_label"):
        value = tool.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    function = tool.get("function")
    if isinstance(function, dict):
        value = function.get("name")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _zai_coding_plan_tool_choice_references_removed_tool(
    tool_choice: Any,
    removed_tools: list[dict[str, Any]],
) -> bool:
    removed_types = {
        item["type"]
        for item in removed_tools
        if isinstance(item.get("type"), str)
    }
    removed_names = {
        item["name"]
        for item in removed_tools
        if isinstance(item.get("name"), str)
    }
    candidates: list[Any] = []
    if isinstance(tool_choice, str):
        candidates.append(tool_choice)
    elif isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        if isinstance(choice_type, str) and choice_type.strip() == "function":
            return False
        candidates.extend(
            [
                tool_choice.get("name"),
                tool_choice.get("tool_name"),
                choice_type,
            ]
        )
        function = tool_choice.get("function")
        if isinstance(function, dict):
            candidates.append(function.get("name"))
    return any(
        isinstance(candidate, str)
        and candidate.strip() in removed_types | removed_names
        for candidate in candidates
    )


def _filter_zai_coding_plan_tools(
    request_body: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], Optional[Any]]:
    """Keep only tool definitions accepted by Z.AI chat completions."""

    tools = request_body.get("tools")
    if not isinstance(tools, list):
        return request_body, [], None

    retained_tools: list[Any] = []
    removed_tools: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        tool_type = _zai_coding_plan_tool_type(tool)
        if tool_type in _ZAI_CODING_PLAN_SUPPORTED_TOOL_TYPES:
            retained_tools.append(tool)
            continue

        removed_tool: dict[str, Any] = {
            "index": index,
            "type": tool_type,
        }
        tool_name = _zai_coding_plan_tool_name(tool)
        if tool_name is not None:
            removed_tool["name"] = tool_name
        removed_tools.append(removed_tool)

    if not removed_tools:
        return request_body, [], None

    updated_body = dict(request_body)
    if retained_tools:
        updated_body["tools"] = retained_tools
    else:
        updated_body.pop("tools", None)

    removed_tool_choice = None
    if "tool_choice" in updated_body and (
        not retained_tools
        or _zai_coding_plan_tool_choice_references_removed_tool(
            updated_body.get("tool_choice"),
            removed_tools,
        )
    ):
        removed_tool_choice = updated_body.pop("tool_choice", None)
    return updated_body, removed_tools, removed_tool_choice


def _add_zai_coding_plan_tool_filter_metadata(
    request_body: dict[str, Any],
    *,
    removed_tools: list[dict[str, Any]],
    removed_tool_choice: Optional[Any],
) -> dict[str, Any]:
    if not removed_tools:
        return request_body

    metadata = dict(request_body.get("litellm_metadata") or {})
    tags = list(metadata.get("tags") or [])
    if "zai-coding-plan-unsupported-tools-removed" not in tags:
        tags.append("zai-coding-plan-unsupported-tools-removed")
    spans = list(metadata.get("langfuse_spans") or [])
    removed_types = sorted(
        {
            item["type"]
            for item in removed_tools
            if isinstance(item.get("type"), str)
        }
    )
    removed_names = sorted(
        {
            item["name"]
            for item in removed_tools
            if isinstance(item.get("name"), str)
        }
    )
    spans.append(
        {
            "name": "zai_coding_plan.unsupported_tool_removed",
            "metadata": {
                "removed_count": len(removed_tools),
                "removed_tool_types": removed_types,
                "removed_tool_names": removed_names,
                "allowed_tool_types": sorted(
                    _ZAI_CODING_PLAN_SUPPORTED_TOOL_TYPES
                ),
            },
        }
    )
    metadata.update(
        {
            "tags": tags,
            "langfuse_spans": spans,
            "zai_coding_plan_removed_unsupported_tool_count": len(removed_tools),
            "zai_coding_plan_removed_unsupported_tool_types": removed_types,
            "zai_coding_plan_removed_unsupported_tool_names": removed_names,
            "zai_coding_plan_removed_unsupported_tools": removed_tools,
            "zai_coding_plan_supported_tool_types": sorted(
                _ZAI_CODING_PLAN_SUPPORTED_TOOL_TYPES
            ),
        }
    )
    if removed_tool_choice is not None:
        metadata["zai_coding_plan_removed_unsupported_tool_choice"] = (
            removed_tool_choice
        )
    updated_body = dict(request_body)
    updated_body["litellm_metadata"] = metadata
    return updated_body


def normalize_zai_coding_plan_adapter_model_name(
    model: Any,
    *,
    allowed_models: Iterable[str] = (),
) -> Optional[str]:
    """Normalize canonical `zai_coding_plan/<model-id>` direct routes."""

    _ = allowed_models
    return policy.normalize_zai_coding_plan_adapter_model_name(model)


def _resolve_upstream_model(adapter_model: str) -> str:
    normalized = policy.normalize_zai_coding_plan_adapter_model_name(adapter_model)
    if normalized is None:
        raise ValueError(f"Unsupported Z.AI Coding Plan adapter model {adapter_model!r}.")
    return normalized.removeprefix("zai_coding_plan/")


def normalize_zai_coding_plan_custom_tool_outputs(
    request_body: dict[str, Any],
) -> dict[str, Any]:
    """Convert Codex custom-tool results to the function-tool wire shape."""

    input_items = request_body.get("input")
    if not isinstance(input_items, list):
        return request_body

    changed = False
    updated_items: list[Any] = []
    for item in input_items:
        if (
            isinstance(item, dict)
            and item.get("type") == "custom_tool_call_output"
            and isinstance(item.get("call_id"), str)
            and item["call_id"].strip()
        ):
            updated_item = dict(item)
            updated_item["type"] = "function_call_output"
            updated_items.append(updated_item)
            changed = True
        else:
            updated_items.append(item)
    if not changed:
        return request_body
    updated_body = dict(request_body)
    updated_body["input"] = updated_items
    return updated_body


def _add_adapter_metadata(
    *,
    request_body: dict[str, Any],
    config: adapter_config.AnthropicCompletionAdapterConfig,
    adapter_model: str,
    upstream_model: str,
    ingress: str,
) -> dict[str, Any]:
    updated_body = dict(request_body)
    metadata = dict(updated_body.get("litellm_metadata") or {})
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
                "requested_model": request_body.get("model"),
                "adapter_model": adapter_model,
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
            "zai_coding_plan_adapter_model": adapter_model,
            "zai_coding_plan_upstream_model": upstream_model,
            "zai_coding_plan_api_base": ZAI_CODING_PLAN_API_BASE,
            "billing_mode": "zai_coding_plan_subscription",
            "actual_invoice_cost_known": False,
            "reference_cost_kind": "provider_subscription_no_public_per_token_rate",
            f"{ingress}_adapter_model": adapter_model,
            f"{ingress}_adapter_original_model": request_body.get("model"),
            f"{ingress}_adapter_target_endpoint": config.target_endpoint_label,
        }
    )
    updated_body["litellm_metadata"] = metadata
    return updated_body


def _restore_codex_agent_message_payloads(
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
        "zai_coding_plan_codex_agent_task_payload_normalized": True,
    }


def _store_final_request_prefix(
    litellm_metadata: dict[str, Any],
    request_input: Any,
    messages: Any,
    tools: Any = None,
    model: Any = None,
    reasoning_effort: Any = None,
) -> None:
    """Store closed prefix types and fingerprints, never the items.

    Codex bodies carry ``input``. Chat-completion egress carries
    ``messages``; the shared helper still reads ``input``. Outbound
    ``tools`` and ``model`` are digested with the messages so a changed
    tool set does not leave the fingerprints identical.
    """
    source = request_input if isinstance(request_input, list) else messages
    if not isinstance(source, list):
        return
    body: dict[str, Any] = {"input": source}
    if isinstance(tools, list) and tools:
        body["tools"] = tools
    if isinstance(model, str) and model.strip():
        body["model"] = model
    if isinstance(reasoning_effort, str) and reasoning_effort.strip():
        body["reasoning_effort"] = reasoning_effort.strip()
    evidence = _prefix_evidence(body)
    for key in (
        "prefix_item_types",
        "prefix_item_fingerprints",
        "prefix_truncated",
        "model_digest",
        "tools_digest",
        "reasoning_effort_digest",
    ):
        if key in evidence:
            litellm_metadata[key] = evidence[key]


def _drop_inbound_prompt_cache_key(
    responses_api_request: dict[str, Any],
    completion_kwargs: dict[str, Any],
    litellm_metadata: dict[str, Any],
) -> None:
    """Drop the Codex prompt_cache_key before Z.AI egress.

    Direct chat callers may still pass the key as a chat param. This only
    removes the Responses-ingress key, and records presence without the value.
    """
    inbound_key = responses_api_request.pop("prompt_cache_key", None)
    completion_kwargs.pop("prompt_cache_key", None)
    inbound_present = isinstance(inbound_key, str) and bool(inbound_key.strip())
    litellm_metadata["prompt_cache_key_present_at_ingress"] = inbound_present
    litellm_metadata["prompt_cache_key_present_on_final_provider_body"] = False


def _apply_coding_plan_reasoning_effort(
    *,
    request_body: dict[str, Any],
    completion_kwargs: dict[str, Any],
) -> None:
    reasoning_effort = completion_kwargs.get("reasoning_effort")
    if reasoning_effort is None:
        reasoning_effort = request_body.get("reasoning_effort")
    if reasoning_effort is None:
        reasoning = request_body.get("reasoning")
        if isinstance(reasoning, dict):
            reasoning_effort = reasoning.get("effort")
    if reasoning_effort is None:
        return
    completion_kwargs["reasoning_effort"] = (
        ZAICodingPlanChatConfig._map_reasoning_effort(reasoning_effort)
    )


async def prepare_codex_zai_coding_plan_adapter_route(
    *,
    request: object,
    prepared_request_body: dict[str, Any],
    adapter_model: str,
    use_alias_candidate_probe: bool = False,
) -> adapter_driver.CompletionAdapterRoutePlan:
    """Translate OpenAI Responses ingress to Coding Plan chat completions."""

    _ = request, use_alias_candidate_probe
    upstream_model = _resolve_upstream_model(adapter_model)
    config = adapter_config.CODEX_ZAI_CODING_PLAN
    (
        prepared_request_body,
        removed_tools,
        removed_tool_choice,
    ) = _filter_zai_coding_plan_tools(prepared_request_body)
    prepared_request_body, task_payload_changes = _restore_codex_agent_message_payloads(
        prepared_request_body
    )
    request_body = _add_adapter_metadata(
        request_body=prepared_request_body,
        config=config,
        adapter_model=adapter_model,
        upstream_model=upstream_model,
        ingress="codex",
    )
    request_body = _add_zai_coding_plan_tool_filter_metadata(
        request_body,
        removed_tools=removed_tools,
        removed_tool_choice=removed_tool_choice,
    )
    if task_payload_changes:
        metadata = dict(request_body.get("litellm_metadata") or {})
        metadata.update(task_payload_changes)
        request_body["litellm_metadata"] = metadata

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
    completion_kwargs = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=upstream_model,
        input=request_input,
        responses_api_request=responses_api_request,
        custom_llm_provider="zai_coding_plan",
        stream=bool(request_body.get("stream")),
        metadata=litellm_metadata,
    )
    _drop_inbound_prompt_cache_key(
        responses_api_request,
        completion_kwargs,
        litellm_metadata,
    )
    request_body["litellm_metadata"] = litellm_metadata
    completion_kwargs.update(
        {
            "metadata": litellm_metadata,
            "custom_llm_provider": "zai_coding_plan",
            "num_retries": 0,
        }
    )
    _apply_coding_plan_reasoning_effort(
        request_body=request_body,
        completion_kwargs=completion_kwargs,
    )
    mapped_effort = completion_kwargs.get("reasoning_effort")
    if isinstance(mapped_effort, str) and mapped_effort.strip():
        litellm_metadata["reasoning_effort_digest"] = _digest(mapped_effort.strip())
        request_body["litellm_metadata"] = litellm_metadata
        completion_kwargs["metadata"] = litellm_metadata
    previous_response_id = responses_api_request.get("previous_response_id")
    if isinstance(previous_response_id, str) and previous_response_id:
        completion_kwargs = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id=previous_response_id,
            litellm_completion_request=completion_kwargs,
        )
    # History is prepended above. Digest the messages that will be sent,
    # not the inbound input that existed before reconstruction.
    _store_final_request_prefix(
        litellm_metadata,
        None,
        completion_kwargs.get("messages"),
        tools=completion_kwargs.get("tools"),
        model=completion_kwargs.get("model"),
        reasoning_effort=completion_kwargs.get("reasoning_effort"),
    )
    request_body["litellm_metadata"] = litellm_metadata
    completion_kwargs.pop("metadata", None)

    return adapter_driver.CompletionAdapterRoutePlan(
        config=config,
        prepared_request_body=request_body,
        target_url=ZAI_CODING_PLAN_CHAT_COMPLETIONS_URL,
        api_key=ZAI_CODING_PLAN_CREDENTIAL_SENTINEL,
        api_base=ZAI_CODING_PLAN_API_BASE,
        client_requested_stream=bool(request_body.get("stream")),
        perform_kwargs={
            "completion_kwargs": completion_kwargs,
            "request_input": request_input,
            "responses_api_request": responses_api_request,
            "litellm_metadata": litellm_metadata,
            "upstream_model": upstream_model,
        },
    )
