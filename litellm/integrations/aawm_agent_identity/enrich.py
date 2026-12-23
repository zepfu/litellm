"""Enrichment orchestrators, worker-context exhaustion, usage breakout, thinking/signature decoding.

Behavior-preserving Wave A4B extraction from the identity package
``__init__``. This is the high-fan-in module that moves last within A4B.
Function bodies resolve free names through the identity host namespace
after :func:`install` rebinds ``__globals__`` (record.py contract), so
module-level imports of identity helpers are intentionally absent here."""

import base64
import hashlib
from datetime import datetime, timezone
from functools import lru_cache
from types import FunctionType as _FunctionType
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from litellm._logging import verbose_logger

if TYPE_CHECKING:

    def _clean_non_empty_string(value: Any) -> Optional[str]: ...

    def _coerce_mapping(value: Any) -> Dict[str, Any]: ...

    def _content_to_text(value: Any) -> str: ...

    def _ensure_mutable_headers(kwargs: Dict[str, Any]) -> dict: ...

    def _ensure_mutable_metadata(kwargs: Dict[str, Any]) -> Dict[str, Any]: ...

    def _enrich_provider_cache_metadata(kwargs: Dict[str, Any], result: Any) -> None: ...

    def _enrich_session_runtime_identity_metadata(kwargs: Dict[str, Any]) -> None: ...

    def _enrich_token_count_usage_metadata(kwargs: Dict[str, Any], result: Any) -> None: ...

    def _extract_agent_context(kwargs: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]: ...

    def _extract_agent_context_from_text(text: str) -> Tuple[Optional[str], Optional[str]]: ...

    def _extract_agent_id_from_kwargs(
        kwargs: Dict[str, Any],
        *,
        metadata: Optional[Dict[str, Any]] = None,
        standard_logging_object: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
        tenant_id: Optional[str] = None,
        repository: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]: ...

    def _extract_agent_name(kwargs: Dict[str, Any]) -> str: ...

    def _extract_cache_creation_input_tokens(usage_obj: Any) -> int: ...

    def _extract_cache_read_input_tokens(usage_obj: Any) -> int: ...

    def _extract_first_response_message(result: Any) -> Any: ...

    def _extract_provider_specific_fields(message: Any) -> Dict[str, Any]: ...

    def _extract_reported_reasoning_tokens(usage_obj: Any) -> Optional[int]: ...

    def _extract_repository_identity_from_kwargs(
        kwargs: Dict[str, Any],
        *,
        metadata: Optional[Dict[str, Any]] = None,
        standard_logging_object: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]: ...

    def _extract_response_output_tool_call_info(
        result: Any, standard_logging_object: Optional[Dict[str, Any]] = None
    ) -> Tuple[int, List[str]]: ...

    def _extract_session_id(kwargs: Dict[str, Any]) -> Optional[str]: ...

    def _extract_tenant_identity_from_kwargs(
        kwargs: Dict[str, Any],
        *,
        metadata: Optional[Dict[str, Any]] = None,
        standard_logging_object: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[str], Optional[str]]: ...

    def _extract_tool_call_info(message: Any) -> Tuple[int, List[str]]: ...

    def _extract_usage_object(kwargs: Dict[str, Any], result: Any) -> Any: ...

    def _get_header_value(headers: Any, *names: str) -> Optional[str]: ...

    def _extract_claude_code_version_from_metadata(
        metadata: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[str]]: ...

    def _extract_request_headers_from_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]: ...

    def _is_claude_permission_check_metadata(metadata: Any) -> bool: ...

    def _is_codex_default_agent_context(kwargs: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> bool: ...

    def _is_generic_grok_trace_name(value: Any) -> bool: ...

    def _is_native_grok_passthrough_context(metadata: Dict[str, Any], headers: Dict[str, Any]) -> bool: ...

    def _iter_litellm_metadata_sources(
        kwargs: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> Iterator[Dict[str, Any]]: ...

    def _maybe_get(obj: Any, key: str, default: Any = None) -> Any: ...

    def _merge_tags(metadata: Dict[str, Any], tags_to_add: List[str]) -> None: ...

    def _normalize_tenant_identity(value: Any) -> Optional[str]: ...

    def _append_langfuse_span(
        metadata: Dict[str, Any],
        *,
        name: str,
        span_metadata: Optional[Dict[str, Any]] = None,
        input_data: Any = None,
        output_data: Any = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        diagnostic_call: "tuple[dict[str, Any], Any] | None" = None,
    ) -> None: ...

    def _promote_codex_repository_trace_user_id(
        kwargs: Dict[str, Any],
        metadata: Dict[str, Any],
        headers: Dict[str, Any],
    ) -> None: ...

    def _promote_grok_repository_trace_identity(
        kwargs: Dict[str, Any],
        metadata: Dict[str, Any],
        headers: Dict[str, Any],
    ) -> None: ...

    def _sync_standard_logging_object(kwargs: Dict[str, Any], metadata: Dict[str, Any]) -> None: ...

    def _apply_claude_auto_review_metadata(
        metadata: Dict[str, Any],
        *,
        repository: Optional[str] = None,
        tenant_id: Optional[str] = None,
        source_model: Optional[str] = None,
    ) -> None: ...

    def _enrich_claude_permission_check_metadata(
        kwargs: Dict[str, Any],
        metadata: Dict[str, Any],
        result: Any,
        *,
        standard_logging_object: Optional[Dict[str, Any]] = None,
    ) -> None: ...

    def _extract_claude_auto_review_source_model(
        metadata: Dict[str, Any],
        fallback_model: Optional[str] = None,
    ) -> Optional[str]: ...

_WORKER_CONTEXT_EXHAUSTION_METADATA_KEYS = (
    "worker_context_exhaustion_failure_class",
    "worker_context_exhaustion_failure_reason",
    "worker_context_exhaustion_partial_output_summary",
    "worker_context_exhaustion_changed_paths_hint",
    "worker_context_exhaustion_attempted_patch_scope",
    "worker_context_exhaustion_last_visible_message",
    "worker_context_exhaustion_success",
    "worker_context_exhaustion_completed",
)

_WORKER_CONTEXT_EXHAUSTION_STRING_MAX_LEN = {
    "worker_context_exhaustion_failure_class": 128,
    "worker_context_exhaustion_failure_reason": 512,
    "worker_context_exhaustion_partial_output_summary": 2000,
    "worker_context_exhaustion_changed_paths_hint": 2000,
    "worker_context_exhaustion_attempted_patch_scope": 2000,
    "worker_context_exhaustion_last_visible_message": 2000,
}

_WORKER_CONTEXT_EXHAUSTION_BOOL_KEYS = frozenset(
    {
        "worker_context_exhaustion_success",
        "worker_context_exhaustion_completed",
    }
)

def _extract_reasoning_content(message: Any, thinking_blocks: List[dict]) -> str:
    reasoning_content = _maybe_get(message, "reasoning_content")
    if isinstance(reasoning_content, str):
        return reasoning_content

    thinking_parts: List[str] = []
    for block in thinking_blocks:
        thinking_text = _maybe_get(block, "thinking")
        if isinstance(thinking_text, str) and thinking_text:
            thinking_parts.append(thinking_text)
    return "\n".join(thinking_parts)


def _extract_thinking_blocks(message: Any) -> List[dict]:
    thinking_blocks = _maybe_get(message, "thinking_blocks")
    if not isinstance(thinking_blocks, list):
        provider_specific_fields = _extract_provider_specific_fields(message)
        thinking_blocks = provider_specific_fields.get("thinking_blocks")
    if not isinstance(thinking_blocks, list):
        return []
    return [block for block in thinking_blocks if isinstance(block, dict)]


def _normalize_base64_text(value: str) -> str:
    return "".join(value.split())


def _decode_base64_bytes(value: str) -> bytes:
    normalized_value = _normalize_base64_text(value)
    padding = (-len(normalized_value)) % 4
    if padding:
        normalized_value += "=" * padding
    return base64.b64decode(normalized_value)


def _short_hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()[:12]


def _get_reasoning_state_tags(
    provider_prefix: str,
    reasoning_content: str,
    thinking_blocks: List[dict],
) -> List[str]:
    stripped_reasoning = reasoning_content.strip()
    tags: List[str] = []
    if stripped_reasoning:
        tags.append("reasoning-present")
        tags.append(f"{provider_prefix}-reasoning-present")
    else:
        tags.append("reasoning-empty")
        tags.append(f"{provider_prefix}-reasoning-empty")

    if thinking_blocks:
        tags.append("thinking-blocks-present")
        tags.append(f"{provider_prefix}-thinking-blocks-present")
    else:
        tags.append("thinking-blocks-empty")
        tags.append(f"{provider_prefix}-thinking-blocks-empty")
    return tags


def _extract_claude_experiment_ids(decoded_bytes: bytes) -> List[str]:
    experiment_ids: List[str] = []
    for offset, current_byte in enumerate(decoded_bytes[:-2]):
        if current_byte != 0x32:
            continue
        candidate_length = decoded_bytes[offset + 1]
        candidate_start = offset + 2
        candidate_end = candidate_start + candidate_length
        if candidate_end > len(decoded_bytes):
            continue
        candidate_bytes = decoded_bytes[candidate_start:candidate_end]
        if not all(32 <= byte <= 126 for byte in candidate_bytes):
            continue
        decoded_match = candidate_bytes.decode("ascii", errors="ignore")
        if decoded_match.count("-") < 2:
            continue
        if decoded_match not in experiment_ids:
            experiment_ids.append(decoded_match)

    if experiment_ids:
        return experiment_ids

    for match in _CLAUDE_EXPERIMENT_ID_RE.findall(decoded_bytes):  # type: ignore[name-defined]  # noqa: F821
        decoded_match = match.decode("ascii", errors="ignore")
        if decoded_match.count("-") < 2:
            continue
        if decoded_match not in experiment_ids:
            experiment_ids.append(decoded_match)
    return experiment_ids


def _bound_worker_context_exhaustion_string(
    key: str,
    value: Any,
) -> Optional[str]:
    cleaned = _clean_non_empty_string(value)
    if cleaned is None:
        return None
    max_len = _WORKER_CONTEXT_EXHAUSTION_STRING_MAX_LEN.get(key, 512)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len]
    return cleaned


def _normalize_worker_context_exhaustion_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    return None


def _sanitize_worker_context_exhaustion_metadata(metadata: Dict[str, Any]) -> None:
    """Bound orchestrator worker exhaustion fields; never infer success from LLM output."""
    for key in _WORKER_CONTEXT_EXHAUSTION_METADATA_KEYS:
        if key not in metadata:
            continue
        raw_value = metadata.get(key)
        if key in _WORKER_CONTEXT_EXHAUSTION_BOOL_KEYS:
            normalized_bool = _normalize_worker_context_exhaustion_bool(raw_value)
            if normalized_bool is None:
                metadata.pop(key, None)
            else:
                metadata[key] = normalized_bool
            continue

        if isinstance(raw_value, list):
            bounded_items = []
            for item in raw_value[:50]:
                item_text = _bound_worker_context_exhaustion_string(key, item)
                if item_text is not None:
                    bounded_items.append(item_text)
            if bounded_items:
                metadata[key] = bounded_items
            else:
                metadata.pop(key, None)
            continue

        bounded = _bound_worker_context_exhaustion_string(key, raw_value)
        if bounded is None:
            metadata.pop(key, None)
        else:
            metadata[key] = bounded

    if metadata.get("worker_context_exhaustion_failure_class"):
        metadata["worker_context_exhaustion_success"] = False
        metadata["worker_context_exhaustion_completed"] = False


def _promote_worker_context_exhaustion_metadata(
    kwargs: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    """Copy allowlisted worker exhaustion keys from upstream litellm_metadata without overwriting."""
    for source in _iter_litellm_metadata_sources(kwargs, metadata):
        for key in _WORKER_CONTEXT_EXHAUSTION_METADATA_KEYS:
            if key in metadata:
                continue
            if key not in source:
                continue
            value = source.get(key)
            if value is None:
                continue
            metadata[key] = value
    _sanitize_worker_context_exhaustion_metadata(metadata)


def _is_claude_passthrough_context(kwargs: Dict[str, Any], metadata: Dict[str, Any]) -> bool:
    """True only on concrete Claude Code/CLI signals.

    Deliberately excludes provider/model/route-family matches so generic
    Anthropic API callers with custom trace identity are preserved.
    """
    client_name = str(metadata.get("client_name") or "").strip().lower()
    if client_name in {"claude-cli", "claude-code"}:
        return True

    cc_version, cc_entrypoint = _extract_claude_code_version_from_metadata(metadata)
    if cc_version or (cc_entrypoint and str(cc_entrypoint).strip().lower() in {"cli", "claude-code"}):
        return True

    headers = _extract_request_headers_from_kwargs(kwargs)
    if _get_header_value(headers, "x-claude-code-session-id") is not None:
        return True

    user_agent = _get_header_value(headers, "user-agent", "User-Agent")
    if user_agent and "claude-code" in user_agent.lower():
        return True

    trace_name = str(metadata.get("trace_name") or "").strip().lower()
    if trace_name.startswith("claude-code"):
        return True

    header_trace_name = _get_header_value(headers, "langfuse_trace_name")
    if header_trace_name and header_trace_name.lower().startswith("claude-code"):
        return True

    return False


def _extract_text_agent_context_from_kwargs(kwargs: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Text-derived agent/tenant from request content.

    Mapping sources (agent_name / trace_name) short-circuit
    ``_extract_agent_context`` before message text is read, so a
    synthesized ``claude-code.<agent>`` trace name can drop the richer
    text-derived tenant. This pass reads only message/system/instructions
    text so the tenant can be recovered into metadata before the trace
    name is normalized.
    """
    messages = kwargs.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "system":
                continue
            agent_name, tenant_id = _extract_agent_context_from_text(
                _content_to_text(message.get("content", ""))
            )
            if agent_name:
                return agent_name, tenant_id

    system_direct = kwargs.get("system")
    if system_direct:
        agent_name, tenant_id = _extract_agent_context_from_text(_content_to_text(system_direct))
        if agent_name:
            return agent_name, tenant_id

    payload = kwargs.get("passthrough_logging_payload")
    if isinstance(payload, dict):
        request_body = payload.get("request_body")
        if isinstance(request_body, dict):
            instructions = request_body.get("instructions")
            if instructions:
                agent_name, tenant_id = _extract_agent_context_from_text(
                    _content_to_text(instructions)
                )
                if agent_name:
                    return agent_name, tenant_id

            system = request_body.get("system")
            if system:
                agent_name, tenant_id = _extract_agent_context_from_text(
                    _content_to_text(system)
                )
                if agent_name:
                    return agent_name, tenant_id

            pt_messages = request_body.get("messages")
            if isinstance(pt_messages, list):
                for msg in pt_messages[:3]:
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("role") != "user":
                        continue
                    agent_name, tenant_id = _extract_agent_context_from_text(
                        _content_to_text(msg.get("content", ""))
                    )
                    if agent_name:
                        return agent_name, tenant_id
                    break

    return None, None


def _ensure_text_tenant_identity_in_metadata(
    kwargs: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    """Propagate the text-derived tenant into metadata when absent.

    Without this, ``_extract_agent_context_from_mapping`` short-circuits
    on the synthesized trace name and downstream extraction returns the
    agent without the tenant that the message text supplied.
    """
    _text_agent, text_tenant_id = _extract_text_agent_context_from_kwargs(kwargs)
    tenant_id = _normalize_tenant_identity(text_tenant_id)
    if not tenant_id:
        return
    if _normalize_tenant_identity(
        metadata.get("tenant_id") or metadata.get("aawm_tenant_id") or metadata.get("aawm_claude_project")
    ):
        return
    metadata["tenant_id"] = tenant_id


def _normalize_claude_trace_name_and_header(
    kwargs: Dict[str, Any],
    metadata: Dict[str, Any],
    headers: Dict[str, Any],
    agent_name: str,
) -> None:
    """Normalize Claude-family trace identity before Langfuse reads headers.

    Missing, bare ``claude-code``, or stale non-``claude-code.*`` trace
    names collapse to ``claude-code.<agent_name>``. The
    ``langfuse_trace_name`` header is synchronized so Langfuse does not
    clobber the corrected metadata with a stale value.
    """
    if not _is_claude_passthrough_context(kwargs, metadata):
        return

    _ensure_text_tenant_identity_in_metadata(kwargs, metadata)

    target_trace_name = f"claude-code.{agent_name or _DEFAULT_AGENT}"  # type: ignore[name-defined]  # noqa: F821
    current_trace_name = _clean_non_empty_string(metadata.get("trace_name"))
    if (
        current_trace_name is None
        or current_trace_name == "claude-code"
        or not current_trace_name.startswith("claude-code.")
    ):
        metadata["trace_name"] = target_trace_name
        current_trace_name = target_trace_name

    if headers:
        current_header = _clean_non_empty_string(headers.get("langfuse_trace_name"))
        if current_header != current_trace_name:
            headers["langfuse_trace_name"] = current_trace_name
            verbose_logger.debug(
                "AawmAgentIdentity: synchronized Claude header trace_name to %s",
                current_trace_name,
            )


def _infer_usage_breakout_provider_prefix(kwargs: Dict[str, Any], metadata: Dict[str, Any]) -> Optional[str]:
    route_family = metadata.get("passthrough_route_family")
    if isinstance(route_family, str) and route_family.strip():
        route_family_lower = route_family.lower()
        if route_family_lower == "codex_responses" or route_family_lower.startswith("codex_"):
            return "codex"
        if "gemini" in route_family_lower:
            return "gemini"

    provider = kwargs.get("custom_llm_provider")
    if isinstance(provider, str) and provider.strip():
        provider_lower = provider.lower()
        if provider_lower == "gemini":
            return "gemini"

    model = kwargs.get("model")
    if isinstance(model, str) and model.strip():
        model_lower = model.lower()
        if "gemini" in model_lower:
            return "gemini"
        if "codex" in model_lower:
            return "codex"

    return None


def _enrich_usage_breakout_metadata(kwargs: Dict[str, Any], result: Any) -> None:
    metadata = _ensure_mutable_metadata(kwargs)
    provider_prefix = _infer_usage_breakout_provider_prefix(kwargs, metadata)
    if provider_prefix is None:
        return

    usage_obj = _extract_usage_object(kwargs, result)
    if usage_obj is None:
        return

    reported_reasoning_tokens = _extract_reported_reasoning_tokens(usage_obj)
    reasoning_tokens_source: Optional[str] = None
    cache_read_input_tokens = _extract_cache_read_input_tokens(usage_obj)
    cache_creation_input_tokens = _extract_cache_creation_input_tokens(usage_obj)

    message = _extract_first_response_message(result)
    if reported_reasoning_tokens is not None:
        reasoning_tokens_source = "provider_reported"

    tool_call_count, tool_names = _extract_tool_call_info(message)
    if tool_call_count == 0:
        tool_call_count, tool_names = _extract_response_output_tool_call_info(
            result,
            kwargs.get("standard_logging_object"),
        )

    metadata["usage_cache_read_input_tokens"] = cache_read_input_tokens
    metadata["usage_cache_creation_input_tokens"] = cache_creation_input_tokens
    metadata["usage_tool_call_count"] = tool_call_count
    metadata["usage_tool_names"] = tool_names
    metadata[f"{provider_prefix}_cache_read_input_tokens"] = cache_read_input_tokens
    metadata[f"{provider_prefix}_cache_creation_input_tokens"] = cache_creation_input_tokens
    metadata[f"{provider_prefix}_tool_call_count"] = tool_call_count
    metadata[f"{provider_prefix}_tool_names"] = tool_names

    if reported_reasoning_tokens is not None:
        metadata["usage_reasoning_tokens_reported"] = reported_reasoning_tokens
        metadata["usage_reasoning_tokens_source"] = reasoning_tokens_source or "provider_reported"
        metadata[f"{provider_prefix}_reasoning_tokens_reported"] = reported_reasoning_tokens

    tags_to_add = [f"{provider_prefix}-usage-breakout"]
    if reported_reasoning_tokens is not None:
        tags_to_add.extend(["reasoning-tokens-reported", f"{provider_prefix}-reasoning-tokens-reported"])
    if cache_read_input_tokens > 0:
        tags_to_add.extend(["cache-read-input-tokens", f"{provider_prefix}-cache-read-input-tokens"])
    if cache_creation_input_tokens > 0:
        tags_to_add.extend(
            [
                "cache-creation-input-tokens",
                f"{provider_prefix}-cache-creation-input-tokens",
            ]
        )
    if tool_call_count > 0:
        tags_to_add.extend(["tool-calls-present", f"{provider_prefix}-tool-calls-present"])
    _merge_tags(metadata, tags_to_add)

    _append_langfuse_span(
        metadata,
        name=f"{provider_prefix}.usage_breakout",
        diagnostic_call=(kwargs, result),
        span_metadata={
            "reported_reasoning_tokens": reported_reasoning_tokens,
            "reported_reasoning_tokens_source": reasoning_tokens_source,
            "cache_read_input_tokens": cache_read_input_tokens,
            "cache_creation_input_tokens": cache_creation_input_tokens,
            "tool_call_count": tool_call_count,
            "tool_names": tool_names,
        },
        start_time=datetime.now(timezone.utc),
        end_time=datetime.now(timezone.utc),
    )


def _enrich_claude_thinking_metadata(metadata: Dict[str, Any], message: Any) -> None:
    span_started_at = datetime.now(timezone.utc)
    thinking_blocks = _extract_thinking_blocks(message)
    if not thinking_blocks:
        return
    reasoning_content = _extract_reasoning_content(message, thinking_blocks)

    signatures: List[str] = []
    for block in thinking_blocks:
        if _maybe_get(block, "type") != "thinking":
            continue
        signature = _maybe_get(block, "signature")
        if isinstance(signature, str) and signature.strip():
            signatures.append(signature)

    if not signatures:
        return

    decoded_hashes: List[str] = []
    experiment_ids: List[str] = []
    decode_errors: List[str] = []
    decoded_any = False

    for signature in signatures:
        try:
            decoded_bytes = _decode_base64_bytes(signature)
            decoded_hashes.append(_short_hash(decoded_bytes))
            decoded_any = True
            for experiment_id in _extract_claude_experiment_ids(decoded_bytes):
                if experiment_id not in experiment_ids:
                    experiment_ids.append(experiment_id)
        except Exception as exc:
            decode_errors.append(str(exc))

    metadata["claude_thinking_signature_present"] = len(signatures) > 0
    metadata["claude_thinking_signature_count"] = len(signatures)
    metadata["claude_thinking_signature_hashes"] = decoded_hashes
    metadata["claude_thinking_signature_decoded"] = decoded_any
    metadata["claude_thinking_decode_version"] = "v1"
    metadata["claude_reasoning_content_present"] = bool(reasoning_content.strip())
    metadata["claude_reasoning_content_empty_or_short"] = len(reasoning_content.strip()) < 16
    if experiment_ids:
        metadata["claude_thinking_experiment_ids"] = experiment_ids
        if len(experiment_ids) == 1:
            metadata["claude_thinking_experiment_id"] = experiment_ids[0]
    if decode_errors:
        metadata["claude_thinking_decode_errors"] = decode_errors

    metadata["thinking_signature_present"] = True
    metadata["thinking_signature_decoded"] = decoded_any
    metadata["reasoning_content_present"] = bool(reasoning_content.strip())
    metadata["reasoning_content_empty_or_short"] = len(reasoning_content.strip()) < 16
    metadata["thinking_blocks_present"] = len(thinking_blocks) > 0

    tags_to_add = ["claude-thinking-signature", "thinking-signature-present"]
    if decoded_any:
        tags_to_add.extend(["claude-thinking-decoded", "thinking-signature-decoded"])
    tags_to_add.extend(
        _get_reasoning_state_tags(
            provider_prefix="claude",
            reasoning_content=reasoning_content,
            thinking_blocks=thinking_blocks,
        )
    )
    tags_to_add.extend(f"claude-exp:{experiment_id}" for experiment_id in experiment_ids)
    _merge_tags(metadata, tags_to_add)
    _append_langfuse_span(
        metadata,
        name="claude.thinking_signature_decode",
        span_metadata={
            "signature_count": len(signatures),
            "decoded_signature_count": len(decoded_hashes),
            "thinking_block_count": len(thinking_blocks),
            "reasoning_content_present": bool(reasoning_content.strip()),
            "experiment_ids": experiment_ids,
        },
        start_time=span_started_at,
        end_time=datetime.now(timezone.utc),
    )


def _enrich_agent_identity_metadata(
    kwargs: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    if (
        _is_codex_default_agent_context(kwargs, metadata)
        and not _clean_non_empty_string(metadata.get("agent_name"))
        and not _clean_non_empty_string(metadata.get("aawm_claude_agent_name"))
    ):
        metadata["agent_name"] = _DEFAULT_AGENT  # type: ignore[name-defined]  # noqa: F821

    agent_context_name, agent_context_tenant_id = _extract_agent_context(kwargs)
    agent_id_repository = _extract_repository_identity_from_kwargs(
        kwargs,
        metadata=metadata,
        standard_logging_object=kwargs.get("standard_logging_object") or {},
    )
    agent_id, agent_id_source = _extract_agent_id_from_kwargs(
        kwargs,
        metadata=metadata,
        standard_logging_object=kwargs.get("standard_logging_object") or {},
        agent_name=agent_context_name,
        tenant_id=agent_context_tenant_id,
        repository=agent_id_repository,
    )
    if agent_id:
        metadata["agent_id"] = agent_id
        if agent_id_source:
            metadata["agent_id_source"] = agent_id_source
    else:
        metadata.pop("agent_id", None)
        metadata.pop("agent_id_source", None)


def _enrich_trace_name_and_provider_metadata(kwargs: Dict[str, Any], result: Any) -> Tuple[dict, Any]:
    agent_name = _extract_agent_name(kwargs)
    headers = _ensure_mutable_headers(kwargs)
    metadata = _ensure_mutable_metadata(kwargs)
    session_id = _extract_session_id(kwargs)
    is_grok_context = _is_native_grok_passthrough_context(metadata, headers)
    _enrich_claude_permission_check_metadata(kwargs, metadata, result)
    if _is_claude_permission_check_metadata(metadata):
        direct_repository = _extract_repository_identity_from_kwargs(
            kwargs,
            metadata=metadata,
            standard_logging_object=kwargs.get("standard_logging_object") or {},
        )
        direct_tenant_id, _tenant_source = _extract_tenant_identity_from_kwargs(
            kwargs,
            metadata=metadata,
            standard_logging_object=kwargs.get("standard_logging_object") or {},
        )
        _apply_claude_auto_review_metadata(
            metadata,
            repository=direct_repository,
            tenant_id=direct_tenant_id,
            source_model=_extract_claude_auto_review_source_model(
                metadata,
                _clean_non_empty_string(kwargs.get("model")),
            ),
        )

    current_trace_name = metadata.get("trace_name")
    if current_trace_name == "claude-code":
        metadata["trace_name"] = f"claude-code.{agent_name}"
    elif is_grok_context and (not current_trace_name or _is_generic_grok_trace_name(current_trace_name)):
        metadata["trace_name"] = (
            f"grok-build.{agent_name}" if agent_name and agent_name != _DEFAULT_AGENT else "grok-build"  # type: ignore[name-defined]  # noqa: F821
        )
    elif not current_trace_name:
        metadata["trace_name"] = agent_name
    _normalize_claude_trace_name_and_header(kwargs, metadata, headers, agent_name)
    child_trace_user_id = _clean_non_empty_string(metadata.get("trace_user_id"))
    child_trace_name = _clean_non_empty_string(metadata.get("trace_name"))
    if headers and child_trace_name and child_trace_name.startswith("claude-code."):
        current_trace_name_header = _clean_non_empty_string(headers.get("langfuse_trace_name"))
        if (
            current_trace_name_header is None
            or current_trace_name_header == "claude-code"
            or current_trace_name_header.startswith("claude-code.")
        ) and current_trace_name_header != child_trace_name:
            headers["langfuse_trace_name"] = child_trace_name
            verbose_logger.debug(
                "AawmAgentIdentity: enriched header trace_name to %s",
                child_trace_name,
            )
    if headers and is_grok_context and child_trace_name:
        current_trace_name_header = _clean_non_empty_string(headers.get("langfuse_trace_name"))
        if (
            current_trace_name_header is None or _is_generic_grok_trace_name(current_trace_name_header)
        ) and current_trace_name_header != child_trace_name:
            headers["langfuse_trace_name"] = child_trace_name
            verbose_logger.debug(
                "AawmAgentIdentity: enriched Grok header trace_name to %s",
                child_trace_name,
            )
    if headers and child_trace_user_id and child_trace_name and child_trace_name.startswith("claude-code."):
        current_trace_user_id = headers.get("langfuse_trace_user_id")
        if current_trace_user_id != child_trace_user_id:
            headers["langfuse_trace_user_id"] = child_trace_user_id
            verbose_logger.debug(
                "AawmAgentIdentity: enriched header trace_user_id to %s",
                child_trace_user_id,
            )
    if session_id and not metadata.get("session_id"):
        metadata["session_id"] = session_id

    _promote_codex_repository_trace_user_id(kwargs, metadata, headers)
    _promote_grok_repository_trace_identity(kwargs, metadata, headers)
    _enrich_agent_identity_metadata(kwargs, metadata)
    _enrich_session_runtime_identity_metadata(kwargs)

    message = _extract_first_response_message(result)
    if message is not None:
        _enrich_claude_thinking_metadata(metadata, message)
    _enrich_token_count_usage_metadata(kwargs, result)
    _enrich_usage_breakout_metadata(kwargs, result)
    _enrich_provider_cache_metadata(kwargs, result)

    _sync_standard_logging_object(kwargs, metadata)

    verbose_logger.debug(
        "AawmAgentIdentity: agent=%s, trace_name=%s, tags=%s",
        agent_name,
        metadata.get("trace_name"),
        metadata.get("tags"),
    )
    return kwargs, result


_HOST_FUNCTION_NAMES = (
    "_bound_worker_context_exhaustion_string",
    "_normalize_worker_context_exhaustion_bool",
    "_sanitize_worker_context_exhaustion_metadata",
    "_promote_worker_context_exhaustion_metadata",
    "_is_claude_passthrough_context",
    "_extract_text_agent_context_from_kwargs",
    "_ensure_text_tenant_identity_in_metadata",
    "_normalize_claude_trace_name_and_header",
    "_infer_usage_breakout_provider_prefix",
    "_enrich_usage_breakout_metadata",
    "_enrich_claude_thinking_metadata",
    "_enrich_agent_identity_metadata",
    "_enrich_trace_name_and_provider_metadata",
    "_get_reasoning_state_tags",
    "_extract_claude_experiment_ids",
    "_extract_reasoning_content",
    "_extract_thinking_blocks",
    "_normalize_base64_text",
    "_decode_base64_bytes",
    "_short_hash",
)


def _rebind_to_host_globals(fn, host_globals):
    rebound = _FunctionType(
        fn.__code__,
        host_globals,
        name=fn.__name__,
        argdefs=fn.__defaults__,
        closure=fn.__closure__,
    )
    rebound.__kwdefaults__ = fn.__kwdefaults__
    rebound.__annotations__ = getattr(fn, "__annotations__", {})
    rebound.__dict__.update(fn.__dict__)
    rebound.__module__ = __name__
    rebound.__qualname__ = fn.__qualname__
    rebound.__doc__ = fn.__doc__
    return rebound


def _rebind_installable_callable(value, host_globals):
    if isinstance(value, _FunctionType):
        return _rebind_to_host_globals(value, host_globals)

    wrapped = getattr(value, "__wrapped__", None)
    cache_parameters = getattr(value, "cache_parameters", None)
    if not isinstance(wrapped, _FunctionType) or not callable(cache_parameters):
        return value

    parameters = cache_parameters()
    if not isinstance(parameters, dict) or not {"maxsize", "typed"} <= parameters.keys():
        return value

    rebound_wrapped = _rebind_to_host_globals(wrapped, host_globals)
    rebound = lru_cache(
        maxsize=parameters["maxsize"],
        typed=bool(parameters["typed"]),
    )(rebound_wrapped)
    for attribute, attribute_value in getattr(value, "__dict__", {}).items():
        if attribute != "__wrapped__":
            setattr(rebound, attribute, attribute_value)
    return rebound


def install(host_globals):
    """Publish this module's helpers onto the identity host namespace.

    Plain functions are rebound so their ``__globals__`` is the identity
    package dict (record.py contract) -- free-name lookups then resolve
    through the identity namespace and monkeypatches on it stay effective.
    """
    mod = globals()
    for _name in _HOST_FUNCTION_NAMES:
        _original = mod[_name]
        _installed = _rebind_installable_callable(_original, host_globals)
        mod[_name] = _installed
        host_globals[_name] = _installed
