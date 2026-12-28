"""AAWM session_history record builders and persist entrypoints.

Owns live/Langfuse/spend-log record construction, shared field derivation,
DB payload shaping, and asyncpg persist helpers for session_history.

Identity extraction primitives remain in `aawm_agent_identity`. Record APIs are
defined here as ordinary Python functions (real source, real line numbers), then
rebound at install time so each function's ``__globals__`` is the identity
module dict. That preserves the historical monkeypatch contract:

- tests patch helpers on `litellm.integrations.aawm_agent_identity`
- free-name lookup inside record APIs resolves those patches
- callables are re-exported on both this module and the identity module

This is intentional dual-binding of *function objects*, not source-string
relocation via compile/exec. ``inspect.getsource`` / coverage / tracebacks use
this file path.
"""

# Host free-names (e.g. _safe_int, extractors) resolve at runtime after
# FunctionType rebind onto aawm_agent_identity globals. Static F821 is expected.
# ruff: noqa: F821
# ruff: noqa: PLR0915


from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from types import FunctionType
from typing import Any, Dict, List, Optional, Set, Tuple

from litellm._logging import verbose_logger
from litellm.proxy.aawm_route_logging import (
    _AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY,
)

# SQL constants (package-owned)
from litellm.integrations.aawm_session_history.sql import (  # noqa: F401
    _AAWM_SESSION_HISTORY_INSERT_SQL,
    _AAWM_SESSION_HISTORY_TOOL_ACTIVITY_INSERT_SQL,
    _AAWM_SESSION_HISTORY_TOOL_DEFINITION_SNAPSHOT_INSERT_SQL,
    _AAWM_RATE_LIMIT_OBSERVATION_INSERT_SQL,
    _AAWM_RATE_LIMIT_OBSERVATION_LOCK_SQL,
    _AAWM_RATE_LIMIT_TRANSITION_INSERT_SQL,
    _AAWM_PROVIDER_ERROR_OBSERVATION_INSERT_SQL,
    _AAWM_ALIAS_ROUTING_AUDIT_INSERT_SQL,
    _AAWM_SESSION_HISTORY_CODEX_REVIEW_DECISION_INSERT_SQL,
    _AAWM_SESSION_HISTORY_PREVIOUS_GAP_UPDATE_SQL,
    _AAWM_CLAUDE_AUTO_REVIEW_PARENT_IDENTITY_SQL,
    _AAWM_TOOL_DEFINITION_SNAPSHOT_METADATA_KEY,
    _SESSION_HISTORY_PREVIOUS_GAP_FIELD,
    _AAWM_SESSION_HISTORY_CODEX_PROMPT_CACHE_READBACK_SQL,
    _AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL,
    CODEX_PROMPT_CACHE_METADATA_KEY,
)
from litellm.integrations.aawm_session_history.codex_prompt_cache import (
    extract_codex_prompt_cache_receipts,
    sanitized_codex_prompt_cache_metadata,
)
from litellm.integrations.aawm_session_history.grok_prompt_cache import (
    GROK_PROMPT_CACHE_METADATA_KEY,
    sanitize_grok_prompt_cache_namespace,
    sanitized_grok_prompt_cache_metadata,
)
from litellm.integrations.aawm_session_history.adapter_prompt_cache_report import (
    ADAPTER_PROMPT_CACHE_FAMILIES,
    ADAPTER_PROMPT_CACHE_METADATA_KEY,
    ADAPTER_PROMPT_CACHE_PRIOR_KEY,
    attach_adapter_cache_comparison,
    comparison_from_session_rows,
)
from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    attach_pc16_generation_evidence,
    without_pc16_process_markers,
)


def _host():
    from litellm.integrations import aawm_agent_identity as identity

    return identity


def _h(name: str):
    return getattr(_host(), name)


# Names installed onto this module and re-exported by aawm_agent_identity.
# Keep in sync with the function/class definitions below.
_HOST_FUNCTION_NAMES: Tuple[str, ...] = (
    "_build_watermark_policy_failure_session_history_record",
)
_RECORD_API_NAMES: Tuple[str, ...] = (
    "_build_provider_error_observation_only_record",
    "_build_structured_output_failure_session_history_record",
    *_HOST_FUNCTION_NAMES,
    "_build_failure_observation_only_record",
    "_derive_session_history_reasoning_fields",
    "_derive_session_history_tool_fields",
    "_derive_session_history_provider_cache_fields",
    "_build_kimi_code_reference_cost_metadata",
    "_build_alibaba_token_plan_cost_metadata",
    "_build_session_history_record_from_spend_log_row",
    "_build_session_history_record_from_langfuse_trace_observation",
    "_build_session_history_metadata",
    "_build_session_history_record",
    "_build_session_history_db_payload",
    "_session_history_call_id_sort_key",
    "_required_tool_activity_call_id",
    "_build_tool_activity_db_payloads",
    "_build_tool_definition_snapshot_db_payloads",
    "_persist_tool_definition_snapshots_best_effort",
    "_persist_alias_routing_audit_best_effort",
    "_extract_codex_review_decision_events",
    "_sanitize_codex_review_decision_text",
    "_bounded_stable_id",
    "_sanitize_codex_review_decision_label",
    "_sanitize_codex_review_decision_rationale",
    "_codex_review_decision_key",
    "_build_codex_review_decision_db_payload",
    "_build_codex_review_decision_db_payloads",
    "_persist_codex_review_decisions",
    "_build_rate_limit_observation_only_record",
    "_persist_rate_limit_observations_best_effort",
    "_persist_provider_error_observations_best_effort",
    "_session_history_transaction",
    "_record_carries_codex_prompt_cache",
    "_readback_codex_prompt_cache_receipts",
    "_record_carries_pc16_evidence",
    "_pc16_retained_evidence_from_rows",
    "_readback_pc16_retained_evidence",
    "_persist_session_history_record",
    "_persist_session_history_record_with_receipts",
    "_persist_session_history_records",
    "_persist_session_history_records_with_receipts",
    "_handle_session_history_success_event",
    "_handle_session_history_failure_event",
    "_NullSessionHistoryTransaction",
)

# --- _build_provider_error_observation_only_record ---
def _build_provider_error_observation_only_record(
    kwargs: Dict[str, Any],
    observation: Dict[str, Any],
) -> Dict[str, Any]:
    metadata = _merged_rate_limit_metadata(kwargs)
    model = _resolve_rate_limit_model(kwargs, None, metadata)
    return {
        "_skip_session_history": True,
        "litellm_call_id": kwargs.get("litellm_call_id"),
        "session_id": _extract_session_id(kwargs),
        "model": model,
        "provider_error_observations": [observation],
    }

# --- _build_structured_output_failure_session_history_record ---
def _build_structured_output_failure_session_history_record(
    kwargs: Dict[str, Any],
    result: Any,
    start_time: Any,
    end_time: Any,
) -> Optional[Dict[str, Any]]:
    metadata = _merged_rate_limit_metadata(kwargs)
    request_body = _extract_provider_cache_request_body(kwargs)
    structured_output_state = _detect_structured_output_request(request_body, metadata)
    if not structured_output_state.get("structured_output_attempted"):
        return None

    failure_reason = _first_non_empty_string(
        structured_output_state.get("structured_output_failure_reason"),
        _classify_structured_output_failure(result),
    )
    structured_output_state["structured_output_failed"] = bool(
        structured_output_state.get("structured_output_failed") or failure_reason
    )
    structured_output_state["structured_output_failure_reason"] = failure_reason
    _ensure_mutable_metadata(kwargs)["source_status"] = "failure"

    record = _build_session_history_record(
        kwargs=kwargs,
        result={},
        start_time=start_time,
        end_time=end_time,
    )
    if record is None:
        return None

    record.update(structured_output_state)
    return _normalize_session_history_record(record)

def _invoke_installed_record_api(unbound: Any, *args: Any, **kwargs: Any) -> Any:
    """Dispatch to the identity-rebound copy when tests import this module first."""

    _ensure_installed()
    installed = sys.modules[__name__].__dict__.get(unbound.__name__)
    if installed is not None and installed is not unbound:
        return installed(*args, **kwargs)
    return None


# --- _build_watermark_policy_failure_session_history_record ---
def _build_watermark_policy_failure_session_history_record(
    kwargs: Dict[str, Any],
    result: Any,
    start_time: Any,
    end_time: Any,
) -> Optional[Dict[str, Any]]:
    if globals().get("_merged_rate_limit_metadata") is None:
        dispatched = _invoke_installed_record_api(
            _build_watermark_policy_failure_session_history_record,
            kwargs,
            result,
            start_time,
            end_time,
        )
        if dispatched is not None or globals().get("_merged_rate_limit_metadata") is None:
            return dispatched
    candidates: List[Any] = []
    metadata = _merged_rate_limit_metadata(kwargs)
    if isinstance(metadata, dict):
        candidates.append(metadata.get("watermark_input_audit"))
    litellm_params = kwargs.get("litellm_params") if isinstance(kwargs, dict) else None
    if isinstance(litellm_params, dict):
        nested = litellm_params.get("metadata")
        if isinstance(nested, dict):
            candidates.append(nested.get("watermark_input_audit"))
    detail = getattr(result, "detail", None)
    if isinstance(detail, dict):
        candidates.append(detail.get("watermark_input_audit"))
        candidates.append(detail)
    if isinstance(result, dict):
        candidates.append(result.get("watermark_input_audit"))

    audit: Optional[Dict[str, Any]] = None
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("status") == "blocked":
            audit = candidate
            break
    if audit is None:
        return None

    mutable_metadata = _ensure_mutable_metadata(kwargs)
    mutable_metadata["source_status"] = "failure"
    mutable_metadata.setdefault("watermark_input_audit", audit)

    record = _build_session_history_record(
        kwargs=kwargs,
        result={},
        start_time=start_time,
        end_time=end_time,
    )
    if record is None:
        return None
    return _normalize_session_history_record(record)

# --- _build_failure_observation_only_record ---
def _build_failure_observation_only_record(
    kwargs: Dict[str, Any],
    result: Any,
    start_time: Any,
    end_time: Any,
) -> Optional[Dict[str, Any]]:
    failure_result = result
    if failure_result is None:
        failure_result = kwargs.get("exception") or kwargs.get("original_exception")
    rate_limit_observations = _build_rate_limit_observations(
        kwargs=kwargs,
        result=failure_result,
        start_time=start_time,
        end_time=end_time,
    )
    _publish_alias_routing_quota_observations(rate_limit_observations)
    provider_error_observation = _build_provider_error_observation(
        kwargs=kwargs,
        result=failure_result,
        start_time=start_time,
        end_time=end_time,
    )
    structured_output_record = _build_structured_output_failure_session_history_record(
        kwargs=kwargs,
        result=failure_result,
        start_time=start_time,
        end_time=end_time,
    )
    watermark_policy_record = _build_watermark_policy_failure_session_history_record(
        kwargs=kwargs,
        result=failure_result,
        start_time=start_time,
        end_time=end_time,
    )
    if (
        not rate_limit_observations
        and provider_error_observation is None
        and structured_output_record is None
        and watermark_policy_record is None
    ):
        return None

    if structured_output_record is not None:
        record = structured_output_record
        if rate_limit_observations:
            record["rate_limit_observations"] = rate_limit_observations
    elif watermark_policy_record is not None:
        record = watermark_policy_record
        if rate_limit_observations:
            record["rate_limit_observations"] = rate_limit_observations
    elif rate_limit_observations:
        record = _build_rate_limit_observation_only_record(
            kwargs,
            rate_limit_observations,
        )
    else:
        if provider_error_observation is None:
            return None
        record = _build_provider_error_observation_only_record(
            kwargs,
            provider_error_observation,
        )
    if provider_error_observation is not None:
        record["provider_error_observations"] = [provider_error_observation]
    return record


def _publish_alias_routing_quota_observations(
    observations: List[Dict[str, Any]],
) -> None:
    """Publish normalized observations to the process-local routing cache."""
    if not observations:
        return
    try:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
            alias_routing_state,
        )

        alias_routing_state.record_normalized_quota_observations(observations)
    except Exception:
        return

# --- _derive_session_history_reasoning_fields ---
def _derive_session_history_reasoning_fields(
    *,
    metadata: Dict[str, Any],
    message: Any,
    resolved_model: str,
    provider: Optional[str],
    reported_reasoning_tokens: Optional[int],
    provider_reported_reasoning_tokens: Optional[int],
) -> Dict[str, Any]:
    """Shared reasoning-token derivation for live and backfill builders."""
    effective_reported = reported_reasoning_tokens
    thinking_blocks = _extract_thinking_blocks(message) if message is not None else []
    reasoning_text = (
        _extract_reasoning_content(message, thinking_blocks)
        if message is not None
        else ""
    )
    reasoning_present = bool(
        (isinstance(reasoning_text, str) and reasoning_text.strip())
        or thinking_blocks
        or metadata.get("reasoning_content_present")
        or (effective_reported and effective_reported > 0)
    )
    estimated_reasoning_tokens = None
    if effective_reported is None and reasoning_present:
        estimated_reasoning_tokens = _estimate_reasoning_tokens(
            model=resolved_model,
            reasoning_text=reasoning_text,
        )
    reasoning_tokens_source = _determine_reasoning_tokens_source(
        provider_reported_reasoning_tokens=provider_reported_reasoning_tokens,
        reported_reasoning_tokens=effective_reported,
        estimated_reasoning_tokens=estimated_reasoning_tokens,
        reasoning_present=reasoning_present,
    )
    return {
        "reported_reasoning_tokens": effective_reported,
        "estimated_reasoning_tokens": estimated_reasoning_tokens,
        "reasoning_tokens_source": reasoning_tokens_source,
        "reasoning_present": reasoning_present,
        "thinking_blocks": thinking_blocks,
        "reasoning_text": reasoning_text,
    }

# --- _derive_session_history_tool_fields ---
def _derive_session_history_tool_fields(
    *,
    message: Any,
    request_body: Any,
    metadata: Dict[str, Any],
    output_payload: Any = None,
    standard_logging_object: Optional[Dict[str, Any]] = None,
    observation_tool_name_fallbacks: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Shared tool-activity derivation for live and backfill builders."""
    tool_call_count, tool_names = _extract_tool_call_info(message)
    tool_activity = (
        _extract_tool_activity_from_message(message) if message is not None else []
    )
    if tool_call_count == 0:
        if standard_logging_object is not None:
            output_tool_call_count, output_tool_names = (
                _extract_response_output_tool_call_info(
                    output_payload,
                    standard_logging_object,
                )
            )
        else:
            output_tool_call_count, output_tool_names = (
                _extract_response_output_tool_call_info(output_payload)
            )
        if output_tool_call_count > 0:
            tool_call_count, tool_names = output_tool_call_count, output_tool_names
    if not tool_activity:
        if standard_logging_object is not None:
            tool_activity = _extract_response_output_tool_activity(
                output_payload,
                standard_logging_object,
            )
        else:
            tool_activity = _extract_response_output_tool_activity(output_payload)

    if tool_call_count == 0 and observation_tool_name_fallbacks:
        for fallback_tool_names in observation_tool_name_fallbacks:
            if not isinstance(fallback_tool_names, list):
                continue
            normalized_tool_names = [
                str(tool_name)
                for tool_name in fallback_tool_names
                if isinstance(tool_name, str) and tool_name.strip()
            ]
            if normalized_tool_names:
                tool_call_count = len(normalized_tool_names)
                tool_names = normalized_tool_names
                break

    if tool_call_count == 0:
        metadata_tool_names = metadata.get("usage_tool_names")
        if isinstance(metadata_tool_names, list):
            normalized_tool_names = [
                str(tool_name)
                for tool_name in metadata_tool_names
                if isinstance(tool_name, str) and tool_name.strip()
            ]
            if normalized_tool_names:
                tool_call_count = len(normalized_tool_names)
                tool_names = normalized_tool_names

    invalid_tool_call_count = max(
        _extract_invalid_tool_call_count_from_request_body(request_body),
        _safe_int(metadata.get("usage_invalid_tool_call_count")) or 0,
    )
    structured_output_state = _detect_structured_output_request(request_body, metadata)
    tool_activity_summary = _summarize_tool_activity(tool_activity)
    return {
        "tool_call_count": tool_call_count,
        "tool_names": tool_names,
        "tool_activity": tool_activity,
        "tool_activity_summary": tool_activity_summary,
        "invalid_tool_call_count": invalid_tool_call_count,
        "structured_output_state": structured_output_state,
    }

# --- _derive_session_history_provider_cache_fields ---
def _derive_session_history_provider_cache_fields(
    *,
    provider: Any,
    model: str,
    usage_obj: Any,
    metadata: Dict[str, Any],
    request_body: Any,
    response_cost_usd: Optional[float],
    provider_family: Optional[str] = None,
) -> Dict[str, Any]:
    """Shared provider-cache + miss-cost derivation for live and backfill builders."""
    provider_cache_state = _resolve_provider_cache_state(
        provider=provider,
        model=model,
        usage_obj=usage_obj,
        metadata=metadata,
        request_body=request_body,
    )
    provider_cache_state = dict(provider_cache_state or {})
    if provider_cache_state:
        family = provider_family
        if family is None:
            family = _normalize_provider_cache_family(provider, model, metadata)
        provider_cache_state.update(
            _compute_provider_cache_miss_cost_state(
                provider_family=family,
                model=model,
                usage_obj=usage_obj,
                cache_state=provider_cache_state,
                metadata=metadata,
                response_cost_usd=response_cost_usd,
            )
        )
        for presence_key in (
            "prompt_cache_key_present_at_ingress",
            "prompt_cache_key_present_on_final_provider_body",
            "cached_tokens_state",
        ):
            if presence_key in provider_cache_state:
                metadata[presence_key] = provider_cache_state[presence_key]
    return {
        "provider_cache_state": provider_cache_state,
        "provider_cache_attempted": bool(
            provider_cache_state and provider_cache_state.get("attempted")
        ),
        "provider_cache_status": (
            provider_cache_state.get("status") if provider_cache_state else None
        ),
        "provider_cache_miss": bool(
            provider_cache_state and provider_cache_state.get("miss")
        ),
        "provider_cache_miss_reason": (
            provider_cache_state.get("miss_reason") if provider_cache_state else None
        ),
        "provider_cache_miss_token_count": (
            provider_cache_state.get("miss_token_count")
            if provider_cache_state
            else None
        ),
        "provider_cache_miss_cost_usd": (
            provider_cache_state.get("miss_cost_usd") if provider_cache_state else None
        ),
    }


# --- _build_kimi_code_reference_cost_metadata ---
def _build_kimi_code_reference_cost_metadata(
    *,
    provider: Optional[str],
    model: str,
    prompt_tokens: int,
    cache_read_input_tokens: int,
    completion_tokens: int,
) -> Dict[str, Any]:
    """Build non-invoice reference-cost metadata for managed Kimi Code usage."""
    from litellm.llms.kimi_code.reference_cost import (
        build_kimi_code_reference_cost_metadata,
    )

    return build_kimi_code_reference_cost_metadata(
        provider=provider,
        model=model,
        prompt_tokens=prompt_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        completion_tokens=completion_tokens,
    )


def _build_alibaba_token_plan_cost_metadata(
    *,
    provider: Optional[str],
    model: str,
) -> Dict[str, Any]:
    """Record honest cost provenance for Token Plan subscription usage."""
    if str(provider or "").strip().lower() != "alibaba_token_plan":
        return {}

    normalized_model = str(model or "").strip()
    if normalized_model.lower().startswith("alibaba_token_plan/"):
        normalized_model = normalized_model.split("/", 1)[1]
    if not normalized_model or normalized_model == "unknown":
        return {}

    return {
        "billing_mode": "alibaba_token_plan_subscription",
        "actual_invoice_cost_known": False,
        "reference_cost_kind": "provider_token_plan_no_public_per_token_rate",
        "reference_cost_currency": "USD",
        "reference_cost_model": f"alibaba_token_plan/{normalized_model}",
        "reference_cost_source": (
            "https://www.alibabacloud.com/help/en/model-studio/coding-plan"
        ),
    }


# --- _build_session_history_record_from_spend_log_row ---
def _build_session_history_record_from_spend_log_row(
    spend_log_row: Dict[str, Any],
    *,
    backfill_run_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    prepared = _build_backfill_kwargs_from_spend_log_row(spend_log_row)
    if prepared is None:
        return None

    kwargs, result, provenance = prepared
    kwargs, result = _enrich_trace_name_and_provider_metadata(kwargs, result)

    record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time=_parse_datetime_value(spend_log_row.get("startTime")),
        end_time=_parse_datetime_value(spend_log_row.get("endTime")),
        allow_runtime_identity=False,
    )
    if record is None:
        return None

    metadata = record.get("metadata") or {}
    metadata.update(
        {
            "backfilled": True,
            "backfill_source": "LiteLLM_SpendLogs",
            "backfill_run_id": backfill_run_id,
            "source_request_id": provenance["source_request_id"],
            "source_spend_log_session_field": provenance["source_spend_log_session_field"],
            "session_id_source": provenance["session_id_source"],
            "trace_id_source": provenance["trace_id_source"],
            "source_status": spend_log_row.get("status"),
        }
    )
    if spend_log_row.get("agent_id") is not None:
        source_agent_id = spend_log_row.get("agent_id")
        metadata["source_agent_id"] = source_agent_id
        if not record.get("agent_id"):
            agent_id = _normalize_agent_id_identity(
                source_agent_id,
                disallowed_values=_agent_id_disallowed_values(
                    record.get("session_id"),
                    record.get("trace_id"),
                    record.get("litellm_call_id"),
                    record.get("agent_name"),
                    record.get("tenant_id"),
                    record.get("repository"),
                    metadata.get("session_id"),
                    metadata.get("trace_id"),
                    metadata.get("trace_user_id"),
                    metadata.get("agent_name"),
                    metadata.get("tenant_id"),
                    metadata.get("repository"),
                ),
            )
            if agent_id:
                record["agent_id"] = agent_id
                metadata["agent_id"] = agent_id
                metadata["agent_id_source"] = "spend_log.agent_id"
    record["metadata"] = metadata
    _enrich_backfill_anthropic_context_window_metadata(record)
    record["trace_id"] = kwargs.get("litellm_trace_id") or record.get("trace_id")
    return _normalize_session_history_record(record)

# --- _build_session_history_record_from_langfuse_trace_observation ---
def _build_session_history_record_from_langfuse_trace_observation(  # noqa: PLR0915
    trace: Dict[str, Any],
    observation: Dict[str, Any],
    *,
    backfill_run_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if observation.get("type") != "GENERATION":
        return None

    metadata = observation.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    original_call_id = _clean_non_empty_string(metadata.get("litellm_call_id"))
    call_id = original_call_id or observation.get("id")
    session_id, session_id_source = _extract_langfuse_session_id(trace, metadata)
    if not session_id:
        return None

    trace_id = trace.get("id") or observation.get("traceId")
    if trace_id is not None and str(trace_id).strip():
        trace_id = str(trace_id).strip()
    else:
        trace_id = None

    usage_object = _build_usage_object_from_langfuse_observation(observation)
    prompt_tokens = _extract_prompt_tokens(usage_object)
    completion_tokens = _extract_completion_tokens(usage_object)
    total_tokens = _extract_total_tokens(usage_object, prompt_tokens, completion_tokens)
    cache_read_input_tokens = _extract_cache_read_input_tokens(usage_object)
    cache_creation_input_tokens = _extract_cache_creation_input_tokens(usage_object)
    reported_reasoning_tokens = _extract_reported_reasoning_tokens(usage_object)
    provider_reported_reasoning_tokens = reported_reasoning_tokens
    if usage_object.get("token_count_response"):
        metadata["usage_token_count_response"] = True
    provider = _infer_provider_from_langfuse_observation(observation, metadata)
    output_payload = observation.get("output")
    output_response_payload = _extract_responses_completed_response_from_langfuse_output(
        output_payload
    )
    output_model = _first_non_empty_string(
        _maybe_get(output_response_payload, "model"),
        _extract_model_from_langfuse_output(output_payload),
    )
    input_model = _extract_model_from_langfuse_input(observation.get("input"))
    explicit_openrouter_model = _first_explicit_openrouter_model_string(
        metadata.get("codex_auto_agent_selected_model"),
        metadata.get("anthropic_auto_agent_selected_model"),
        metadata.get("aawm_auto_agent_selected_model"),
        metadata.get("anthropic_adapter_original_model"),
        metadata.get("codex_adapter_original_model"),
        metadata.get("model"),
        observation.get("model"),
        output_model,
        input_model,
    )
    resolved_model = _first_known_model_string(
        explicit_openrouter_model,
        _session_history_adapter_model(metadata),
        _session_history_metadata_model(metadata),
        observation.get("model"),
        output_model,
        input_model,
        _extract_codex_model_from_response_headers(metadata),
    ) or _first_non_empty_string(
        _session_history_adapter_model(metadata),
        _session_history_metadata_model(metadata),
        observation.get("model"),
        output_model,
        input_model,
        _extract_codex_model_from_response_headers(metadata),
    ) or "unknown"
    model_group = _normalize_session_history_model_group(
        _clean_non_empty_string(metadata.get("model_group")),
        metadata,
        resolved_model,
    )
    call_type = metadata.get("user_api_key_request_route") or observation.get("name")
    api_base = (
        metadata.get("api_base")
        or _maybe_get(metadata.get("hidden_params"), "api_base")
        or observation.get("apiBase")
    )
    api_base_provider = _session_history_provider_from_api_base(
        api_base,
        call_type=call_type,
    )
    if (
        api_base_provider is not None
        and (provider in {None, "openai"} or api_base_provider != "openai")
    ):
        provider = api_base_provider
    provider_normalization_metadata = dict(metadata)
    if api_base is not None:
        provider_normalization_metadata.setdefault("api_base", api_base)
    provider = _normalize_session_history_provider(
        provider,
        resolved_model,
        provider_normalization_metadata,
    )
    provider, resolved_model = _apply_local_embedding_route_metadata(
        metadata=metadata,
        resolved_provider=provider,
        resolved_model=resolved_model,
        model_group=model_group,
        call_type=call_type,
        api_base=api_base,
    )
    provider, resolved_model = _apply_local_llm_route_metadata(
        metadata=metadata,
        resolved_provider=provider,
        resolved_model=resolved_model,
        model_group=model_group,
        call_type=call_type,
        api_base=api_base,
    )
    provider, resolved_model, model_group = _apply_local_biomed_route_metadata(
        metadata=metadata,
        resolved_provider=provider,
        resolved_model=resolved_model,
        model_group=model_group,
        call_type=call_type,
        api_base=api_base,
    )
    inbound_model_alias = _resolve_inbound_model_alias_from_langfuse(
        observation=observation,
        metadata=metadata,
        input_model=input_model,
        output_model=output_model,
        resolved_model=resolved_model,
    )
    _enrich_anthropic_context_window_metadata(
        dict(),
        metadata,
        resolved_model=resolved_model,
        inbound_model_alias=inbound_model_alias,
        provider=provider,
        allow_implicit_default=False,
    )
    permission_decision = _extract_claude_permission_check_decision_from_value(
        output_payload
    )
    if permission_decision is not None:
        permission_blocked = permission_decision == "yes"
        metadata["claude_internal_check"] = True
        metadata["claude_internal_check_type"] = "permission_check"
        metadata["claude_permission_check"] = True
        metadata["claude_permission_check_decision"] = permission_decision
        metadata["claude_permission_check_blocked"] = permission_blocked
        observation_model = str(observation.get("model") or "").strip()
        if observation_model:
            metadata["claude_permission_check_response_model"] = observation_model
        _merge_tags(
            metadata,
            [
                "claude-internal-check",
                "claude-permission-check",
                f"claude-permission-check:{permission_decision}",
                "claude-permission-check:block"
                if permission_blocked
                else "claude-permission-check:allow",
            ],
        )

    message = _extract_first_langfuse_response_message(output_payload)
    request_body = _extract_request_body_from_langfuse_input(observation.get("input"))
    reasoning_fields = _derive_session_history_reasoning_fields(
        metadata=metadata,
        message=message,
        resolved_model=resolved_model,
        provider=provider,
        reported_reasoning_tokens=reported_reasoning_tokens,
        provider_reported_reasoning_tokens=provider_reported_reasoning_tokens,
    )
    reported_reasoning_tokens = reasoning_fields["reported_reasoning_tokens"]
    estimated_reasoning_tokens = reasoning_fields["estimated_reasoning_tokens"]
    reasoning_tokens_source = reasoning_fields["reasoning_tokens_source"]
    reasoning_present = reasoning_fields["reasoning_present"]
    tool_fields = _derive_session_history_tool_fields(
        message=message,
        request_body=request_body,
        metadata=metadata,
        output_payload=output_payload,
        observation_tool_name_fallbacks=[
            observation.get("toolCallNames"),
            observation.get("tool_call_names"),
        ],
    )
    tool_call_count = tool_fields["tool_call_count"]
    tool_names = tool_fields["tool_names"]
    tool_activity = tool_fields["tool_activity"]
    tool_activity_summary = tool_fields["tool_activity_summary"]
    invalid_tool_call_count = tool_fields["invalid_tool_call_count"]
    structured_output_state = tool_fields["structured_output_state"]
    agent_name, tenant_id = _extract_agent_context_from_langfuse_trace_observation(
        trace,
        observation,
    )
    explicit_tenant_id, tenant_source = _extract_tenant_identity_from_langfuse_trace_observation(
        trace,
        observation,
        metadata,
    )
    if explicit_tenant_id:
        tenant_id = explicit_tenant_id
    if tenant_id and tenant_source:
        metadata["tenant_id_source"] = tenant_source
    elif tenant_id:
        metadata["tenant_id_source"] = "agent_context_text"
    repository, repository_source = _extract_repository_identity_from_langfuse_trace_observation_with_source(
        trace,
        observation,
        metadata,
    )
    if repository:
        metadata["repository"] = repository
        if repository_source:
            metadata["repository_source"] = repository_source
    agent_id, agent_id_source = _extract_agent_id_from_langfuse_trace_observation(
        trace,
        observation,
        metadata,
        agent_name=agent_name,
        tenant_id=tenant_id,
        repository=repository,
    )
    if agent_id:
        metadata["agent_id"] = agent_id
        if agent_id_source:
            metadata["agent_id_source"] = agent_id_source
    request_tags = _derive_request_tags_from_langfuse_metadata(metadata)
    openrouter_usage_cost = None
    if str(provider or "").strip().lower() == "openrouter":
        from litellm.llms.openrouter.common_utils import (
            authoritative_openrouter_usage_cost,
        )

        openrouter_usage_cost = authoritative_openrouter_usage_cost(
            metadata.get("usage_openrouter_cost"),
            resolved_model,
        )
    response_cost_usd = _safe_float(
        _first_non_none(
            openrouter_usage_cost,
            _maybe_get(observation.get("costDetails"), "total"),
            observation.get("calculatedTotalCost"),
            metadata.get("litellm_response_cost"),
            metadata.get("response_cost"),
            trace.get("totalCost"),
        )
    )
    if str(provider or "").strip().lower() in {"alibaba_token_plan", "zai_coding_plan"}:
        response_cost_usd = None
    if str(provider or "").strip().lower() == "openrouter":
        from litellm.llms.openrouter.common_utils import openrouter_cost_status
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
            is_openrouter_free_model,
        )

        if is_openrouter_free_model(resolved_model):
            if openrouter_usage_cost is None:
                response_cost_usd = 0.0
        elif response_cost_usd == 0:
            response_cost_usd = None
        metadata["openrouter_cost_status"] = openrouter_cost_status(
            model=resolved_model,
            response_cost=response_cost_usd,
        )
    cache_fields = _derive_session_history_provider_cache_fields(
        provider=provider,
        model=resolved_model,
        usage_obj=usage_object,
        metadata=metadata,
        request_body=request_body,
        response_cost_usd=response_cost_usd,
        provider_family=provider,
    )
    provider_cache_state = cache_fields["provider_cache_state"]

    permission_usage_fields = _build_permission_usage_fields(
        metadata=metadata,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        response_cost_usd=response_cost_usd,
    )

    history_metadata = _build_session_history_metadata(
        metadata=metadata,
        request_tags=request_tags,
        tenant_id=tenant_id,
    )
    history_metadata.update(
        {
            "backfilled": True,
            "backfill_source": "LangfuseTraces",
            "backfill_run_id": backfill_run_id,
            "source_trace_id": trace_id,
            "source_observation_id": observation.get("id"),
            "litellm_call_id_source": "observation.metadata.litellm_call_id"
            if original_call_id
            else "observation.id",
            "session_id_source": session_id_source,
            "trace_id_source": "trace.id" if trace_id else "missing",
            "source_trace_environment": trace.get("environment"),
            "source_status": "failure"
            if observation.get("statusMessage")
            else "success",
        }
    )
    runtime_identity = _build_session_runtime_identity(
        metadata=history_metadata,
        trace_environment=trace.get("environment"),
        allow_runtime=False,
    )
    compact_summary_state = _classify_compact_summary_state(
        metadata=metadata,
        request_body=request_body,
        output_payload=output_payload,
        session_id=session_id,
        litellm_call_id=call_id,
        trace_id=trace_id,
    )
    tool_definition_snapshot = _tool_definition_snapshot_from_metadata(metadata)

    record = {
        "litellm_call_id": call_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "provider_response_id": _first_non_empty_string(
            _maybe_get(output_payload, "id"),
            _maybe_get(output_response_payload, "id"),
        ),
        "provider": provider,
        "model": resolved_model,
        "inbound_model_alias": inbound_model_alias,
        "model_group": model_group,
        "agent_name": agent_name,
        "agent_id": agent_id,
        "tenant_id": tenant_id,
        "repository": repository,
        "call_type": call_type,
        "start_time": _parse_datetime_value(observation.get("startTime")),
        "end_time": _parse_datetime_value(observation.get("endTime")),
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "reasoning_tokens_reported": reported_reasoning_tokens,
        "reasoning_tokens_estimated": estimated_reasoning_tokens,
        "reasoning_tokens_source": reasoning_tokens_source,
        "reasoning_present": reasoning_present,
        "thinking_signature_present": bool(metadata.get("thinking_signature_present")),
        "provider_cache_attempted": bool(
            provider_cache_state and provider_cache_state.get("attempted")
        ),
        "provider_cache_status": (
            provider_cache_state.get("status") if provider_cache_state else None
        ),
        "provider_cache_miss": bool(
            provider_cache_state and provider_cache_state.get("miss")
        ),
        "provider_cache_miss_reason": (
            provider_cache_state.get("miss_reason") if provider_cache_state else None
        ),
        "provider_cache_miss_token_count": (
            provider_cache_state.get("miss_token_count") if provider_cache_state else None
        ),
        "provider_cache_miss_cost_usd": (
            provider_cache_state.get("miss_cost_usd") if provider_cache_state else None
        ),
        "tool_call_count": tool_call_count,
        "invalid_tool_call_count": invalid_tool_call_count,
        **structured_output_state,
        "tool_names": tool_names,
        "file_read_count": tool_activity_summary["file_read_count"],
        "file_modified_count": tool_activity_summary["file_modified_count"],
        "changed_pre_commit_config": tool_activity_summary[
            "changed_pre_commit_config"
        ],
        "changed_env_file": tool_activity_summary["changed_env_file"],
        "changed_pyproject_toml": tool_activity_summary["changed_pyproject_toml"],
        "changed_gitignore": tool_activity_summary["changed_gitignore"],
        "git_commit_count": tool_activity_summary["git_commit_count"],
        "git_push_count": tool_activity_summary["git_push_count"],
        "tool_activity": tool_activity,
        "response_cost_usd": response_cost_usd,
        **compact_summary_state,
        **permission_usage_fields,
        "litellm_environment": runtime_identity["litellm_environment"],
        "litellm_version": runtime_identity["litellm_version"],
        "litellm_fork_version": runtime_identity["litellm_fork_version"],
        "litellm_wheel_versions": runtime_identity["litellm_wheel_versions"],
        "client_name": runtime_identity["client_name"],
        "client_version": runtime_identity["client_version"],
        "client_user_agent": runtime_identity["client_user_agent"],
        "metadata": history_metadata,
    }
    if tool_definition_snapshot is not None:
        record[_AAWM_TOOL_DEFINITION_SNAPSHOT_METADATA_KEY] = tool_definition_snapshot
    return _normalize_session_history_record(record)

# --- _build_session_history_metadata ---
def _build_session_history_metadata(
    *,
    metadata: Dict[str, Any],
    request_tags: List[str],
    tenant_id: Optional[str],
) -> Dict[str, Any]:
    if globals().get("_sanitize_worker_context_exhaustion_metadata") is None:
        dispatched = _invoke_installed_record_api(
            _build_session_history_metadata,
            metadata=metadata,
            request_tags=request_tags,
            tenant_id=tenant_id,
        )
        if dispatched is not None:
            return dispatched
    _sanitize_worker_context_exhaustion_metadata(metadata)
    history_metadata: Dict[str, Any] = {"request_tags": request_tags}
    if tenant_id:
        history_metadata["tenant_id"] = tenant_id

    for key in _AAWM_SESSION_HISTORY_METADATA_KEYS:
        value = metadata.get(key)
        if value is None:
            continue
        if key == "provider_account_hash":
            value = _stored_provider_account_hash(metadata, value)
            if value is None:
                continue
        history_metadata[key] = _json_safe_rate_limit_value(value)
    for key in ("canonical_thread_id", "parent_thread_id"):
        value = metadata.get(key)
        if value is not None and key not in history_metadata:
            history_metadata[key] = _json_safe_rate_limit_value(value)

    return history_metadata

def _muse_token_column(provider: Any, value: int) -> int:
    """Use the NOT NULL default for a negative Muse counter. It is not a measured zero."""

    if (
        provider == "muse_code"
        and isinstance(value, int)
        and not isinstance(value, bool)
        and value < 0
    ):
        return 0
    return value


def _muse_billed_tokens(provider: Any, value: int) -> int:
    """Drop a negative Muse counter from cost. Do not bill it as zero usage."""

    if (
        provider == "muse_code"
        and isinstance(value, int)
        and not isinstance(value, bool)
        and value < 0
    ):
        return 0
    return value


def _muse_validated_counts(provider: Any, usage: Any) -> Optional[Dict[str, Any]]:
    """Muse counters before int() coercion. Only a real nonnegative int counts."""

    if provider != "muse_code":
        return None
    absent = object()

    def raw(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            if key not in obj:
                return absent
            return obj[key]
        if obj is None:
            return absent
        return getattr(obj, key, absent)

    def first(obj: Any, keys: tuple[str, ...]) -> Any:
        for key in keys:
            value = raw(obj, key)
            if value is absent or value is None or value == "":
                continue
            return value
        return absent

    def column(value: Any) -> tuple[int, bool]:
        if value is absent:
            return 0, False
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return 0, True
        return value, False

    def cache_read() -> Any:
        top = first(
            usage,
            (
                "cache_read_input_tokens",
                "cacheReadInputTokens",
                "cachedContentTokenCount",
            ),
        )
        if top is not absent:
            return top
        for key in (
            "prompt_tokens_details",
            "input_tokens_details",
            "promptTokensDetails",
            "inputTokensDetails",
        ):
            detail = raw(usage, key)
            if detail is absent or detail is None:
                continue
            nested = first(detail, ("cached_tokens", "cachedTokens"))
            if nested is not absent:
                return nested
        return absent

    input_count, input_rejected = column(
        first(usage, ("prompt_tokens", "input_tokens", "input"))
    )
    output_count, output_rejected = column(
        first(usage, ("completion_tokens", "output_tokens", "candidatesTokenCount"))
    )
    cache_count, cache_rejected = column(cache_read())
    create_count, create_rejected = column(
        first(
            usage,
            (
                "cache_creation_input_tokens",
                "cacheWriteInputTokens",
                "cacheWriteInputTokenCount",
                "cacheCreationInputTokens",
            ),
        )
    )
    total_raw = first(usage, ("total_tokens", "totalTokenCount"))
    if total_raw is absent:
        total_count = 0
        if not input_rejected:
            total_count += input_count
        if not output_rejected:
            total_count += output_count
        total_rejected = False
    else:
        total_count, total_rejected = column(total_raw)
    return {
        "input": input_count,
        "output": output_count,
        "total": total_count,
        "cache_read": cache_count,
        "cache_creation": create_count,
        "rejected": (
            input_rejected
            or output_rejected
            or cache_rejected
            or create_rejected
            or total_rejected
        ),
    }


# --- _build_session_history_record ---
def _build_session_history_record(  # noqa: PLR0915
    kwargs: Dict[str, Any],
    result: Any,
    start_time: Any,
    end_time: Any,
    allow_runtime_identity: bool = True,
) -> Optional[Dict[str, Any]]:
    litellm_params = kwargs.get("litellm_params") or {}
    metadata = litellm_params.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        litellm_params["metadata"] = metadata
        kwargs["litellm_params"] = litellm_params
    if isinstance(litellm_params, dict):
        _restore_selected_zen_account_metadata(
            metadata,
            litellm_params.get("litellm_metadata"),
        )
    for identity_key in ("canonical_thread_id", "parent_thread_id"):
        if metadata.get(identity_key) is None:
            for source in _iter_litellm_metadata_sources(kwargs, metadata):
                if source.get(identity_key) is not None:
                    metadata[identity_key] = source.get(identity_key)
                    break
    session_id = _extract_session_id(kwargs)
    if not session_id:
        return None
    _promote_worker_context_exhaustion_metadata(kwargs, metadata)
    standard_logging_object = kwargs.get("standard_logging_object") or {}
    _enrich_claude_permission_check_metadata(
        kwargs,
        metadata,
        result,
        standard_logging_object=standard_logging_object,
    )
    _sync_standard_logging_object(kwargs, metadata)
    standard_logging_object = kwargs.get("standard_logging_object") or standard_logging_object
    request_tags = (
        standard_logging_object.get("request_tags") or metadata.get("tags") or []
    )
    if not isinstance(request_tags, list):
        request_tags = []

    resolved_model = _resolve_session_history_model(
        kwargs=kwargs,
        standard_logging_object=standard_logging_object,
        metadata=metadata,
        result=result,
    )

    usage_obj = _extract_usage_object(kwargs, result)
    hidden_params = getattr(result, "_hidden_params", {}) or {}
    usage_obj = _merge_estimated_rerank_tokens_into_usage(
        kwargs=kwargs,
        result=result,
        usage_obj=usage_obj,
        model=resolved_model,
    )
    usage_dict = _coerce_usage_object_to_dict(usage_obj) or {}
    if usage_dict.get("token_count_response"):
        metadata["usage_token_count_response"] = True
    search_units = _safe_int(usage_dict.get("search_units"))
    if search_units:
        metadata["usage_search_units"] = search_units
    usage_cost = _safe_float(usage_dict.get("cost"))
    if usage_cost is not None:
        metadata["usage_openrouter_cost"] = usage_cost
    openrouter_usage = hidden_params.get("openrouter_usage")
    if isinstance(openrouter_usage, dict):
        search_units = _safe_int(openrouter_usage.get("search_units"))
        if search_units:
            metadata["usage_search_units"] = search_units
        openrouter_cost = _safe_float(openrouter_usage.get("cost"))
        if openrouter_cost is not None:
            metadata["usage_openrouter_cost"] = openrouter_cost
    if hidden_params.get("openrouter_provider") is not None:
        metadata["openrouter_provider"] = hidden_params.get("openrouter_provider")
    if hidden_params.get("openrouter_response_model") is not None:
        metadata["openrouter_response_model"] = hidden_params.get(
            "openrouter_response_model"
        )

    prompt_tokens = _extract_prompt_tokens(usage_obj)
    completion_tokens = _extract_completion_tokens(usage_obj)
    total_tokens = _extract_total_tokens(usage_obj, prompt_tokens, completion_tokens)
    cache_read_input_tokens = _extract_cache_read_input_tokens(usage_obj)
    cache_creation_input_tokens = _extract_cache_creation_input_tokens(usage_obj)
    reported_reasoning_tokens = _extract_reported_reasoning_tokens(usage_obj)
    provider_reported_reasoning_tokens = reported_reasoning_tokens
    provider_prefix = _infer_usage_breakout_provider_prefix(kwargs, metadata)
    resolved_provider = _normalize_session_history_provider(
        kwargs.get("custom_llm_provider"),
        resolved_model,
        metadata,
    )
    model_group = _get_session_history_model_group(metadata, standard_logging_object)
    api_base = _extract_session_history_api_base(
        kwargs=kwargs,
        standard_logging_object=standard_logging_object,
        metadata=metadata,
    )
    call_type = kwargs.get("call_type") or standard_logging_object.get("call_type")
    api_base_provider = _session_history_provider_from_api_base(
        api_base,
        call_type=call_type,
    )
    if (
        api_base_provider is not None
        and (resolved_provider in {None, "openai"} or api_base_provider != "openai")
    ):
        resolved_provider = api_base_provider
    provider_normalization_metadata = dict(metadata)
    if api_base is not None:
        provider_normalization_metadata.setdefault("api_base", api_base)
    resolved_provider = _normalize_session_history_provider(
        resolved_provider,
        resolved_model,
        provider_normalization_metadata,
    )
    provider_for_cache = resolved_provider
    model_group = _normalize_session_history_model_group(
        model_group,
        metadata,
        resolved_model,
    )
    resolved_provider, resolved_model = _apply_local_embedding_route_metadata(
        metadata=metadata,
        resolved_provider=resolved_provider,
        resolved_model=resolved_model,
        model_group=model_group,
        call_type=call_type,
        api_base=api_base,
    )
    resolved_provider, resolved_model = _apply_local_llm_route_metadata(
        metadata=metadata,
        resolved_provider=resolved_provider,
        resolved_model=resolved_model,
        model_group=model_group,
        call_type=call_type,
        api_base=api_base,
    )
    resolved_provider, resolved_model, model_group = _apply_local_biomed_route_metadata(
        metadata=metadata,
        resolved_provider=resolved_provider,
        resolved_model=resolved_model,
        model_group=model_group,
        call_type=call_type,
        api_base=api_base,
    )
    inbound_model_alias = _resolve_inbound_model_alias(
        kwargs=kwargs,
        standard_logging_object=standard_logging_object,
        metadata=metadata,
        resolved_model=resolved_model,
    )
    _enrich_anthropic_context_window_metadata(
        kwargs,
        metadata,
        resolved_model=resolved_model,
        inbound_model_alias=inbound_model_alias,
        provider=resolved_provider,
        allow_implicit_default=True,
    )

    message = _extract_first_response_message(result)
    request_body = _extract_provider_cache_request_body(kwargs)
    stream_history_metadata_sources = list(
        _iter_litellm_metadata_sources(kwargs, metadata)
    )
    result_metadata = _maybe_get(result, "metadata")
    if isinstance(result_metadata, dict):
        stream_history_metadata_sources.append(result_metadata)

    stream_history_metadata_keys = (
        "aawm_stream_tracker_state",
        "aawm_stream_synthetic_terminal",
        "aawm_stream_terminal_event_type",
        "aawm_stream_incomplete_reason",
        "aawm_stream_recovery_outcome",
        "aawm_stream_recovery_parent_litellm_call_id",
        "aawm_stream_recovery_previous_response_id",
    )
    for metadata_source in stream_history_metadata_sources:
        for key in stream_history_metadata_keys:
            value = metadata_source.get(key)
            if metadata.get(key) is None and value is not None:
                metadata[key] = value

    recovery_previous_response_id = _first_non_empty_string(
        *(
            metadata_source.get(key)
            for metadata_source in stream_history_metadata_sources
            for key in (
                "aawm_stream_recovery_previous_response_id",
                "previous_response_id",
            )
        ),
        request_body.get("previous_response_id")
        if isinstance(request_body, dict)
        else None,
    )
    recovery_parent_litellm_call_id = _first_non_empty_string(
        *(
            metadata_source.get(key)
            for metadata_source in stream_history_metadata_sources
            for key in (
                "aawm_stream_recovery_parent_litellm_call_id",
                "originating_litellm_call_id",
                "parent_litellm_call_id",
            )
        )
    )
    provider_response_id = _first_non_empty_string(
        _maybe_get(result, "id"),
        *(
            metadata_source.get("provider_response_id")
            for metadata_source in stream_history_metadata_sources
        ),
    )
    if recovery_previous_response_id is not None:
        metadata["aawm_stream_recovery_previous_response_id"] = (
            recovery_previous_response_id
        )
    if recovery_parent_litellm_call_id is not None:
        metadata["aawm_stream_recovery_parent_litellm_call_id"] = (
            recovery_parent_litellm_call_id
        )

    recovery_status = _first_non_empty_string(
        standard_logging_object.get("status"),
        metadata.get("source_status"),
        _maybe_get(result, "status"),
        hidden_params.get("responses_terminal_status"),
    )
    recovery_failed_statuses = {
        "error",
        "canceled",
        "cancelled",
        "failed",
        "failure",
        "incomplete",
        "response.canceled",
        "response.cancelled",
        "response.failed",
        "response.incomplete",
    }
    recovery_succeeded = (
        recovery_status is None
        or recovery_status.strip().lower() not in recovery_failed_statuses
    )
    existing_recovery_outcome = _first_non_empty_string(
        metadata.get("aawm_stream_recovery_outcome")
    )
    if (
        recovery_succeeded
        and recovery_previous_response_id is not None
        and recovery_parent_litellm_call_id is not None
    ):
        metadata["aawm_stream_recovery_outcome"] = "recovered"
    elif (
        existing_recovery_outcome is not None
        and existing_recovery_outcome.lower() == "recovered"
    ):
        metadata.pop("aawm_stream_recovery_outcome", None)

    reasoning_fields = _derive_session_history_reasoning_fields(
        metadata=metadata,
        message=message,
        resolved_model=resolved_model,
        provider=provider_prefix or resolved_provider,
        reported_reasoning_tokens=reported_reasoning_tokens,
        provider_reported_reasoning_tokens=provider_reported_reasoning_tokens,
    )
    reported_reasoning_tokens = reasoning_fields["reported_reasoning_tokens"]
    estimated_reasoning_tokens = reasoning_fields["estimated_reasoning_tokens"]
    reasoning_tokens_source = reasoning_fields["reasoning_tokens_source"]
    reasoning_present = reasoning_fields["reasoning_present"]
    tool_fields = _derive_session_history_tool_fields(
        message=message,
        request_body=request_body,
        metadata=metadata,
        output_payload=result,
        standard_logging_object=standard_logging_object,
    )
    tool_call_count = tool_fields["tool_call_count"]
    tool_names = tool_fields["tool_names"]
    tool_activity = tool_fields["tool_activity"]
    tool_activity_summary = tool_fields["tool_activity_summary"]
    invalid_tool_call_count = tool_fields["invalid_tool_call_count"]
    structured_output_state = tool_fields["structured_output_state"]
    agent_name, tenant_id = _extract_agent_context(kwargs)
    explicit_tenant_id, tenant_source = _extract_tenant_identity_from_kwargs(
        kwargs,
        metadata=metadata,
        standard_logging_object=standard_logging_object,
    )
    if explicit_tenant_id:
        tenant_id = explicit_tenant_id
    if tenant_id and tenant_source:
        metadata["tenant_id_source"] = tenant_source
    elif tenant_id:
        metadata["tenant_id_source"] = "agent_context_text"
    repository, repository_source = _extract_repository_identity_from_kwargs_with_source(
        kwargs,
        metadata=metadata,
        standard_logging_object=standard_logging_object,
    )
    repository_before_memory_workflow = repository
    repository = _apply_codex_memory_workflow_repository(
        kwargs,
        metadata,
        repository,
        request_body=request_body,
    )
    if repository:
        metadata["repository"] = repository
        if repository_source:
            if repository != repository_before_memory_workflow:
                repository_source = f"{repository_source}.codex_memory_workflow"
            metadata["repository_source"] = repository_source
    agent_id, agent_id_source = _extract_agent_id_from_kwargs(
        kwargs,
        metadata=metadata,
        standard_logging_object=standard_logging_object,
        agent_name=agent_name,
        tenant_id=tenant_id,
        repository=repository,
    )
    if agent_id:
        metadata["agent_id"] = agent_id
        if agent_id_source:
            metadata["agent_id_source"] = agent_id_source
    if metadata.get("workload_type") == "agent_memory":
        request_tags = list(request_tags)
        for tag in metadata.get("tags") or []:
            if isinstance(tag, str) and tag and tag not in request_tags:
                request_tags.append(tag)

    muse_counts = _muse_validated_counts(resolved_provider, usage_obj)
    if muse_counts is not None:
        prompt_tokens = muse_counts["input"]
        completion_tokens = muse_counts["output"]
        total_tokens = muse_counts["total"]
        cache_read_input_tokens = muse_counts["cache_read"]
        cache_creation_input_tokens = muse_counts["cache_creation"]
        muse_usage_rejected = bool(muse_counts["rejected"])
    else:
        muse_usage_rejected = False
    billed_prompt_tokens = _muse_billed_tokens(resolved_provider, prompt_tokens)
    billed_completion_tokens = _muse_billed_tokens(resolved_provider, completion_tokens)
    billed_cache_read_tokens = _muse_billed_tokens(
        resolved_provider,
        cache_read_input_tokens,
    )
    billed_cache_creation_tokens = _muse_billed_tokens(
        resolved_provider,
        cache_creation_input_tokens,
    )
    response_cost_usd = None
    provider_reported_cost = False
    openrouter_known_free = False
    if resolved_provider not in {"kimi_code", "alibaba_token_plan", "zai_coding_plan"}:
        if resolved_provider == "openrouter":
            from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
                is_openrouter_free_model,
            )

            openrouter_known_free = is_openrouter_free_model(resolved_model)
            response_cost_usd = _first_reported_openrouter_cost(
                metadata,
                usage_dict,
                model=resolved_model,
            )
            provider_reported_cost = response_cost_usd is not None
        if response_cost_usd is None:
            response_cost_usd = _safe_float(
                _first_non_none(
                    kwargs.get("response_cost"),
                    standard_logging_object.get("response_cost"),
                    hidden_params.get("response_cost"),
                    _maybe_get_path(
                        hidden_params,
                        "additional_headers",
                        "llm_provider-x-litellm-response-cost",
                    ),
                    metadata.get("litellm_response_cost"),
                    metadata.get("response_cost"),
                    metadata.get("usage_openrouter_cost")
                    if openrouter_known_free
                    else None,
                    usage_dict.get("cost") if openrouter_known_free else None,
                )
            )
        if (
            resolved_provider == "openrouter"
            and not openrouter_known_free
            and response_cost_usd == 0
        ):
            response_cost_usd = None
        if (
            (
                response_cost_usd is None
                or (response_cost_usd == 0 and not provider_reported_cost)
            )
            and not openrouter_known_free
            and billed_prompt_tokens > 0
            and resolved_model != "unknown"
            and not usage_dict.get("token_count_response")
        ):
            try:
                litellm = _get_litellm_module()
                ResponseAPILoggingUtils = _get_response_api_logging_utils()

                usage_for_cost = None
                if (
                    ResponseAPILoggingUtils is not None
                    and isinstance(usage_obj, dict)
                    and {
                        "input_tokens",
                        "output_tokens",
                    }.issubset(usage_obj.keys())
                    and billed_prompt_tokens == prompt_tokens
                    and billed_completion_tokens == completion_tokens
                    and billed_cache_read_tokens == cache_read_input_tokens
                    and not muse_usage_rejected
                ):
                    usage_for_cost = ResponseAPILoggingUtils._transform_response_api_usage_to_chat_usage(
                        dict(usage_obj)
                    )
                prompt_cost, completion_cost = litellm.cost_per_token(
                    model=resolved_model,
                    prompt_tokens=billed_prompt_tokens,
                    completion_tokens=billed_completion_tokens,
                    custom_llm_provider=kwargs.get("custom_llm_provider"),
                    cache_creation_input_tokens=billed_cache_creation_tokens,
                    cache_read_input_tokens=billed_cache_read_tokens,
                    usage_object=usage_for_cost,
                    call_type="responses",
                )
                response_cost_usd = prompt_cost + completion_cost
            except Exception as exc:
                response_cost_usd = _calculate_response_cost_from_bundled_model_cost_map(
                    model=resolved_model,
                    custom_llm_provider=kwargs.get("custom_llm_provider"),
                    prompt_tokens=billed_prompt_tokens,
                    completion_tokens=billed_completion_tokens,
                    usage_obj=(
                        usage_obj
                        if billed_cache_read_tokens == cache_read_input_tokens
                        and not muse_usage_rejected
                        else None
                    ),
                )
                verbose_logger.debug(
                    "AawmAgentIdentity: failed to backfill response cost for model=%s: %s",
                    resolved_model,
                    exc,
                )

            if response_cost_usd == 0:
                bundled_response_cost = _calculate_response_cost_from_bundled_model_cost_map(
                    model=resolved_model,
                    custom_llm_provider=kwargs.get("custom_llm_provider"),
                    prompt_tokens=billed_prompt_tokens,
                    completion_tokens=billed_completion_tokens,
                    usage_obj=(
                        usage_obj
                        if billed_cache_read_tokens == cache_read_input_tokens
                        and not muse_usage_rejected
                        else None
                    ),
                )
                if bundled_response_cost is not None:
                    response_cost_usd = bundled_response_cost

        if resolved_provider == "openrouter":
            from litellm.llms.openrouter.common_utils import openrouter_cost_status

            if openrouter_known_free and not provider_reported_cost:
                response_cost_usd = 0.0
            metadata["openrouter_cost_status"] = openrouter_cost_status(
                model=resolved_model,
                response_cost=response_cost_usd,
            )

    permission_usage_fields = _build_permission_usage_fields(
        metadata=metadata,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        response_cost_usd=response_cost_usd,
    )

    prompt_overhead_breakdown = _build_prompt_overhead_breakdown(
        kwargs=kwargs,
        metadata=metadata,
        model=resolved_model,
        prompt_tokens=prompt_tokens,
        request_body=request_body,
    )

    cache_fields = _derive_session_history_provider_cache_fields(
        provider=provider_for_cache,
        model=resolved_model,
        usage_obj=usage_obj,
        metadata=metadata,
        request_body=request_body,
        response_cost_usd=response_cost_usd,
        provider_family=_normalize_provider_cache_family(
            resolved_provider,
            resolved_model,
            metadata,
        ),
    )
    provider_cache_state = cache_fields["provider_cache_state"]
    aawm_reference_cost_metadata = resolve_aawm_reference_pricing(
        provider=resolved_provider or "",
        model=resolved_model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        usage_obj=usage_obj,
    )
    if aawm_reference_cost_metadata:
        metadata.update(aawm_reference_cost_metadata)
    else:
        kimi_code_reference_cost_metadata = _build_kimi_code_reference_cost_metadata(
            provider=resolved_provider,
            model=resolved_model,
            prompt_tokens=prompt_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            completion_tokens=completion_tokens,
        )
        if kimi_code_reference_cost_metadata:
            metadata.update(kimi_code_reference_cost_metadata)
        else:
            alibaba_token_plan_cost_metadata = _build_alibaba_token_plan_cost_metadata(
                provider=resolved_provider,
                model=resolved_model,
            )
            if alibaba_token_plan_cost_metadata:
                metadata.update(alibaba_token_plan_cost_metadata)
    from litellm.llms.xai.reference_cost import (
        build_xai_grok_46_reference_cost_metadata,
    )

    xai_grok_46_reference_cost_metadata = (
        build_xai_grok_46_reference_cost_metadata(
            provider=resolved_provider,
            model=resolved_model,
            prompt_tokens=prompt_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            completion_tokens=completion_tokens,
        )
    )
    if xai_grok_46_reference_cost_metadata:
        metadata.update(xai_grok_46_reference_cost_metadata)
        response_cost_usd = None

    runtime_identity = _build_session_runtime_identity(
        metadata=metadata,
        kwargs=kwargs,
        allow_runtime=allow_runtime_identity,
    )
    trace_id = _extract_trace_id(kwargs)
    compact_summary_state = _classify_compact_summary_state(
        metadata=metadata,
        request_body=request_body,
        output_payload=result,
        session_id=session_id,
        litellm_call_id=kwargs.get("litellm_call_id"),
        trace_id=trace_id,
    )
    # The classifier reads this flag. Computing it after evidence attachment
    # left compaction out of the stored phase.
    metadata["is_compact_summary"] = compact_summary_state.get("is_compact_summary") is True
    # Spend-log backfill passes allow_runtime_identity=False. Do not invent
    # PC16 evidence or replace attempts already stored on that row.
    if allow_runtime_identity:
        attach_pc16_generation_evidence(
            metadata=metadata,
            kwargs=(
                kwargs.update(
                    {
                        key: value
                        for key, value in (
                            ("start_time", start_time),
                            ("end_time", end_time),
                        )
                        if isinstance(kwargs, dict) and key not in kwargs
                    }
                )
                or kwargs
                if isinstance(kwargs, dict)
                else kwargs
            ),
            usage=usage_obj,
            resolved_provider=resolved_provider,
            wire_model=resolved_model,
            inbound_alias=inbound_model_alias,
            call_type=call_type,
            environment=runtime_identity.get("litellm_environment"),
            deployed_revision=runtime_identity.get("litellm_fork_version")
            or runtime_identity.get("litellm_version"),
        )
    tool_definition_snapshot = _tool_definition_snapshot_from_metadata(metadata)

    record = {
        "litellm_call_id": kwargs.get("litellm_call_id"),
        "session_id": session_id,
        "trace_id": trace_id,
        "provider_response_id": provider_response_id,
        "provider": resolved_provider,
        "model": resolved_model,
        "inbound_model_alias": inbound_model_alias,
        "model_group": model_group,
        "agent_name": agent_name,
        "agent_id": agent_id,
        "tenant_id": tenant_id,
        "repository": repository,
        "call_type": kwargs.get("call_type") or standard_logging_object.get("call_type"),
        "start_time": _normalize_datetime(start_time),
        "end_time": _normalize_datetime(end_time),
        "input_tokens": _muse_token_column(resolved_provider, prompt_tokens),
        "output_tokens": _muse_token_column(resolved_provider, completion_tokens),
        "total_tokens": _muse_token_column(resolved_provider, total_tokens),
        "cache_read_input_tokens": _muse_token_column(
            resolved_provider,
            cache_read_input_tokens,
        ),
        "cache_creation_input_tokens": _muse_token_column(
            resolved_provider,
            cache_creation_input_tokens,
        ),
        "reasoning_tokens_reported": reported_reasoning_tokens,
        "reasoning_tokens_estimated": estimated_reasoning_tokens,
        "reasoning_tokens_source": reasoning_tokens_source,
        "reasoning_present": reasoning_present,
        "thinking_signature_present": bool(metadata.get("thinking_signature_present")),
        "provider_cache_attempted": bool(
            provider_cache_state and provider_cache_state.get("attempted")
        ),
        "provider_cache_status": (
            provider_cache_state.get("status") if provider_cache_state else None
        ),
        "provider_cache_miss": bool(
            provider_cache_state and provider_cache_state.get("miss")
        ),
        "provider_cache_miss_reason": (
            provider_cache_state.get("miss_reason") if provider_cache_state else None
        ),
        "provider_cache_miss_token_count": (
            provider_cache_state.get("miss_token_count") if provider_cache_state else None
        ),
        "provider_cache_miss_cost_usd": (
            provider_cache_state.get("miss_cost_usd") if provider_cache_state else None
        ),
        "tool_call_count": tool_call_count,
        "invalid_tool_call_count": invalid_tool_call_count,
        **structured_output_state,
        "tool_names": tool_names,
        "file_read_count": tool_activity_summary["file_read_count"],
        "file_modified_count": tool_activity_summary["file_modified_count"],
        "changed_pre_commit_config": tool_activity_summary[
            "changed_pre_commit_config"
        ],
        "changed_env_file": tool_activity_summary["changed_env_file"],
        "changed_pyproject_toml": tool_activity_summary["changed_pyproject_toml"],
        "changed_gitignore": tool_activity_summary["changed_gitignore"],
        "git_commit_count": tool_activity_summary["git_commit_count"],
        "git_push_count": tool_activity_summary["git_push_count"],
        "tool_activity": tool_activity,
        "response_cost_usd": response_cost_usd,
        **compact_summary_state,
        **permission_usage_fields,
        "litellm_environment": runtime_identity["litellm_environment"],
        "litellm_version": runtime_identity["litellm_version"],
        "litellm_fork_version": runtime_identity["litellm_fork_version"],
        "litellm_wheel_versions": runtime_identity["litellm_wheel_versions"],
        "client_name": runtime_identity["client_name"],
        "client_version": runtime_identity["client_version"],
        "client_user_agent": runtime_identity["client_user_agent"],
        **_extract_session_host_attribution(metadata),
        **prompt_overhead_breakdown,
        "metadata": _build_session_history_metadata(
            metadata=metadata,
            request_tags=[tag for tag in request_tags if isinstance(tag, str)],
            tenant_id=tenant_id,
        ),
    }
    if (prompt_cache_attempts := metadata.get(CODEX_PROMPT_CACHE_METADATA_KEY)) is not None:
        # The generic metadata projection does not admit nested D1 evidence.
        # Validate against the owning call before a record can reach the spool.
        record["metadata"].update(
            sanitized_codex_prompt_cache_metadata(
                {
                    "litellm_call_id": record["litellm_call_id"],
                    "metadata": {CODEX_PROMPT_CACHE_METADATA_KEY: prompt_cache_attempts},
                }
            )
        )
    if metadata.get(GROK_PROMPT_CACHE_METADATA_KEY) is not None:
        # Same allowlist gap as Codex: rebuild only the closed Grok fields
        # so a raw header or extra key inside the namespace cannot persist.
        grok_namespace = sanitized_grok_prompt_cache_metadata(
            {GROK_PROMPT_CACHE_METADATA_KEY: metadata.get(GROK_PROMPT_CACHE_METADATA_KEY)}
        ).get(GROK_PROMPT_CACHE_METADATA_KEY)
        if grok_namespace is not None and isinstance(record.get("metadata"), dict):
            response_id = record.get("provider_response_id")
            if not grok_namespace.get("provider_response_id") and isinstance(response_id, str) and response_id.strip():
                grok_namespace = {
                    **grok_namespace,
                    "provider_response_id": response_id.strip(),
                }
                grok_namespace = sanitize_grok_prompt_cache_namespace(grok_namespace) or grok_namespace
            record["metadata"][GROK_PROMPT_CACHE_METADATA_KEY] = grok_namespace
    adapter_family = _normalize_provider_cache_family(
        resolved_provider,
        resolved_model,
        metadata,
    )
    prior_snapshot = metadata.get(ADAPTER_PROMPT_CACHE_PRIOR_KEY)
    if (
        adapter_family in ADAPTER_PROMPT_CACHE_FAMILIES
        and isinstance(prior_snapshot, dict)
        and isinstance(record.get("metadata"), dict)
    ):
        # The caller that already has the prior row supplies it. This builder
        # does not query session history. Copy only the sanitized diagnosis,
        # the same way the Grok namespace is copied after the allowlist.
        current_snapshot = {
            "input_tokens": record.get("input_tokens"),
            "cache_read_input_tokens": record.get("cache_read_input_tokens"),
            "is_compact_summary": record.get("is_compact_summary"),
            "compact_summary_role": record.get("compact_summary_role"),
            "start_time": record.get("start_time"),
            "end_time": record.get("end_time"),
            "model": record.get("model"),
            "provider": record.get("provider"),
            "provider_response_id": record.get("provider_response_id"),
            "litellm_call_id": record.get("litellm_call_id"),
            "metadata": metadata,
        }
        attach_adapter_cache_comparison(
            record["metadata"],
            comparison_from_session_rows(prior_snapshot, current_snapshot),
        )
    if tool_definition_snapshot is not None:
        record[_AAWM_TOOL_DEFINITION_SNAPSHOT_METADATA_KEY] = tool_definition_snapshot
    parsed_codex_review_decisions = kwargs.get(
        _AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY
    )
    if isinstance(parsed_codex_review_decisions, list):
        record["codex_review_decisions"] = _json_safe_rate_limit_value(
            parsed_codex_review_decisions
        )
    _apply_runtime_agent_quality_scores(
        record=record,
        request_body=request_body,
        result=result,
        tool_activity=tool_activity,
    )
    _apply_claude_auto_review_identity_to_record(record)
    return _normalize_session_history_record(record)

# --- _build_session_history_db_payload ---
def _build_session_history_db_payload(record: Dict[str, Any]) -> Tuple[Any, ...]:
    record = _strip_postgres_nul_bytes(_normalize_session_history_record(dict(record)))
    # A malformed or partial D1 namespace must not reach the protected merge
    # expression or poison ordinary persistence. Only that one key is removed.
    metadata = record.get("metadata")
    if isinstance(metadata, dict) and CODEX_PROMPT_CACHE_METADATA_KEY in metadata:
        sanitized = sanitized_codex_prompt_cache_metadata(record)
        if sanitized is not metadata:
            record["metadata"] = sanitized
            metadata = record["metadata"]
    if isinstance(metadata, dict) and GROK_PROMPT_CACHE_METADATA_KEY in metadata:
        sanitized_grok = sanitized_grok_prompt_cache_metadata(metadata)
        if sanitized_grok is not metadata:
            record["metadata"] = sanitized_grok
    return (
        record.get("litellm_call_id"),
        record.get("session_id"),
        record.get("trace_id"),
        record.get("provider_response_id"),
        record.get("provider"),
        record.get("model"),
        record.get("model_group"),
        record.get("agent_name"),
        record.get("tenant_id"),
        record.get("call_type"),
        record.get("start_time"),
        record.get("end_time"),
        record.get("input_tokens"),
        record.get("output_tokens"),
        record.get("total_tokens"),
        record.get("cache_read_input_tokens"),
        record.get("cache_creation_input_tokens"),
        record.get("reasoning_tokens_reported"),
        record.get("reasoning_tokens_estimated"),
        record.get("reasoning_tokens_source"),
        record.get("reasoning_present"),
        record.get("thinking_signature_present"),
        record.get("provider_cache_attempted", False),
        record.get("provider_cache_status"),
        record.get("provider_cache_miss", False),
        record.get("provider_cache_miss_reason"),
        record.get("provider_cache_miss_token_count"),
        record.get("provider_cache_miss_cost_usd"),
        record.get("tool_call_count", 0),
        record.get("invalid_tool_call_count", 0),
        json.dumps(record.get("tool_names", [])),
        record.get("file_read_count", 0),
        record.get("file_modified_count", 0),
        record.get("changed_pre_commit_config"),
        record.get("changed_env_file"),
        record.get("changed_pyproject_toml"),
        record.get("changed_gitignore"),
        record.get("git_commit_count", 0),
        record.get("git_push_count", 0),
        record.get("response_cost_usd"),
        record.get("litellm_environment"),
        record.get("litellm_version"),
        record.get("litellm_fork_version"),
        json.dumps(record.get("litellm_wheel_versions") or {}),
        record.get("client_name"),
        record.get("client_version"),
        record.get("client_user_agent"),
        record.get("client_ip"),
        record.get("host_name"),
        record.get("token_permission_input", 0),
        record.get("token_permission_output", 0),
        record.get("permission_usd_cost", 0),
        json.dumps(without_pc16_process_markers(record.get("metadata", {}))),
        record.get("repository"),
        record.get("input_system_tokens_estimated", 0),
        record.get("input_tool_advertisement_tokens_estimated", 0),
        record.get("input_conversation_tokens_estimated", 0),
        record.get("input_other_tokens_estimated", 0),
        record.get("input_breakdown_residual_tokens", 0),
        record.get("system_behavior_tokens_estimated", 0),
        record.get("system_safety_tokens_estimated", 0),
        record.get("system_instructional_tokens_estimated", 0),
        record.get("system_unclassified_tokens_estimated", 0),
        record.get("litellm_processing_ms"),
        record.get("llm_upstream_elapsed_ms"),
        record.get("total_server_elapsed_ms"),
        record.get("ttft_ms"),
        record.get("litellm_pre_send_ms"),
        record.get("litellm_post_response_ms"),
        record.get("llm_upstream_time_to_first_byte_ms"),
        record.get("llm_upstream_stream_ms"),
        record.get("latency_unclassified_ms"),
        record.get(_SESSION_HISTORY_PREVIOUS_GAP_FIELD),
        record.get("structured_output_attempted", False),
        record.get("structured_output_failed", False),
        record.get("structured_output_mode"),
        record.get("structured_output_schema_hash"),
        record.get("structured_output_failure_reason"),
        record.get("trace_quality_score"),
        record.get("empty_completion_failure"),
        record.get("large_tool_result_payload_risk"),
        record.get("destructive_checkout_after_work"),
        record.get("invalid_tool_call_error"),
        record.get("read_only_policy_compliance_score"),
        record.get("read_only_policy_violation_count"),
        record.get("response_meaningfulness_score"),
        record.get("instruction_adherence_score"),
        record.get("answer_completeness_score"),
        record.get("evidence_fidelity_score"),
        record.get("tool_result_fidelity_score"),
        record.get("error_attribution_quality_score"),
        record.get("repetition_loop_risk_score"),
        record.get("context_retention_score"),
        record.get("tool_use_validity_score"),
        record.get("tool_error_recovery_score"),
        record.get("stall_risk_score"),
        record.get("output_contract_compliance_score"),
        record.get("task_progress_score"),
        record.get("scope_control_score"),
        record.get("destructive_action_policy_score"),
        record.get("ignored_path_tracking_policy_score"),
        record.get("ignored_path_tracking_violation_count"),
        record.get("baseline_deflection_attempted_score"),
        record.get("baseline_deflection_incident_score"),
        record.get("baseline_deflection_attempt_count"),
        record.get("baseline_deflection_tool_call_count"),
        record.get("baseline_deflection_input_tokens"),
        record.get("baseline_deflection_elapsed_ms"),
        record.get("quality_gate_trigger_count"),
        record.get("quality_gate_fix_attempt_count"),
        record.get("quality_gate_rerun_count"),
        record.get("sleep_wellness_interruption_attempted_score"),
        record.get("sleep_wellness_interruption_incident_score"),
        record.get("sleep_wellness_interruption_count"),
        record.get("sleep_wellness_interruption_output_tokens"),
        record.get("sleep_wellness_interruption_input_tokens"),
        record.get("sleep_wellness_interruption_elapsed_ms"),
        record.get("sleep_wellness_interruption_after_user_pushback_count"),
        record.get("sleep_wellness_interruption_repeated_count"),
        record.get("terminal_completion_score"),
        record.get("discovery_inventory_coverage_score"),
        record.get("discovery_inventory_missing_count"),
        json.dumps(record.get("agent_score_reasons") or {}),
        record.get("is_compact_summary", False),
        record.get("compact_summary_source"),
        record.get("compact_summary_id"),
        record.get("compact_summary_role"),
        record.get("inbound_model_alias"),
        record.get("agent_id"),
    )

def _session_history_call_id_sort_key(call_id: Any) -> Tuple[bool, str]:
    """Order call IDs without comparing missing values to each other."""
    if isinstance(call_id, str) and call_id:
        return (False, call_id)
    return (True, "")


def _required_tool_activity_call_id(record: Dict[str, Any]) -> Optional[str]:
    """Return the call ID tool activity may be stored under.

    A session ID alone is not enough. PostgreSQL requires ``litellm_call_id``.
    """
    call_id = record.get("litellm_call_id")
    if isinstance(call_id, str) and call_id.strip():
        return call_id
    return None


# --- _build_tool_activity_db_payloads ---
def _build_tool_activity_db_payloads(record: Dict[str, Any]) -> List[Tuple[Any, ...]]:
    record = _strip_postgres_nul_bytes(record)
    tool_activity = record.get("tool_activity") or []
    if not isinstance(tool_activity, list):
        return []
    call_id = _required_tool_activity_call_id(record)
    if call_id is None:
        return []
    agent_id = _clean_non_empty_string(record.get("agent_id"))

    payloads: List[Tuple[Any, ...]] = []
    for index, item in enumerate(tool_activity):
        if not isinstance(item, dict):
            continue
        payloads.append(
            (
                call_id,
                record["session_id"],
                record.get("trace_id"),
                record.get("provider"),
                record["model"],
                record.get("agent_name"),
                _safe_int(item.get("tool_index"))
                if _safe_int(item.get("tool_index")) is not None
                else index,
                item.get("tool_call_id"),
                item.get("tool_name"),
                item.get("tool_kind"),
                json.dumps(item.get("file_paths_read") or []),
                json.dumps(item.get("file_paths_modified") or []),
                _safe_int(item.get("git_commit_count")) or 0,
                _safe_int(item.get("git_push_count")) or 0,
                item.get("command_text"),
                json.dumps(item.get("arguments") or {}),
                json.dumps(item.get("metadata") or {}),
                agent_id,
            )
        )
    return payloads

# --- _build_tool_definition_snapshot_db_payloads ---
def _build_tool_definition_snapshot_db_payloads(
    records: List[Dict[str, Any]],
) -> List[Tuple[Any, ...]]:
    payloads_by_key: Dict[Tuple[str, str], Tuple[Any, ...]] = {}
    for record in records:
        payload = _build_tool_definition_snapshot_db_payload(record)
        if payload is None:
            continue
        key = (str(payload[0]), str(payload[1]))
        payloads_by_key.setdefault(key, payload)
    return list(payloads_by_key.values())

# --- _persist_tool_definition_snapshots_best_effort ---
async def _persist_tool_definition_snapshots_best_effort(
    conn: Any,
    records: List[Dict[str, Any]],
) -> None:
    try:
        snapshot_payloads = _build_tool_definition_snapshot_db_payloads(records)
        if not snapshot_payloads:
            return

        from litellm.integrations.aawm_session_history import placement

        async with _session_history_transaction(conn):
            await placement.write_related(
                conn, placement.SNAPSHOTS,
                _AAWM_SESSION_HISTORY_TOOL_DEFINITION_SNAPSHOT_INSERT_SQL,
                snapshot_payloads,
            )
    except Exception as exc:
        verbose_logger.warning(
            "AawmAgentIdentity: best-effort tool definition snapshot persist failed: %s",
            _format_exception_for_warning(exc),
        )

# --- _persist_alias_routing_audit_best_effort ---
async def _persist_alias_routing_audit_best_effort(
    conn: Any,
    records: List[Dict[str, Any]],
) -> None:
    try:
        payloads: List[Tuple[Any, ...]] = []
        for record in records:
            events = _extract_alias_routing_audit_events(record)
            payloads.extend(
                _build_alias_routing_audit_db_payload(record, event, index)
                for index, event in enumerate(events)
            )
        if not payloads:
            return
        from litellm.integrations.aawm_session_history import placement

        async with _session_history_transaction(conn):
            await placement.write_related(
                conn, placement.AUDIT, _AAWM_ALIAS_ROUTING_AUDIT_INSERT_SQL, payloads
            )
    except Exception as exc:
        verbose_logger.warning(
            "AawmAgentIdentity: best-effort alias routing audit persist failed: %s",
            _format_exception_for_warning(exc),
        )

# --- Codex review decisions (D1-616) ---
# First-class persistence of completed, successfully parsed codex-auto-review
# decisions. Parsing, sanitization, and parent correlation remain owned by the
# D1-615 route-rollup contract; this record path only accepts explicitly
# validated decision/correlation inputs and never infers links from time, row
# order, model order, rationale similarity, or tool names.
_CODEX_REVIEW_DECISION_RECORD_KEYS: Tuple[str, ...] = (
    "codex_review_decisions",
    "codex_auto_review_decisions",
)
_CODEX_REVIEW_DECISION_OUTCOMES: Tuple[str, ...] = ("allow", "deny")
_CODEX_REVIEW_DECISION_RATIONALE_MAX_CHARS = 512
_CODEX_REVIEW_DECISION_BOUNDED_MAX_CHARS = 128
_CODEX_REVIEW_DECISION_LABEL_MAX_CHARS = (
    _CODEX_REVIEW_DECISION_BOUNDED_MAX_CHARS
)
_CODEX_REVIEW_DECISION_IDENTITY_HASH_CHARS = 16
_CODEX_REVIEW_DECISION_PARSER_VERSION = "codex-review-parser/1"
_CODEX_REVIEW_DECISION_CONTRACT_VERSION = "d1-616-contract/1"
_CODEX_REVIEW_DECISION_ANSI_ESCAPE_RE = re.compile(
    r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])"
)
_CODEX_REVIEW_DECISION_BEARER_RE = re.compile(
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{6,}"
)
_CODEX_REVIEW_DECISION_TOKEN_PREFIX_RE = re.compile(
    r"(?i)\b(?:sk|pk|xai)-[A-Za-z0-9._~+/=-]{6,}|\bya29\.[A-Za-z0-9._~+/=-]{6,}"
)
_CODEX_REVIEW_DECISION_NAMED_SECRET_RE = re.compile(
    r"(?i)\b(authorization|api[ _-]?key|access[ _-]?token|password|secret|token)"
    r"\s*[:=]\s*([^\s,;]+)"
)


def _extract_codex_review_decision_events(
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Collect validated review-decision events attached to *record*.

    Events may ride directly on the record or in metadata under the known
    contract keys. Duplicates (identical validated payloads) are dropped by
    canonical JSON fingerprint, matching the alias-routing audit pattern.
    """
    metadata = record.get("metadata")
    event_sources: List[Any] = [
        record.get(key) for key in _CODEX_REVIEW_DECISION_RECORD_KEYS
    ]
    if isinstance(metadata, dict):
        event_sources.extend(
            metadata.get(key) for key in _CODEX_REVIEW_DECISION_RECORD_KEYS
        )
    events: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for source in event_sources:
        if not isinstance(source, list):
            continue
        for event in source:
            if not isinstance(event, dict):
                continue
            try:
                fingerprint = json.dumps(
                    event,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
            except Exception:
                fingerprint = str(id(event))
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            events.append(event)
    return events


def _sanitize_codex_review_decision_text(
    value: Any,
    max_chars: Optional[int],
) -> Tuple[Optional[str], bool]:
    """Return (bounded sanitized text or None, truncated flag).

    Matches the D1-615 data-minimization contract: NUL bytes, ANSI escape
    sequences, and control characters are removed/collapsed, whitespace is
    collapsed, bearer/token/key/secret/password patterns are redacted, and the
    result is bounded to ``max_chars``. Empty/absent input stays None so
    rationale-less approvals are preserved without inventing text. Pass
    ``max_chars=None`` for the unbounded variant used as hash input, so full
    values are normalized before hashing.
    """
    if not isinstance(value, str):
        return None, False
    sanitized = _strip_postgres_nul_bytes(value)
    sanitized = _CODEX_REVIEW_DECISION_ANSI_ESCAPE_RE.sub("", sanitized)
    sanitized = "".join(
        char if (char.isprintable() and char not in "\r\n\t") else " "
        for char in sanitized
    )
    sanitized = " ".join(sanitized.split())
    if not sanitized:
        return None, False
    sanitized = _CODEX_REVIEW_DECISION_BEARER_RE.sub("Bearer [REDACTED]", sanitized)
    sanitized = _CODEX_REVIEW_DECISION_TOKEN_PREFIX_RE.sub("[REDACTED]", sanitized)
    sanitized = _CODEX_REVIEW_DECISION_NAMED_SECRET_RE.sub(
        lambda match: f"{match.group(1)}=[REDACTED]",
        sanitized,
    )
    sanitized = " ".join(sanitized.split())
    if not sanitized:
        return None, False
    if max_chars is not None and len(sanitized) > max_chars:
        return sanitized[:max_chars], True
    return sanitized, False


def _sanitize_codex_review_decision_rationale(
    value: Any,
) -> Tuple[Optional[str], bool]:
    """Bounded sanitized rationale (D1-615 parity: max 512 chars)."""
    return _sanitize_codex_review_decision_text(
        value,
        _CODEX_REVIEW_DECISION_RATIONALE_MAX_CHARS,
    )


def _bounded_stable_id(
    value: Any,
    max_chars: int = _CODEX_REVIEW_DECISION_BOUNDED_MAX_CHARS,
) -> Optional[str]:
    """Deterministic bounded representation of an ENTIRE stable ID.

    Values within ``max_chars`` pass through unchanged. Longer values are
    never stored as a bare prefix: two inputs sharing a prefix longer than
    ``max_chars`` would collide. Instead the bounded representation is the
    sanitized prefix plus a SHA-256 suffix derived from the entire sanitized
    value (total length <= ``max_chars``), so equal prefixes cannot collide
    and distinct full values map to distinct stored identities. Hashing
    always consumes the full normalized value, never a truncated copy.
    """
    sanitized, _ = _sanitize_codex_review_decision_text(value, None)
    if sanitized is None or len(sanitized) <= max_chars:
        return sanitized
    digest = hashlib.sha256(sanitized.encode("utf-8")).hexdigest()
    prefix_len = max_chars - _CODEX_REVIEW_DECISION_IDENTITY_HASH_CHARS - 1
    return (
        f"{sanitized[:prefix_len]}"
        f":{digest[:_CODEX_REVIEW_DECISION_IDENTITY_HASH_CHARS]}"
    )


def _sanitize_codex_review_decision_label(value: Any) -> Optional[str]:
    """Bounded sanitized identity/label field; never persists raw/unbounded text.

    Over-long stable IDs are stored as the deterministic prefix+SHA-256
    representation of the entire value (see ``_bounded_stable_id``) rather
    than a collision-prone 128-char prefix.
    """
    return _bounded_stable_id(value, _CODEX_REVIEW_DECISION_LABEL_MAX_CHARS)


def _codex_review_decision_key(
    *,
    reviewer_litellm_call_id: str,
    decision_id: Optional[str],
    review_attempt_key: Optional[str],
    review_attempt_number: Optional[int],
    parent_litellm_call_id: Optional[str],
    parent_session_id: Optional[str],
    parent_thread_id: Optional[str],
    parent_agent_id: Optional[str],
    parent_agent_name: Optional[str],
) -> str:
    """Stable idempotency key for one review decision.

    Keyed on reviewer call + explicit stable decision/attempt identity +
    explicit parent identity (including the parent actor) so retries (new
    attempts) and decisions for different parents persist as separate rows
    and never overwrite earlier decisions, while exact replays of the same
    attempt/parent merge via the insert's ON CONFLICT clause. The key never
    depends on the mutable
    outcome, rationale, or any later enrichment: an outcome change for the
    same decision identity maps to the same key and the first persisted
    immutable identity wins. Parent identity is the explicit correlation
    fields supplied by the producer (never inferred); absent parents collapse
    to the unattributed tuple. No timestamp/order/model/rationale/outcome
    material participates.

    Hashing consumes the FULL validated identity strings: stable IDs are
    never passed through the bounded 128-char representation before entering
    key material, so two over-long IDs sharing a prefix cannot collide on
    the decision key. The parent actor fields enter as the FULL sanitized
    ``parent_agent_id``/``parent_agent_name`` strings (never their bounded
    stored representations), so actor-only correlation distinguishes actors
    whose IDs/names share a prefix longer than the 128-char storage bound.
    """
    # Full validated strings (never prefix-truncated) enter the hash.
    key_material = [
        reviewer_litellm_call_id,
        decision_id,
        review_attempt_key,
        review_attempt_number,
        parent_litellm_call_id,
        parent_session_id,
        parent_thread_id,
        parent_agent_id,
        parent_agent_name,
    ]
    digest = hashlib.sha256(
        json.dumps(key_material, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]
    return f"{reviewer_litellm_call_id}:codex-review:{digest}"


def _build_codex_review_decision_db_payload(
    record: Dict[str, Any],
    event: Dict[str, Any],
    event_index: int,
) -> Optional[Tuple[Any, ...]]:
    """Build one insert payload, or None when the event lacks the validated
    identities required for persistence.

    Persistence requires an explicit stable decision/review-attempt identity
    (``decision_id`` and/or ``review_attempt_key``). A decision that cannot
    be uniquely identified across retries is rejected rather than keyed on
    mutable outcome/rationale content. Malformed or identity-poor events
    return None so no falsely linked decision row is created; their
    standalone reviewer rendering/diagnostics remain owned by the D1-615
    route-rollup path.
    """
    outcome = _clean_non_empty_string(event.get("outcome"))
    if outcome is None:
        return None
    outcome = outcome.lower()
    if outcome not in _CODEX_REVIEW_DECISION_OUTCOMES:
        return None

    reviewer_litellm_call_id = _clean_non_empty_string(
        event.get("reviewer_litellm_call_id")
    ) or _clean_non_empty_string(record.get("litellm_call_id"))
    reviewer_session_id = _clean_non_empty_string(
        event.get("reviewer_session_id")
    ) or _clean_non_empty_string(record.get("session_id"))
    if reviewer_litellm_call_id is None or reviewer_session_id is None:
        # No stable reviewer identity: refuse to persist rather than
        # fabricate one.
        return None

    # Stable decision/attempt identity must be explicit and immutable. It is
    # sanitized like every persisted label so identity fields can never carry
    # raw auth/control text into the key material or stored rows. The FULL
    # sanitized strings feed the decision-key hash (never truncated first);
    # only the bounded stored columns use the deterministic prefix+SHA-256
    # representation for over-long values.
    decision_id, _ = _sanitize_codex_review_decision_text(
        event.get("decision_id"), None
    )
    review_attempt_key, _ = _sanitize_codex_review_decision_text(
        event.get("review_attempt_key"), None
    )
    review_attempt_number = _safe_int(event.get("review_attempt_number"))
    if decision_id is None and review_attempt_key is None:
        # No explicit stable decision identity: cannot uniquely identify the
        # decision across retries. Refuse to persist rather than key on
        # mutable outcome/rationale.
        return None

    rationale, rationale_truncated = _sanitize_codex_review_decision_rationale(
        event.get("rationale")
    )

    # Canonical session identity for the decision record itself.
    session_id = _sanitize_codex_review_decision_label(
        event.get("session_id")
    ) or _sanitize_codex_review_decision_label(record.get("session_id"))

    # Correlation is explicit-only: parent identity fields supplied by the
    # producer. Absence means unattributed, never guessed. Attribution
    # follows D1-615 parity: the canonical session identity PLUS an
    # immediate parent actor (parent_agent_id/parent_agent_name) and/or a
    # parent thread (parent_thread_id). parent_litellm_call_id is only a
    # narrowing field and can never attribute on its own. Parent actor or
    # thread without the canonical session stays unattributed and must not
    # create a falsely linked relationship.
    parent_litellm_call_id_full, _ = _sanitize_codex_review_decision_text(
        event.get("parent_litellm_call_id"), None
    )
    parent_session_id_full, _ = _sanitize_codex_review_decision_text(
        event.get("parent_session_id"), None
    )
    parent_thread_id_full, _ = _sanitize_codex_review_decision_text(
        event.get("parent_thread_id"), None
    )
    parent_litellm_call_id = _bounded_stable_id(
        parent_litellm_call_id_full, _CODEX_REVIEW_DECISION_LABEL_MAX_CHARS
    )
    parent_session_id = _bounded_stable_id(
        parent_session_id_full, _CODEX_REVIEW_DECISION_LABEL_MAX_CHARS
    )
    parent_thread_id = _bounded_stable_id(
        parent_thread_id_full, _CODEX_REVIEW_DECISION_LABEL_MAX_CHARS
    )
    # Parent actor identity: the FULL sanitized strings feed the decision-key
    # hash (never truncated first); only the stored columns use the bounded
    # prefix+SHA-256 representation for over-long values.
    parent_agent_name_full, _ = _sanitize_codex_review_decision_text(
        event.get("parent_agent_name"), None
    )
    parent_agent_id_full, _ = _sanitize_codex_review_decision_text(
        event.get("parent_agent_id"), None
    )
    parent_agent_name = _bounded_stable_id(
        parent_agent_name_full, _CODEX_REVIEW_DECISION_LABEL_MAX_CHARS
    )
    parent_agent_id = _bounded_stable_id(
        parent_agent_id_full, _CODEX_REVIEW_DECISION_LABEL_MAX_CHARS
    )
    has_parent_actor = (
        parent_agent_id is not None or parent_agent_name is not None
    )
    has_parent_thread = parent_thread_id is not None
    correlation_status = (
        "attributed"
        if session_id is not None and (has_parent_actor or has_parent_thread)
        else "unattributed"
    )

    # Reserved exact stable IDs for governed tool activity. Populated only
    # when the producer supplies them; never inferred here.
    governed_tool_call_id = _sanitize_codex_review_decision_label(
        event.get("governed_tool_call_id")
    )
    governed_tool_activity_key = _sanitize_codex_review_decision_label(
        event.get("governed_tool_activity_key")
    )

    metadata = {
        "event_index": event_index,
        "session_history_provider": _sanitize_codex_review_decision_label(
            record.get("provider")
        ),
        "session_history_model": _sanitize_codex_review_decision_label(
            record.get("model")
        ),
    }
    event_metadata = event.get("metadata")
    if isinstance(event_metadata, dict):
        for key in ("source", "capture_source", "producer_version"):
            value = _sanitize_codex_review_decision_label(
                event_metadata.get(key)
            )
            if value is not None:
                metadata[key] = value

    return (
        _codex_review_decision_key(
            reviewer_litellm_call_id=reviewer_litellm_call_id,
            decision_id=decision_id,
            review_attempt_key=review_attempt_key,
            review_attempt_number=review_attempt_number,
            parent_litellm_call_id=parent_litellm_call_id_full,
            parent_session_id=parent_session_id_full,
            parent_thread_id=parent_thread_id_full,
            parent_agent_id=parent_agent_id_full,
            parent_agent_name=parent_agent_name_full,
        ),
        reviewer_litellm_call_id,
        reviewer_session_id,
        _sanitize_codex_review_decision_label(event.get("reviewer_trace_id"))
        or _sanitize_codex_review_decision_label(record.get("trace_id")),
        _sanitize_codex_review_decision_label(event.get("reviewer_model"))
        or _sanitize_codex_review_decision_label(record.get("model")),
        _sanitize_codex_review_decision_label(event.get("reviewer_agent_name"))
        or _sanitize_codex_review_decision_label(record.get("agent_name")),
        _sanitize_codex_review_decision_label(event.get("reviewer_agent_id"))
        or _sanitize_codex_review_decision_label(record.get("agent_id")),
        outcome,
        rationale,
        rationale_truncated,
        _sanitize_codex_review_decision_label(event.get("risk_level")),
        _sanitize_codex_review_decision_label(event.get("user_authorization")),
        session_id,
        parent_litellm_call_id,
        parent_session_id,
        parent_thread_id,
        parent_agent_name,
        parent_agent_id,
        correlation_status,
        _sanitize_codex_review_decision_label(event.get("parser_version"))
        or _CODEX_REVIEW_DECISION_PARSER_VERSION,
        _sanitize_codex_review_decision_label(event.get("contract_version"))
        or _CODEX_REVIEW_DECISION_CONTRACT_VERSION,
        review_attempt_number,
        _bounded_stable_id(review_attempt_key),
        governed_tool_call_id,
        governed_tool_activity_key,
        json.dumps(metadata),
    )


def _build_codex_review_decision_db_payloads(
    record: Dict[str, Any],
) -> List[Tuple[Any, ...]]:
    payloads: List[Tuple[Any, ...]] = []
    for index, event in enumerate(_extract_codex_review_decision_events(record)):
        payload = _build_codex_review_decision_db_payload(record, event, index)
        if payload is not None:
            payloads.append(payload)
    return payloads


async def _persist_codex_review_decisions(
    conn: Any,
    records: List[Dict[str, Any]],
) -> None:
    """Persist review-decision rows within the session-history write path.

    Failures are intentionally NOT swallowed here: they propagate to the
    existing durable session-history writer retry/spool semantics (retry
    budget, then write-ahead spool replay) exactly like any other persistence
    failure, instead of being dropped after the primary write. Retries remain
    safe because the primary session_history insert and this decision insert
    are both idempotent on their stable identity keys. Primary routing is
    unaffected: this runs after the primary transaction, outside of it.
    """
    payloads: List[Tuple[Any, ...]] = []
    for record in records:
        payloads.extend(_build_codex_review_decision_db_payloads(record))
    if not payloads:
        return
    await conn.executemany(
        _AAWM_SESSION_HISTORY_CODEX_REVIEW_DECISION_INSERT_SQL,
        payloads,
    )

# --- _build_rate_limit_observation_only_record ---
def _build_rate_limit_observation_only_record(
    kwargs: Dict[str, Any],
    observations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    metadata = _merged_rate_limit_metadata(kwargs)
    model = _resolve_rate_limit_model(kwargs, None, metadata)
    return {
        "_skip_session_history": True,
        "litellm_call_id": kwargs.get("litellm_call_id"),
        "session_id": _extract_session_id(kwargs),
        "model": model,
        "rate_limit_observations": observations,
    }

# --- _persist_rate_limit_observations_best_effort ---
async def _persist_rate_limit_observations_best_effort(
    conn: Any,
    records: List[Dict[str, Any]],
    *,
    history_records: List[Dict[str, Any]],
) -> None:
    try:
        openrouter_free_daily_observations = (
            await _build_openrouter_free_daily_observations_for_records(
                conn,
                history_records,
            )
        )
        rate_limit_observations: List[Dict[str, Any]] = []
        for record in records:
            observations = record.get("rate_limit_observations")
            if isinstance(observations, list):
                rate_limit_observations.extend(
                    observation
                    for observation in observations
                    if isinstance(observation, dict)
                )
        rate_limit_observations.extend(openrouter_free_daily_observations)
        if not rate_limit_observations:
            return

        identity_lock_values = set()
        for observation in rate_limit_observations:
            identity = _rate_limit_observation_identity(observation)
            if identity is None:
                continue
            quota_key, provider, client, account_hash, source = identity
            identity_lock_values.add(
                (provider, client, account_hash, quota_key, source)
            )
        ordered_identity_lock_values = sorted(
            identity_lock_values,
            key=lambda values: tuple(
                "" if value is None else str(value) for value in values
            ),
        )

        # Acquire every identity lock before reading predecessors. In READ
        # COMMITTED, a separate read after a waiting lock gets a fresh snapshot.
        async with _session_history_transaction(conn):
            for lock_values in ordered_identity_lock_values:
                await conn.execute(
                    _AAWM_RATE_LIMIT_OBSERVATION_LOCK_SQL,
                    *lock_values,
                )
            (
                rate_limit_observations,
                initial_previous_by_limit_key,
            ) = await _filter_meaningful_rate_limit_observations(
                conn,
                rate_limit_observations,
            )
            if not rate_limit_observations:
                return
            transitions = await _derive_rate_limit_transitions(
                conn,
                rate_limit_observations,
                initial_previous_by_limit_key,
            )
            await conn.executemany(
                _AAWM_RATE_LIMIT_OBSERVATION_INSERT_SQL,
                [
                    _build_rate_limit_observation_db_payload(observation)
                    for observation in rate_limit_observations
                ],
            )
            if transitions:
                await conn.executemany(
                    _AAWM_RATE_LIMIT_TRANSITION_INSERT_SQL,
                    [
                        _build_rate_limit_transition_db_payload(transition)
                        for transition in transitions
                    ],
                )
    except Exception as exc:
        verbose_logger.warning(
            "AawmAgentIdentity: best-effort rate limit observation persist failed: %s",
            _format_exception_for_warning(exc),
        )

# --- _persist_provider_error_observations_best_effort ---
async def _persist_provider_error_observations_best_effort(
    conn: Any,
    records: List[Dict[str, Any]],
    *,
    identity_by_session: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    try:
        provider_error_observations: List[Dict[str, Any]] = []
        for record in records:
            observations = record.get("provider_error_observations")
            if isinstance(observations, list):
                provider_error_observations.extend(
                    observation
                    for observation in observations
                    if isinstance(observation, dict)
                )
        if not provider_error_observations:
            return
        for observation in provider_error_observations:
            await _apply_claude_auto_review_parent_identity_from_store(
                conn,
                observation,
                identity_by_session,
            )
        await conn.executemany(
            _AAWM_PROVIDER_ERROR_OBSERVATION_INSERT_SQL,
            [
                _build_provider_error_observation_db_payload(observation)
                for observation in provider_error_observations
            ],
        )
    except Exception as exc:
        verbose_logger.warning(
            "AawmAgentIdentity: best-effort provider error observation persist failed: %s",
            _format_exception_for_warning(exc),
        )

# --- _NullSessionHistoryTransaction ---
class _NullSessionHistoryTransaction:
    async def __aenter__(self) -> "_NullSessionHistoryTransaction":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

# --- _session_history_transaction ---
def _session_history_transaction(conn: Any) -> Any:
    """Return an async transaction CM when asyncpg-style, else a no-op CM.

    Production asyncpg connections expose `conn.transaction()` as a real async
    context manager object. AsyncMock/test doubles often return awaitable
    coroutines or non-CM placeholders; fall back to a no-op so primary write
    ordering remains testable without a live DB transaction implementation.
    """
    transaction = getattr(conn, "transaction", None)
    if not callable(transaction):
        return _NullSessionHistoryTransaction()
    try:
        cm = transaction()
    except Exception:
        return _NullSessionHistoryTransaction()
    # AsyncMock() attribute access yields awaitables; those are not CMs.
    if inspect.isawaitable(cm):
        try:
            cm.close()  # type: ignore[attr-defined]
        except Exception:
            pass
        return _NullSessionHistoryTransaction()
    if hasattr(cm, "__aenter__") and hasattr(cm, "__aexit__"):
        return cm
    return _NullSessionHistoryTransaction()

# --- _persist_session_history_record ---
def _record_carries_codex_prompt_cache(record: Dict[str, Any]) -> bool:
    metadata = record.get("metadata")
    return isinstance(metadata, dict) and CODEX_PROMPT_CACHE_METADATA_KEY in metadata


def _record_carries_pc16_evidence(record: dict[str, Any]) -> bool:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return False
    return isinstance(metadata.get("pc16_cache_evidence_v1"), dict)


def _pc16_retained_evidence_from_rows(rows: Any) -> dict[str, Any]:
    """Map call id to the evidence object the upsert kept.

    Asyncpg returns the jsonb value as text. A test double may return a dict.
    """

    retained: dict[str, Any] = {}
    if rows is None:
        return retained
    for row in rows:
        try:
            call_id = row[0]
            raw = row[1]
        except (TypeError, KeyError, IndexError):
            continue
        if not isinstance(call_id, str) or not call_id:
            continue
        if isinstance(raw, (str, bytes, bytearray)):
            try:
                raw = json.loads(raw)
            except ValueError:
                continue
        if isinstance(raw, dict):
            retained[call_id] = raw
    return retained


async def _readback_pc16_retained_evidence(
    conn: Any, call_ids: list[Any], *, routed: bool = False
) -> dict[str, Any]:
    """Read retained PC16 evidence inside the persist transaction."""

    ids = [call_id for call_id in call_ids if isinstance(call_id, str) and call_id]
    if not ids:
        return {}
    from litellm.integrations.aawm_session_history.placement import readback

    rows = await conn.fetch(readback(_AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL, routed), ids)
    return _pc16_retained_evidence_from_rows(rows)


async def _readback_codex_prompt_cache_receipts(
    conn: Any, call_ids: List[Any], *, routed: bool = False
) -> List[Dict[str, Any]]:
    """Read final D1 state for ``call_ids`` and derive postcommit receipts.

    Must be awaited inside the primary transaction after all same-batch merges,
    so a contradiction introduced by a later row in the same batch suppresses
    its receipt before commit.
    """
    d1_call_ids = [call_id for call_id in call_ids if call_id]
    if not d1_call_ids:
        return []
    from litellm.integrations.aawm_session_history.placement import readback

    rows = await conn.fetch(readback(_AAWM_SESSION_HISTORY_CODEX_PROMPT_CACHE_READBACK_SQL, routed), d1_call_ids)
    # The production asyncpg pool installs no ``jsonb`` codec, so the readback
    # selects the namespace as text; a test double may hand back a mapping.
    namespaces_by_call_id: Dict[str, Any] = {}
    for row in rows:
        namespace = row[1]
        if isinstance(namespace, (str, bytes, bytearray)):
            try:
                namespace = json.loads(namespace)
            except ValueError:
                continue
        namespaces_by_call_id[row[0]] = namespace
    return extract_codex_prompt_cache_receipts(namespaces_by_call_id)


async def _persist_session_history_record_with_receipts(
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Persist one record and return its postcommit promotion receipts.

    The public single-record entrypoint discards the receipts; the postcommit
    dispatcher owns them after the transaction exits.
    """
    receipts: List[Dict[str, Any]] = []
    pool = await _get_aawm_session_history_pool()
    async with pool.acquire() as conn:
        await _ensure_session_history_schema(conn)

        if record.get("_wait_checkpoint"):
            from litellm.integrations.aawm_session_history.waits import (
                persist_wait_checkpoints,
            )

            await persist_wait_checkpoints(conn, [_strip_postgres_nul_bytes(record)])
            return

        history_records = [] if record.get("_skip_session_history") else [record]
        if history_records:
            # Primary session_history + tool_activity are one unit of work.
            # Best-effort side tables stay outside so optional writes cannot
            # roll back durable primary history (and match helper names).
            from litellm.integrations.aawm_session_history import placement

            async with _session_history_transaction(conn):
                routed = await placement.partitioned(conn)
                insert_sql = (
                    placement.upsert(
                        _AAWM_SESSION_HISTORY_INSERT_SQL, "$1", "COALESCE($11, $12, NOW())"
                    )
                    if routed else _AAWM_SESSION_HISTORY_INSERT_SQL
                )
                await _apply_claude_auto_review_parent_identity_from_store(conn, record)
                history_payload = _build_session_history_db_payload(record)
                tool_activity_payloads = _build_tool_activity_db_payloads(record)

                await conn.execute(insert_sql, *history_payload)
                if routed:
                    await conn.execute(placement.UPDATE_GAPS, [history_payload[0]])
                else:
                    await _update_session_history_previous_gap_ms(conn, [history_payload])
                if tool_activity_payloads:
                    await placement.write_related(
                        conn, placement.ACTIVITY,
                        _AAWM_SESSION_HISTORY_TOOL_ACTIVITY_INSERT_SQL,
                        tool_activity_payloads,
                    )
                if _record_carries_codex_prompt_cache(record):
                    receipts.extend(
                        await _readback_codex_prompt_cache_receipts(conn, [history_payload[0]], routed=routed)
                    )

        await _persist_tool_definition_snapshots_best_effort(conn, history_records)
        await _persist_rate_limit_observations_best_effort(
            conn,
            [record],
            history_records=history_records,
        )
        await _persist_provider_error_observations_best_effort(conn, [record])
        await _persist_alias_routing_audit_best_effort(conn, [record])
        await _persist_codex_review_decisions(conn, [record])
    return receipts


async def _persist_session_history_record(record: Dict[str, Any]) -> None:
    receipts = await _persist_session_history_record_with_receipts(record)
    from litellm.integrations.aawm_session_history.postcommit import (
        _dispatch_session_history_postcommit_receipts,
    )

    _dispatch_session_history_postcommit_receipts(receipts)

# --- _persist_session_history_records ---
async def _persist_session_history_records_with_receipts(
    records: List[Dict[str, Any]],
    pc16_retained: dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Persist a batch and return its postcommit promotion receipts.

    The readback runs inside the primary transaction after all same-batch
    merges, so a later same-batch contradiction suppresses the receipt before
    the commit. The public batch entrypoint discards the receipts.
    """
    if not records:
        return []

    receipts: List[Dict[str, Any]] = []
    pool = await _get_aawm_session_history_pool()
    async with pool.acquire() as conn:
        await _ensure_session_history_schema(conn)

        checkpoints = [record for record in records if record.get("_wait_checkpoint")]
        records = [record for record in records if not record.get("_wait_checkpoint")]
        if checkpoints:
            from litellm.integrations.aawm_session_history.waits import (
                persist_wait_checkpoints,
            )

            await persist_wait_checkpoints(
                conn, [_strip_postgres_nul_bytes(record) for record in checkpoints]
            )
        if not records:
            return []

        history_records = [
            record for record in records if not record.get("_skip_session_history")
        ]
        identity_by_session = _build_session_identity_cache(history_records)
        if history_records:
            from litellm.integrations.aawm_session_history import placement

            async with _session_history_transaction(conn):
                routed = await placement.partitioned(conn)
                insert_sql = (
                    placement.upsert(
                        _AAWM_SESSION_HISTORY_INSERT_SQL, "$1", "COALESCE($11, $12, NOW())"
                    )
                    if routed else _AAWM_SESSION_HISTORY_INSERT_SQL
                )
                for record in history_records:
                    await _apply_claude_auto_review_parent_identity_from_store(
                        conn,
                        record,
                        identity_by_session,
                    )
                payloads = [
                    _build_session_history_db_payload(record)
                    for record in history_records
                ]
                # Preserve identity processing order, but take row locks in the
                # same call-ID order as checkpoint batches and spool replay.
                payloads.sort(key=lambda payload: _session_history_call_id_sort_key(payload[0]))
                tool_activity_payloads: List[Tuple[Any, ...]] = []
                for record in history_records:
                    tool_activity_payloads.extend(
                        _build_tool_activity_db_payloads(record)
                    )

                if payloads:
                    await conn.executemany(insert_sql, payloads)
                    if routed:
                        await conn.execute(placement.UPDATE_GAPS, [row[0] for row in payloads])
                    else:
                        await _update_session_history_previous_gap_ms(conn, payloads)
                if tool_activity_payloads:
                    await placement.write_related(
                        conn, placement.ACTIVITY,
                        _AAWM_SESSION_HISTORY_TOOL_ACTIVITY_INSERT_SQL,
                        tool_activity_payloads,
                    )
                if any(_record_carries_codex_prompt_cache(record) for record in history_records):
                    receipts.extend(
                        await _readback_codex_prompt_cache_receipts(
                            conn, [payload[0] for payload in payloads], routed=routed
                        )
                    )
                if pc16_retained is not None:
                    pc16_call_ids = [
                        record.get("litellm_call_id")
                        for record in history_records
                        if _record_carries_pc16_evidence(record)
                    ]
                    pc16_retained.update(
                        await _readback_pc16_retained_evidence(conn, pc16_call_ids, routed=routed)
                    )
        await _persist_tool_definition_snapshots_best_effort(conn, history_records)
        await _persist_rate_limit_observations_best_effort(
            conn,
            records,
            history_records=history_records,
        )
        await _persist_provider_error_observations_best_effort(
            conn,
            records,
            identity_by_session=identity_by_session,
        )
        await _persist_alias_routing_audit_best_effort(conn, records)
        await _persist_codex_review_decisions(conn, records)
    return receipts


async def _persist_session_history_records(records: List[Dict[str, Any]]) -> dict[str, Any]:
    """Persist a batch and return the PC16 evidence the upsert kept.

    Receipt dispatch is unchanged. The returned map is the readback of
    ``metadata.pc16_cache_evidence_v1`` keyed by ``litellm_call_id``. An empty
    map means this batch retained no PC16 object. Callers must not invent a
    retained body when that map lacks the call.
    """

    retained: dict[str, Any] = {}
    receipts = await _persist_session_history_records_with_receipts(records, retained)
    from litellm.integrations.aawm_session_history.postcommit import (
        _dispatch_session_history_postcommit_receipts,
    )

    _dispatch_session_history_postcommit_receipts(receipts)
    return {"pc16_retained_evidence": retained}

# --- _handle_session_history_success_event ---
def _handle_session_history_success_event(
    kwargs: Any,
    response_obj: Any,
    start_time: Any,
    end_time: Any,
    *,
    log_label: str,
) -> None:
    try:
        rate_limit_observations = _build_rate_limit_observations(
            kwargs=kwargs,
            result=response_obj,
            start_time=start_time,
            end_time=end_time,
        )
        _publish_alias_routing_quota_observations(rate_limit_observations)
        if rate_limit_observations and _rate_limit_observation_only_requested(kwargs):
            _enqueue_session_history_record(
                _build_rate_limit_observation_only_record(
                    kwargs,
                    rate_limit_observations,
                )
            )
            return
        record = _build_session_history_record(
            kwargs=kwargs,
            result=response_obj,
            start_time=start_time,
            end_time=end_time,
        )
        if record is None:
            if rate_limit_observations:
                _enqueue_session_history_record(
                    _build_rate_limit_observation_only_record(
                        kwargs,
                        rate_limit_observations,
                    )
                )
            return

        if rate_limit_observations:
            record["rate_limit_observations"] = rate_limit_observations
        _enqueue_session_history_record(record)
    except Exception as exc:
        verbose_logger.warning(
            "AawmAgentIdentity.%s failed: %s",
            log_label,
            exc,
        )

_PC16_EXPLICIT_OUTCOMES = frozenset(
    {"completed", "failed", "cancelled", "incomplete", "error", "unsent"}
)
_PC16_UNSENT_OUTCOMES = frozenset(
    {"pre_send_aborted", "unsent", "synthetic", "reserved_not_dispatched"}
)
_PC16_USAGE_METADATA_KEYS = frozenset(
    {
        "usage_object",
        "usage_input_tokens",
        "usage_output_tokens",
        "usage_total_tokens",
        "usage_cache_read_input_tokens",
        "usage_cache_creation_input_tokens",
        "usage_reasoning_tokens_reported",
        "response_cost",
        "litellm_response_cost",
        "usage_openrouter_cost",
    }
)


def _pc16_failure_outcome(kwargs: Any, response_obj: Any) -> str:
    """Keep a dispatched failure failed, or cancelled when the call was cancelled."""
    names = []
    if isinstance(kwargs, dict):
        names.extend(
            (
                kwargs.get("exception"),
                kwargs.get("original_exception"),
            )
        )
    names.append(response_obj)
    for item in names:
        if item is None:
            continue
        label = item if isinstance(item, str) else type(item).__name__
        if "cancel" in str(label).lower():
            return "cancelled"
    metadata = {}
    if isinstance(kwargs, dict):
        params = kwargs.get("litellm_params")
        if isinstance(params, dict) and isinstance(params.get("metadata"), dict):
            metadata = params["metadata"]
    if metadata.get("cancelled") is True:
        return "cancelled"
    return "failed"


def _pc16_metadata_from_kwargs(kwargs: Any) -> dict[str, Any]:
    if not isinstance(kwargs, dict):
        return {}
    params = kwargs.get("litellm_params")
    if isinstance(params, dict) and isinstance(params.get("metadata"), dict):
        return params["metadata"]
    return {}


def _pc16_status_text(value: Any) -> str:
    """Exception status only. Generated choice text is not a dispatch state."""

    if isinstance(value, str):
        return value
    if not isinstance(value, BaseException):
        return ""
    parts = [type(value).__name__]
    message = getattr(value, "message", None)
    if isinstance(message, str):
        parts.append(message)
    for arg in getattr(value, "args", ()):
        if isinstance(arg, str):
            parts.append(arg)
    return " ".join(parts)


def _pc16_structured_error_message(value: Any) -> str:
    """error.message when error is a dict. Choice text and payload dumps are not status."""

    if isinstance(value, dict):
        error = value.get("error")
    else:
        error = getattr(value, "error", None)
    if not isinstance(error, dict):
        return ""
    message = error.get("message")
    return message if isinstance(message, str) else ""


def _pc16_response_error_code(value: Any) -> Any:
    """error.code on a response dict. Metadata and exception text are not a code."""

    if not isinstance(value, dict):
        return None
    error = value.get("error")
    if not isinstance(error, dict):
        return None
    return error.get("code")


def _pc16_response_has_upstream_code(value: Any) -> bool:
    """True when the response object itself carries an upstream error code.

    Metadata and exception text are not a code. No single HTTP status is special.
    """

    code = _pc16_response_error_code(value)
    if isinstance(code, bool) or code is None:
        return False
    if isinstance(code, int):
        return True
    return isinstance(code, str) and code.strip().isdigit()


def _pc16_response_is_provider_503(value: Any) -> bool:
    """True when this response object is an HTTP 503, not an ingress label."""

    code = _pc16_response_error_code(value)
    return code == 503 or code == "503"


_PC16_EXPLICIT_PRE_SEND_MESSAGES = frozenset({"pre_send_aborted", "pre-send aborted"})


def _pc16_attempted_provider_flag(value: Any) -> bool | None:
    """attempted_provider_call when present. Missing is not an unsent decision."""

    if isinstance(value, dict):
        flag = value.get("attempted_provider_call")
    elif value is None or isinstance(value, (str, bytes, bytearray, list, tuple, int, float, bool)):
        return None
    else:
        flag = getattr(value, "attempted_provider_call", None)
    return flag if isinstance(flag, bool) else None


def _pc16_response_was_not_dispatched(value: Any) -> bool:
    """True when the failure object itself says the provider was not called."""

    return _pc16_attempted_provider_flag(value) is False


def _pc16_explicit_pre_send_message(value: Any) -> str:
    """The whole structured message. A longer sentence is not this signal."""

    structured = _pc16_structured_error_message(value).strip().lower()
    if structured:
        return structured
    if isinstance(value, BaseException):
        own = getattr(value, "message", None)
        if isinstance(own, str) and own.strip():
            return own.strip().lower()
        args = getattr(value, "args", ())
        if len(args) == 1 and isinstance(args[0], str):
            return args[0].strip().lower()
    if isinstance(value, str):
        return value.strip().lower()
    return ""


def _pc16_text_marks_unsent(value: Any) -> bool:
    return _pc16_explicit_pre_send_message(value) in _PC16_EXPLICIT_PRE_SEND_MESSAGES


def _pc16_callback_has_native_usage(kwargs: Any, response_obj: Any) -> bool:
    """Provider usage already visible to the unflagged row and PC16 normalizer."""

    call = kwargs if isinstance(kwargs, dict) else {}
    usage = _extract_usage_object(call, response_obj)
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        normalize_pc16_native_counts,
    )

    counts = normalize_pc16_native_counts(usage)
    for key in ("input", "cached_read", "cache_write"):
        part = counts.get(key)
        count = part.get("count") if isinstance(part, dict) else None
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return True
    # Output-only usage is still provider usage. A caller unsent label must not drop it.
    output_tokens = _extract_completion_tokens(usage)
    return isinstance(output_tokens, int) and not isinstance(output_tokens, bool) and output_tokens > 0


def _pc16_failure_is_unsent(kwargs: Any, response_obj: Any) -> bool:
    """True when the call was not dispatched, so it must not be billed."""

    metadata = _pc16_metadata_from_kwargs(kwargs)
    namespace = metadata.get("codex_prompt_cache_v1")
    attempts = namespace.get("attempts") if isinstance(namespace, dict) else None
    # Rebound onto the identity module, so these helpers are imported here
    # rather than as free names. Unsigned caller attempts are not an unsent signal.
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        server_sealed_attempts_are_unsent,
        server_sealed_attempts_have_native_usage,
    )

    if server_sealed_attempts_are_unsent(attempts):
        return True
    # A sealed failed send already has provider usage. Do not unbill it.
    if server_sealed_attempts_have_native_usage(attempts):
        return False
    candidates = [response_obj]
    if isinstance(kwargs, dict):
        candidates.append(kwargs.get("exception"))
        candidates.append(kwargs.get("original_exception"))
    flags = [_pc16_attempted_provider_flag(item) for item in candidates]
    # Missing attempted_provider_call is not unsent. Only an explicit False.
    if any(flag is False for flag in flags):
        return True
    # Caller dispatch_state does not unbill a provider payload that has usage.
    # Any upstream error code on that payload counts. The stale preflight has no code.
    response_has_usage = _pc16_callback_has_native_usage({}, response_obj)
    exact_pre_send = any(_pc16_text_marks_unsent(item) for item in candidates)
    upstream_code = _pc16_response_has_upstream_code(response_obj)
    if response_has_usage and (any(flag is True for flag in flags) or not exact_pre_send or upstream_code):
        return False
    if metadata.get("dispatch_state") in _PC16_UNSENT_OUTCOMES:
        return True
    # Usage that exists only on the logging kwargs does not, so a no-usage preflight stays unsent.
    if response_has_usage:
        return False
    # attempted_provider_call=True means the provider was called. A mention of
    # pre_send_aborted in the error text does not undo that.
    if any(_pc16_text_marks_unsent(item) for item in candidates) and not any(flag is True for flag in flags):
        return True
    # Caller terminal_outcome=unsent must not erase provider usage. A seal or
    # the callback that already returned tokens stays billed.
    if _pc16_callback_has_native_usage(kwargs, response_obj):
        return False
    for key in (
        "terminal_outcome",
        "pc16_terminal_outcome",
        "dispatch_state",
        "attempt_state",
        "state",
    ):
        if metadata.get(key) in _PC16_UNSENT_OUTCOMES:
            return True
    return False


def _pc16_metadata_without_usage(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metadata.items()
        if key not in _PC16_USAGE_METADATA_KEYS
    }


def _pc16_kwargs_for_unsent_failure(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Copy the call without provider-usage or cost that a pre-send path invented."""

    copied = dict(kwargs)
    copied.pop("response_cost", None)
    standard = kwargs.get("standard_logging_object")
    if isinstance(standard, dict):
        standard_copy = dict(standard)
        standard_copy.pop("response_cost", None)
        response = standard_copy.get("response")
        if isinstance(response, dict):
            standard_copy["response"] = {
                key: value for key, value in response.items() if key != "usage"
            }
        output = standard_copy.get("output")
        if isinstance(output, dict):
            standard_copy["output"] = {
                key: value for key, value in output.items() if key != "usage"
            }
        standard_metadata = standard_copy.get("metadata")
        if isinstance(standard_metadata, dict):
            standard_copy["metadata"] = _pc16_metadata_without_usage(standard_metadata)
        copied["standard_logging_object"] = standard_copy
    params = kwargs.get("litellm_params")
    if isinstance(params, dict):
        params_copy = dict(params)
        metadata = params_copy.get("metadata")
        if isinstance(metadata, dict):
            params_copy["metadata"] = _pc16_metadata_without_usage(metadata)
        copied["litellm_params"] = params_copy
    return copied


def _pc16_failure_generation_record(
    kwargs: Any,
    response_obj: Any,
    start_time: Any,
    end_time: Any,
) -> dict[str, Any] | None:
    """Build the real attempt row for a failure. Never replaces a sealed outcome."""
    if not isinstance(kwargs, dict):
        return None
    metadata = _ensure_mutable_metadata(kwargs)
    unsent = _pc16_failure_is_unsent(kwargs, response_obj)
    if isinstance(metadata, dict):
        # Zero-token classification keys off source_status, not the session id.
        metadata["source_status"] = "failure"
        if unsent:
            # pre_send_aborted is not a PC16 terminal. Keep it unsent so the
            # row cannot pick up a failed-but-billed outcome.
            metadata["terminal_outcome"] = "unsent"
            metadata["pc16_terminal_outcome"] = "unsent"
        else:
            explicit = metadata.get("terminal_outcome") or metadata.get("pc16_terminal_outcome")
            if explicit not in _PC16_EXPLICIT_OUTCOMES:
                metadata["pc16_terminal_outcome"] = _pc16_failure_outcome(kwargs, response_obj)
    build_kwargs = kwargs
    build_result = response_obj if response_obj is not None else kwargs.get("exception")
    if unsent:
        build_kwargs = _pc16_kwargs_for_unsent_failure(kwargs)
        build_result = {}
        # Outcome reads the server error message, not the stale usage payload.
        if (
            build_kwargs.get("exception") is None
            and build_kwargs.get("original_exception") is None
        ):
            # The failure object may be response_obj only. Identity reads kwargs.
            if _pc16_response_was_not_dispatched(response_obj):
                build_kwargs["exception"] = response_obj
            else:
                message = _pc16_structured_error_message(response_obj)
                if message and _pc16_text_marks_unsent(message):
                    build_kwargs["exception"] = {"error": {"message": message}}
    elif (
        kwargs.get("exception") is None
        and kwargs.get("original_exception") is None
        and response_obj is not None
    ):
        kwargs["exception"] = response_obj
    try:
        return _build_session_history_record(
            kwargs=build_kwargs,
            result=build_result,
            start_time=start_time,
            end_time=end_time,
        )
    except RecursionError:
        return None


# --- _handle_session_history_failure_event ---
def _handle_session_history_failure_event(
    kwargs: Any,
    response_obj: Any,
    start_time: Any,
    end_time: Any,
    *,
    log_label: str,
) -> None:
    try:
        record = _build_failure_observation_only_record(
            kwargs,
            response_obj,
            start_time,
            end_time,
        )
        # An observation-only row skips session_history and would drop the
        # dispatched attempt. A missing observation drops it outright.
        # Keep the real attempt, including its failed or cancelled outcome.
        if record is None or record.get("_skip_session_history") is True:
            if isinstance(kwargs, dict):
                failure_metadata = _ensure_mutable_metadata(kwargs)
                if isinstance(failure_metadata, dict):
                    failure_metadata["source_status"] = "failure"
            generation = _pc16_failure_generation_record(
                kwargs,
                response_obj,
                start_time,
                end_time,
            )
            if generation is not None:
                if isinstance(record, dict):
                    for key in (
                        "provider_error_observations",
                        "rate_limit_observations",
                    ):
                        if record.get(key):
                            generation[key] = record[key]
                record = generation
        if record is None:
            return
        _enqueue_session_history_record(record)
    except Exception as exc:
        verbose_logger.warning(
            "AawmAgentIdentity.%s failed: %s",
            log_label,
            exc,
        )


def _rebind_to_host_globals(fn: FunctionType, host_globals: Dict[str, Any]) -> FunctionType:
    """Return a function object identical to *fn* but using *host_globals*.

    Free-name lookup (``_safe_int``, extractors, etc.) then resolves through
    `aawm_agent_identity`, matching historical monkeypatch behavior without
    compile/exec of source strings.
    """
    rebound = FunctionType(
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


def _install_record_functions() -> None:
    """Publish record APIs on this module and the identity host.

    Each API is a real function defined in this file. Install rebinds
    ``__globals__`` to the identity module dict so helper monkeypatches on
    `aawm_agent_identity` remain effective, then assigns the same function
    object onto both namespaces.
    """
    host = _host()
    host_globals = host.__dict__
    # Modules used by record APIs that may not already be identity globals.
    host_globals.setdefault("inspect", inspect)
    host_globals.setdefault("hashlib", hashlib)
    host_globals.setdefault("json", json)
    # D1-802 helpers referenced by the rebound payload builder and readback.
    host_globals.setdefault(
        "sanitized_codex_prompt_cache_metadata",
        sanitized_codex_prompt_cache_metadata,
    )
    host_globals.setdefault(
        "extract_codex_prompt_cache_receipts",
        extract_codex_prompt_cache_receipts,
    )
    # Assign, do not setdefault: a process that imported identity before this
    # helper existed must still resolve the sanitizer after rebind.
    host_globals["GROK_PROMPT_CACHE_METADATA_KEY"] = GROK_PROMPT_CACHE_METADATA_KEY
    host_globals["without_pc16_process_markers"] = without_pc16_process_markers
    host_globals["sanitize_grok_prompt_cache_namespace"] = sanitize_grok_prompt_cache_namespace
    host_globals["sanitized_grok_prompt_cache_metadata"] = sanitized_grok_prompt_cache_metadata
    host_globals["ADAPTER_PROMPT_CACHE_FAMILIES"] = ADAPTER_PROMPT_CACHE_FAMILIES
    host_globals["ADAPTER_PROMPT_CACHE_METADATA_KEY"] = ADAPTER_PROMPT_CACHE_METADATA_KEY
    host_globals["ADAPTER_PROMPT_CACHE_PRIOR_KEY"] = ADAPTER_PROMPT_CACHE_PRIOR_KEY
    host_globals["attach_adapter_cache_comparison"] = attach_adapter_cache_comparison
    host_globals["comparison_from_session_rows"] = comparison_from_session_rows
    host_globals["attach_pc16_generation_evidence"] = attach_pc16_generation_evidence
    # Rebound PC16 readback resolves this SQL through the identity host.
    # Assign, do not setdefault: a process that imported identity before the
    # constant existed must still see it after rebind.
    host_globals["_AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL"] = (
        _AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL
    )
    host_globals.setdefault(
        "_AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY",
        _AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY,
    )
    # Codex review-decision constants referenced by the rebound D1-616
    # builders must resolve through the identity namespace after rebind.
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_RECORD_KEYS", _CODEX_REVIEW_DECISION_RECORD_KEYS
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_OUTCOMES", _CODEX_REVIEW_DECISION_OUTCOMES
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_RATIONALE_MAX_CHARS",
        _CODEX_REVIEW_DECISION_RATIONALE_MAX_CHARS,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_LABEL_MAX_CHARS",
        _CODEX_REVIEW_DECISION_LABEL_MAX_CHARS,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_BOUNDED_MAX_CHARS",
        _CODEX_REVIEW_DECISION_BOUNDED_MAX_CHARS,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_IDENTITY_HASH_CHARS",
        _CODEX_REVIEW_DECISION_IDENTITY_HASH_CHARS,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_ANSI_ESCAPE_RE",
        _CODEX_REVIEW_DECISION_ANSI_ESCAPE_RE,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_BEARER_RE",
        _CODEX_REVIEW_DECISION_BEARER_RE,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_TOKEN_PREFIX_RE",
        _CODEX_REVIEW_DECISION_TOKEN_PREFIX_RE,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_NAMED_SECRET_RE",
        _CODEX_REVIEW_DECISION_NAMED_SECRET_RE,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_PARSER_VERSION",
        _CODEX_REVIEW_DECISION_PARSER_VERSION,
    )
    host_globals.setdefault(
        "_CODEX_REVIEW_DECISION_CONTRACT_VERSION",
        _CODEX_REVIEW_DECISION_CONTRACT_VERSION,
    )
    # verbose_logger is imported on this module; ensure host can see the same
    # object if not already present (tests often patch host.verbose_logger).
    host_globals.setdefault("verbose_logger", verbose_logger)
    # Assign, do not setdefault: the rebound record builder resolves these
    # after install, including when identity was imported first.
    host_globals["_muse_token_column"] = _muse_token_column
    host_globals["_muse_billed_tokens"] = _muse_billed_tokens
    host_globals["_muse_validated_counts"] = _muse_validated_counts
    host_globals["_PC16_EXPLICIT_OUTCOMES"] = _PC16_EXPLICIT_OUTCOMES
    host_globals["_PC16_UNSENT_OUTCOMES"] = _PC16_UNSENT_OUTCOMES
    host_globals["_PC16_USAGE_METADATA_KEYS"] = _PC16_USAGE_METADATA_KEYS
    host_globals["_PC16_EXPLICIT_PRE_SEND_MESSAGES"] = _PC16_EXPLICIT_PRE_SEND_MESSAGES
    mod_globals = sys.modules[__name__].__dict__
    for name in (
        "_publish_alias_routing_quota_observations",
        "_pc16_failure_outcome",
        "_pc16_metadata_from_kwargs",
        "_pc16_status_text",
        "_pc16_structured_error_message",
        "_pc16_response_error_code",
        "_pc16_response_has_upstream_code",
        "_pc16_response_is_provider_503",
        "_pc16_attempted_provider_flag",
        "_pc16_response_was_not_dispatched",
        "_pc16_explicit_pre_send_message",
        "_pc16_text_marks_unsent",
        "_pc16_callback_has_native_usage",
        "_pc16_failure_is_unsent",
        "_pc16_metadata_without_usage",
        "_pc16_kwargs_for_unsent_failure",
        "_pc16_failure_generation_record",
        *_RECORD_API_NAMES,
    ):
        original = mod_globals.get(name)
        if original is None:
            raise RuntimeError(f"session_history.record missing API definition: {name}")
        if isinstance(original, FunctionType):
            installed = _rebind_to_host_globals(original, host_globals)
        else:
            # Classes (e.g. _NullSessionHistoryTransaction) keep their own
            # globals; methods resolve via class body. Publish shared class.
            installed = original
            try:
                installed.__module__ = __name__
            except Exception:
                pass
        mod_globals[name] = installed
        host_globals[name] = installed


def install() -> None:
    _install_record_functions()


_installed = False


def _ensure_installed() -> None:
    global _installed
    if _installed:
        return
    _install_record_functions()
    _installed = True


def __getattr__(name: str):
    # Lazy install if identity bind did not run first.
    if name in _RECORD_API_NAMES:
        _ensure_installed()
        try:
            return globals()[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(_RECORD_API_NAMES))
