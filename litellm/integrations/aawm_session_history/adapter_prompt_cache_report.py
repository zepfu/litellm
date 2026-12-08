"""Deployed consecutive-request cache reporting for Kimi, Z.AI, and Alibaba.

The comparison itself stays in ``adapter_prompt_cache``. This module turns
two session-history rows into that input, stores only the closed diagnosis,
and reads the last two finished generation rows per session in start
order. A completed row from another provider stays in that order when it is
the predecessor. The stored diagnosis is emitted only for an adapter current
row. It does not persist prepared bodies, fingerprint configuration, scope,
prompts, tool results, cache keys, or header values.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from litellm.integrations.aawm_session_history.adapter_prompt_cache import (
    compare_adapter_prompt_cache,
)
from litellm.types.utils import API_ROUTE_TO_CALL_TYPES, CallTypes
from litellm.integrations.aawm_session_history.codex_prompt_cache_drops import (
    _REQUIRED_DATABASE_NAME,
    validate_limit_and_timeout,
)
from litellm.integrations.aawm_session_history.writer import (
    _get_aawm_session_history_pool,
)

ADAPTER_PROMPT_CACHE_METADATA_KEY = "adapter_prompt_cache_v1"
ADAPTER_PROMPT_CACHE_PRIOR_KEY = "adapter_prompt_cache_prior"
ADAPTER_PROMPT_CACHE_FAMILIES = frozenset(
    {"kimi_code", "zai_coding_plan", "alibaba_token_plan"}
)
_LOOKBEHIND = timedelta(seconds=10)
# Conversational generation. Compaction is eligible separately. A missing
# call_type stays eligible so historical rows and ordinary passthrough keep
# their current predecessor behavior.
_CONVERSATIONAL_CALL_TYPES = frozenset(
    {
        CallTypes.completion.value,
        CallTypes.acompletion.value,
        CallTypes.text_completion.value,
        CallTypes.atext_completion.value,
        CallTypes.responses.value,
        CallTypes.aresponses.value,
        CallTypes.anthropic_messages.value,
        CallTypes.generate_content.value,
        CallTypes.agenerate_content.value,
        CallTypes.generate_content_stream.value,
        CallTypes.agenerate_content_stream.value,
        CallTypes.pass_through.value,
        CallTypes.llm_passthrough_route.value,
        CallTypes.allm_passthrough_route.value,
        CallTypes.arun_thread.value,
        CallTypes.run_thread.value,
        CallTypes.arun_thread_stream.value,
        CallTypes.run_thread_stream.value,
        CallTypes.send_message.value,
        CallTypes.asend_message.value,
    }
)
# Known non-conversational families from CallTypes, plus the trace-history
# accounting type. Membership is exact after the async prefix is stripped.
_NON_CONVERSATIONAL_CALL_TYPES = frozenset(
    call.value
    for call in CallTypes
    if call.value not in _CONVERSATIONAL_CALL_TYPES
) | {"wait_accounting"}
_ROUTE_TO_CALL_TYPE = {
    route: calls[0].value
    for route, calls in API_ROUTE_TO_CALL_TYPES.items()
    if calls
}

# Parameters: $1 since, $2 until, $3 limit.
# The time range is applied before the window. The 10-second lookbehind
# lets a pair whose prior row starts just before ``since`` still be the
# predecessor, without scanning the rest of the table.
# Eligibility is a finished conversational row: end_time is set, or the row is
# a compaction record. A stamped missing counter on an open 0/0 row is not
# finished. Known non-conversational operations and their API routes are
# dropped before ranking. An absent call_type stays eligible. Both Grok
# side-channel flags are dropped. Provider is not a ranking filter: a native
# generation from any provider stays in session order so it can be the
# predecessor. The emitted current row is an adapter family.
ADAPTER_PROMPT_CACHE_RECENT_PAIRS_SQL = """
WITH ranged AS (
    SELECT
        sh.session_id,
        sh.provider,
        sh.model,
        sh.litellm_call_id,
        sh.provider_response_id,
        sh.start_time,
        sh.end_time,
        sh.input_tokens,
        sh.cache_read_input_tokens,
        sh.is_compact_summary,
        sh.compact_summary_role,
        sh.metadata
    FROM public.session_history AS sh
    WHERE sh.start_time >= $1::timestamptz - INTERVAL '10 seconds'
      AND sh.start_time < $2::timestamptz
      AND (
            sh.end_time IS NOT NULL
         OR sh.is_compact_summary IS TRUE
      )
      AND (
            sh.input_tokens > 0
         OR sh.is_compact_summary IS TRUE
         OR sh.metadata ->> 'cached_tokens_state' IN
            ('positive', 'explicit_zero', 'missing')
      )
      AND COALESCE(sh.metadata ->> 'grok_side_channel', 'false') <> 'true'
      AND COALESCE(sh.metadata -> 'grok_prompt_cache_v1' ->> 'side_channel', 'false') <> 'true'
      AND CASE
            WHEN COALESCE(btrim(sh.call_type), '') = '' THEN TRUE
            ELSE lower(regexp_replace(btrim(sh.call_type), '^a', '')) NOT IN (
                'embedding', 'image_generation', 'image_edit',
                'moderation', 'transcription', 'speech', 'rerank', 'search',
                'realtime', 'responses_websocket', 'create_batch', 'retrieve_batch',
                'cancel_batch', 'get_assistants', 'create_assistants',
                'delete_assistant', 'create_thread', 'get_thread', '_add_message',
                'add_message', 'get_messages', 'file_retrieve', 'file_delete',
                'file_list', 'create_file', 'file_content', 'create_fine_tuning_job',
                'create_video', 'video_retrieve', 'video_content', 'video_remix',
                'video_list', 'video_retrieve_job', 'video_delete',
                'vector_store_file_create', 'vector_store_file_list',
                'vector_store_file_retrieve', 'vector_store_file_content',
                'vector_store_file_update', 'vector_store_file_delete',
                'vector_store_create', 'vector_store_search', 'create_container',
                'list_containers', 'retrieve_container', 'delete_container',
                'list_container_files', 'upload_container_file',
                'cancel_fine_tuning_job', 'list_fine_tuning_jobs',
                'retrieve_fine_tuning_job', 'list_input_items', 'ocr',
                'call_mcp_tool', 'list_mcp_tools', 'create_skill',
                'wait_accounting'
            )
            AND lower(regexp_replace(btrim(sh.call_type), '/+$', '')) NOT IN (
                '/embeddings', '/v1/embeddings', '/images/generations',
                '/v1/images/generations', '/images/edits', '/v1/images/edits',
                '/audio/transcriptions', '/v1/audio/transcriptions',
                '/audio/speech', '/v1/audio/speech', '/moderations',
                '/v1/moderations', '/rerank', '/v1/rerank', '/v2/rerank',
                '/search', '/v1/search', '/batches', '/v1/batches',
                '/files', '/v1/files', '/assistants', '/v1/assistants',
                '/threads', '/v1/threads', '/fine_tuning/jobs',
                '/v1/fine_tuning/jobs', '/videos', '/v1/videos',
                '/vector_stores', '/v1/vector_stores'
            )
            AND lower(btrim(sh.call_type)) !~ '^/v1?/(embeddings|images|audio|moderations|rerank|search|batches|files|assistants|threads|videos|vector_stores)(/|$)'
            AND lower(btrim(sh.call_type)) !~ '^(/v1)?/fine_tuning(/|$)'
          END
),
adapter_sessions AS (
    SELECT DISTINCT ranged.session_id
    FROM ranged
    WHERE ranged.provider IN ('kimi_code', 'zai_coding_plan', 'alibaba_token_plan')
),
ordered AS (
    SELECT
        ranged.*,
        ROW_NUMBER() OVER (
            PARTITION BY ranged.session_id
            ORDER BY ranged.start_time DESC, ranged.litellm_call_id DESC
        ) AS recency
    FROM ranged
    WHERE ranged.session_id IN (SELECT session_id FROM adapter_sessions)
)
SELECT
    session_id,
    provider,
    model,
    litellm_call_id,
    provider_response_id,
    start_time,
    end_time,
    input_tokens,
    cache_read_input_tokens,
    is_compact_summary,
    compact_summary_role,
    metadata
FROM ordered
WHERE recency <= 2
  AND (
        recency > 1
        OR provider IN ('kimi_code', 'zai_coding_plan', 'alibaba_token_plan')
      )
ORDER BY session_id, start_time, litellm_call_id
LIMIT $3::int
"""

_CLOSED_DIAGNOSIS_FIELDS = (
    "availability",
    "unavailable_reason",
    "classification",
    "compaction",
    "immediate_resume",
    "request_order",
    "prior_request_order",
    "idle_gap_seconds",
    "route",
    "lane",
    "retry",
    "failover",
    "request_id",
    "prior_request_id",
    "account_identity",
    "rapid_cached_token_loss",
    "zcode_session_header_present",
    "zcode_session_header_prior_present",
    "zcode_session_header_stable",
    "compaction_tokens_visible",
    "uncached_compaction_tokens_hidden",
)
_TOKEN_CHANGE_FIELDS = (
    "classification",
    "prior_cached_tokens",
    "current_cached_tokens",
    "prior_input_tokens",
    "current_input_tokens",
    "prior_cached_share",
    "current_cached_share",
    "cached_tokens_fell",
    "input_grew",
)
_PREFIX_FIELDS = (
    "availability",
    "unavailable_reason",
    "relation",
    "append_only",
    "settings_changed",
)
_CURRENT_DATABASE_SQL = "SELECT current_database()"


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _optional_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _mapping(value: Any) -> dict[str, Any]:
    """Copy a row or metadata value into a plain dict.

    asyncpg.Record implements the mapping interface, but ``dict(record)``
    is not reliable and a Mapping that is not a ``dict`` subclass must
    still yield its items. A record-like object with ``.items()`` is
    accepted the same way.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    if isinstance(value, Mapping) or callable(getattr(value, "items", None)):
        try:
            copied = dict(value.items())
        except (TypeError, ValueError, AttributeError):
            return {}
        if isinstance(copied, dict):
            return copied
    return {}


def _epoch_seconds(value: Any) -> float | None:
    if isinstance(value, datetime):
        return value.timestamp()
    return _optional_float(value)


def _cached_state(row: Mapping[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Keep a missing cached count missing. Do not coerce it to zero.

    ``cache_read_input_tokens`` is ``NOT NULL DEFAULT 0``. A zero without
    ``cached_tokens_state`` is that default, not a provider-reported zero.
    Only ``cached_tokens_state == "explicit_zero"`` is an explicit zero.
    A positive column value cannot be the integer default.
    """
    state = metadata.get("cached_tokens_state")
    if state not in {"positive", "explicit_zero", "missing", "unknown"}:
        cached = _optional_int(row.get("cache_read_input_tokens"))
        if cached is not None and cached > 0:
            state = "positive"
        else:
            state = "unknown"
            cached = None
        return {"cached_tokens": cached, "cached_tokens_state": state}
    cached = _optional_int(metadata.get("cached_tokens"))
    if cached is None:
        cached = _optional_int(row.get("cache_read_input_tokens"))
    if state == "missing":
        cached = None
    elif state == "explicit_zero":
        cached = 0
    elif state == "unknown":
        cached = None
    elif state == "positive" and (cached is None or cached <= 0):
        state = "unknown"
        cached = None
    return {"cached_tokens": cached, "cached_tokens_state": state}


def _row_is_compaction_event(row: Mapping[str, Any]) -> bool:
    return (
        row.get("is_compact_summary") is True
        and row.get("compact_summary_role") == "event"
    )


def _immediate_resume(prior: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """The next request after a compaction event, and only that request.

    A later ordinary call can still carry ``resume_context`` from the
    compaction summary. That role alone is not an immediate resume.
    """
    return (
        _row_is_compaction_event(prior)
        and not _row_is_compaction_event(current)
    )


def _idle_gap_seconds(prior: Mapping[str, Any], current: Mapping[str, Any]) -> float | None:
    start = _epoch_seconds(current.get("start_time"))
    end = _epoch_seconds(prior.get("end_time"))
    if start is None or end is None:
        return None
    return start - end


def _request_id(row: Mapping[str, Any]) -> str | None:
    return _optional_str(row.get("provider_response_id")) or _optional_str(
        row.get("litellm_call_id")
    )


def _stored_prefix_evidence(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    """Closed prefix lists stored on the row. Absent lists stay absent."""
    types = metadata.get("prefix_item_types")
    fingerprints = metadata.get("prefix_item_fingerprints")
    if not isinstance(types, list) or not isinstance(fingerprints, list):
        return None
    if not all(isinstance(item, str) for item in types):
        return None
    if not all(isinstance(item, str) for item in fingerprints):
        return None
    evidence: dict[str, Any] = {
        "prefix_item_types": list(types),
        "prefix_item_fingerprints": list(fingerprints),
    }
    if metadata.get("prefix_truncated") is True:
        evidence["prefix_truncated"] = True
    for field in ("model_digest", "tools_digest", "reasoning_effort_digest"):
        value = metadata.get(field)
        if isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value):
            evidence[field] = value
    return evidence


def _metadata_mapping(value: Any) -> dict[str, Any]:
    """Parse metadata whether the driver returned an object or a JSON string.

    asyncpg can return ``json`` as ``str``. ``_mapping`` already parses a
    top-level string; this applies the same parse to the nested column.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return _mapping(value)


def comparison_from_session_rows(
    prior: Mapping[str, Any],
    current: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the dict ``compare_adapter_prompt_cache`` expects from two rows.

    Compaction is an ``is_compact_summary`` event. Immediate resume is only
    the next non-compaction row after that event. ``resume_context`` on a
    later call is not enough. Missing usage stays missing.
    """
    prior_metadata = _metadata_mapping(prior.get("metadata"))
    current_metadata = _metadata_mapping(current.get("metadata"))
    prior_usage = _cached_state(prior, prior_metadata)
    current_usage = _cached_state(current, current_metadata)
    prior_input = _optional_int(prior.get("input_tokens"))
    current_input = _optional_int(current.get("input_tokens"))
    prior_provider = _optional_str(prior.get("provider"))
    current_provider = _optional_str(current.get("provider"))
    if (
        prior_provider is not None
        and current_provider is not None
        and prior_provider != current_provider
    ):
        token_change: dict[str, Any] = {"classification": "unavailable"}
        for key, value in (
            ("prior_cached_tokens", prior_usage.get("cached_tokens")),
            ("current_cached_tokens", current_usage.get("cached_tokens")),
            ("prior_input_tokens", prior_input),
            ("current_input_tokens", current_input),
        ):
            if isinstance(value, int) and not isinstance(value, bool):
                token_change[key] = value
        return {
            "availability": "unavailable",
            "unavailable_reason": "provider_scope_mismatch",
            "classification": "unavailable",
            "compaction": _row_is_compaction_event(current),
            "immediate_resume": False,
            "idle_gap_seconds": _idle_gap_seconds(prior, current),
            "lane": current_provider,
            "request_id": _request_id(current),
            "prior_request_id": _request_id(prior),
            "rapid_cached_token_loss": False,
            "token_change": token_change,
            "provider": current_provider,
            "prior_provider": prior_provider,
        }
    provider = current_provider or prior_provider
    # Do not nest ``usage``. The helper prefers that object and then treats a
    # missing cached count as unknown, which would hide the row counts.
    payload: dict[str, Any] = {
        **current_usage,
        "input_tokens": current_input,
        "compaction": _row_is_compaction_event(current),
        "immediate_resume": _immediate_resume(prior, current),
        "idle_gap_seconds": _idle_gap_seconds(prior, current),
        "route": _optional_str(current_metadata.get("passthrough_route_family"))
        or _optional_str(current_metadata.get("route_family")),
        "lane": provider,
        "retry": _optional_bool(current_metadata.get("retry")),
        "failover": _optional_bool(current_metadata.get("failover")),
        "request_id": _request_id(current),
        "account_identity": _optional_str(current_metadata.get("provider_account_hash")),
    }
    prior_payload: dict[str, Any] = {
        **prior_usage,
        "input_tokens": prior_input,
        "compaction": _row_is_compaction_event(prior),
        "request_id": _request_id(prior),
        "route": _optional_str(prior_metadata.get("passthrough_route_family"))
        or _optional_str(prior_metadata.get("route_family")),
        "lane": _optional_str(prior.get("provider")),
        "account_identity": _optional_str(prior_metadata.get("provider_account_hash")),
    }
    prior_prefix = _stored_prefix_evidence(prior_metadata)
    current_prefix = _stored_prefix_evidence(current_metadata)
    if prior_prefix is not None:
        prior_payload.update(prior_prefix)
    if current_prefix is not None:
        payload.update(current_prefix)
    if provider == "zai_coding_plan":
        payload["zcode_session_header_present"] = _optional_bool(
            current_metadata.get("zcode_session_header_present")
        )
        prior_payload["zcode_session_header_present"] = _optional_bool(
            prior_metadata.get("zcode_session_header_present")
        )
        current_digest = _optional_str(current_metadata.get("zcode_session_header_digest"))
        prior_digest = _optional_str(prior_metadata.get("zcode_session_header_digest"))
        if current_digest is not None and prior_digest is not None:
            payload["zcode_session_header_stable"] = current_digest == prior_digest
    return compare_adapter_prompt_cache(prior_payload, payload)


def _closed_prefix(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    closed: dict[str, Any] = {}
    availability = value.get("availability")
    if isinstance(availability, str):
        closed["availability"] = availability
    reason = value.get("unavailable_reason")
    if isinstance(reason, str):
        closed["unavailable_reason"] = reason
    relation = value.get("relation")
    if isinstance(relation, str):
        closed["relation"] = relation
    append_only = value.get("append_only")
    if isinstance(append_only, bool):
        closed["append_only"] = append_only
    settings = value.get("settings_changed")
    if isinstance(settings, list) and all(isinstance(item, str) for item in settings):
        closed["settings_changed"] = list(settings)
    return closed or None


def _closed_token_change(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    closed: dict[str, Any] = {}
    for key in _TOKEN_CHANGE_FIELDS:
        item = value.get(key)
        if key in {"prior_cached_tokens", "current_cached_tokens", "prior_input_tokens", "current_input_tokens"}:
            parsed = _optional_int(item)
            if parsed is not None or item is None and key in value:
                closed[key] = parsed
            continue
        if key in {"prior_cached_share", "current_cached_share"}:
            parsed_float = _optional_float(item)
            if parsed_float is not None or item is None and key in value:
                closed[key] = parsed_float
            continue
        if key in {"cached_tokens_fell", "input_grew"} and isinstance(item, bool):
            closed[key] = item
            continue
        if key == "classification" and isinstance(item, str):
            closed[key] = item
    return closed or None


def sanitize_adapter_prompt_cache_diagnosis(diagnosis: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the closed diagnosis. Drop bodies, keys, scope, and header values."""
    closed: dict[str, Any] = {}
    for key in _CLOSED_DIAGNOSIS_FIELDS:
        if key not in diagnosis:
            continue
        value = diagnosis.get(key)
        if key in {
            "availability",
            "unavailable_reason",
            "classification",
            "route",
            "lane",
            "request_id",
            "prior_request_id",
            "account_identity",
        }:
            if isinstance(value, str) or value is None:
                closed[key] = value
            continue
        if key in {
            "compaction",
            "immediate_resume",
            "retry",
            "failover",
            "rapid_cached_token_loss",
            "zcode_session_header_present",
            "zcode_session_header_prior_present",
            "zcode_session_header_stable",
            "compaction_tokens_visible",
            "uncached_compaction_tokens_hidden",
        }:
            if isinstance(value, bool) or value is None:
                closed[key] = value
            continue
        if key in {"request_order", "prior_request_order"}:
            parsed = _optional_int(value)
            if parsed is not None or value is None:
                closed[key] = parsed
            continue
        if key == "idle_gap_seconds":
            parsed_float = _optional_float(value)
            if parsed_float is not None or value is None:
                closed[key] = parsed_float
    token_change = _closed_token_change(diagnosis.get("token_change"))
    if token_change is not None:
        closed["token_change"] = token_change
    prefix = _closed_prefix(diagnosis.get("prefix_comparison"))
    if prefix is not None:
        closed["prefix_comparison"] = prefix
    return closed


def attach_adapter_cache_comparison(
    metadata: dict[str, Any],
    diagnosis: Mapping[str, Any],
) -> dict[str, Any]:
    """Store a sanitized diagnosis under ``adapter_prompt_cache_v1``."""
    stored = sanitize_adapter_prompt_cache_diagnosis(diagnosis)
    metadata[ADAPTER_PROMPT_CACHE_METADATA_KEY] = stored
    return stored


def _metadata_flag_is_true(value: Any) -> bool:
    if value is True:
        return True
    return isinstance(value, str) and value.strip().lower() == "true"


def _row_is_side_channel(row: Mapping[str, Any]) -> bool:
    """Match both flags the Grok drop query excludes before LAG."""
    metadata = row.get("metadata")
    if isinstance(metadata, str):
        metadata = _metadata_mapping(metadata)
    if not isinstance(metadata, Mapping):
        return False
    if _metadata_flag_is_true(metadata.get("grok_side_channel")):
        return True
    nested = metadata.get("grok_prompt_cache_v1")
    if isinstance(nested, str):
        nested = _metadata_mapping(nested)
    if isinstance(nested, Mapping) and _metadata_flag_is_true(nested.get("side_channel")):
        return True
    return False


def _resolved_call_type(value: str) -> str:
    """Map a stored operation name or request route onto one CallTypes value.

    The live writer stores ``kwargs['call_type']``. Trace-derived history
    stores ``user_api_key_request_route`` or the observation name. An unknown
    value stays as itself so an absent or custom route is not excluded.
    """
    normalized = value.strip().lower().rstrip("/")
    if not normalized:
        return ""
    if normalized.startswith("/") or normalized.startswith("http://") or normalized.startswith("https://"):
        path = normalized
        if "://" in path:
            path = path.split("://", 1)[1]
            path = path[path.find("/") :] if "/" in path else path
        path = path.rstrip("/") or "/"
        mapped = _ROUTE_TO_CALL_TYPE.get(path)
        if mapped is not None:
            return mapped
        for route, call_type in _ROUTE_TO_CALL_TYPE.items():
            if "{" not in route:
                continue
            pattern = "^" + re.sub(r"\{[^}]+\}", "[^/]+", route) + "$"
            if re.match(pattern, path):
                return call_type
        return path
    return normalized


def _call_type_is_generation(row: Mapping[str, Any]) -> bool:
    """Keep conversational generation, compaction, and unset historical types.

    A known non-conversational operation or its API route is not a request
    predecessor. A missing or unrecognized ``call_type`` stays eligible,
    including ordinary passthrough that did not record an operation name.
    """
    call_type = row.get("call_type")
    if not isinstance(call_type, str) or not call_type.strip():
        return True
    resolved = _resolved_call_type(call_type)
    if resolved in _CONVERSATIONAL_CALL_TYPES:
        return True
    return resolved not in _NON_CONVERSATIONAL_CALL_TYPES


def _row_is_finished_pair_candidate(row: Mapping[str, Any]) -> bool:
    """Match the SQL gate: a terminal generation or compaction row, before ranking.

    ``end_time`` marks a finished request. A compaction record is terminal
    even when that timestamp is absent. A stamped ``missing`` counter on an
    open 0/0 row is not finished and must not take a pair slot. An embedding
    or either Grok side-channel flag is not a predecessor.
    """
    if _row_is_side_channel(row) or not _call_type_is_generation(row):
        return False
    finished = row.get("end_time") is not None or row.get("is_compact_summary") is True
    if not finished:
        return False
    input_tokens = row.get("input_tokens")
    if isinstance(input_tokens, int) and not isinstance(input_tokens, bool) and input_tokens > 0:
        return True
    if row.get("is_compact_summary") is True:
        return True
    metadata = row.get("metadata")
    if isinstance(metadata, str):
        metadata = _metadata_mapping(metadata)
    if not isinstance(metadata, Mapping):
        return False
    return metadata.get("cached_tokens_state") in {"positive", "explicit_zero", "missing"}


def _pair_group_key(row: Mapping[str, Any]) -> str | None:
    """Session identity only. Provider scope is checked on the adjacent pair."""
    session_id = row.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return None
    return session_id


def _pair_diagnoses(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        # asyncpg may leave metadata as a JSON string. Parse it once so the
        # comparison sees cached_tokens_state and stored prefix fingerprints.
        if isinstance(row.get("metadata"), str):
            row = {**dict(row), "metadata": _metadata_mapping(row.get("metadata"))}
        if not _row_is_finished_pair_candidate(row):
            continue
        group_key = _pair_group_key(row)
        if group_key is None:
            continue
        grouped.setdefault(group_key, []).append(row)
    diagnoses: list[dict[str, Any]] = []
    for session_rows in grouped.values():
        ordered = sorted(
            session_rows,
            key=lambda row: (
                _epoch_seconds(row.get("start_time")) or 0.0,
                row.get("litellm_call_id") or "",
            ),
        )
        if len(ordered) < 2:
            continue
        prior, current = ordered[-2], ordered[-1]
        if _optional_str(current.get("provider")) not in ADAPTER_PROMPT_CACHE_FAMILIES:
            continue
        current_start = _epoch_seconds(current.get("start_time"))
        raw = comparison_from_session_rows(prior, current)
        diagnosis = sanitize_adapter_prompt_cache_diagnosis(raw)
        diagnosis["provider"] = _optional_str(current.get("provider"))
        prior_provider = _optional_str(raw.get("prior_provider"))
        if prior_provider is not None:
            diagnosis["prior_provider"] = prior_provider
        diagnosis["model"] = _optional_str(current.get("model"))
        if current_start is not None:
            diagnosis["current_start_epoch"] = current_start
        diagnoses.append(diagnosis)
    return diagnoses


async def report_adapter_cache_pairs(
    *,
    since: datetime,
    until: datetime,
    limit: int = 200,
    timeout_ms: int = 5_000,
) -> dict[str, Any]:
    """Read the last two finished rows per session and diagnose them.

    One statement. The time range is applied before the window, with a
    10-second lookbehind so a predecessor just outside ``since`` is still
    visible. No prompt text is projected.
    """
    if since.tzinfo is None or until.tzinfo is None:
        raise ValueError("since and until must be timezone-aware")
    if since >= until:
        raise ValueError("since must be earlier than until")
    validate_limit_and_timeout(limit=limit, timeout_ms=timeout_ms)
    pool = await _get_aawm_session_history_pool()
    async with pool.acquire() as conn:
        database_name = await conn.fetchval(_CURRENT_DATABASE_SQL)
        if database_name != _REQUIRED_DATABASE_NAME:
            raise RuntimeError(
                "adapter prompt-cache pair queries require database "
                f"{_REQUIRED_DATABASE_NAME!r}; connected database is {database_name!r}"
            )
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute(
                "SELECT set_config('statement_timeout', $1::text, true)",
                f"{timeout_ms}ms",
            )
            rows = await conn.fetch(
                ADAPTER_PROMPT_CACHE_RECENT_PAIRS_SQL,
                since,
                until,
                limit,
            )
    records = [_mapping(row) for row in rows]
    in_window = []
    for record in records:
        start = record.get("start_time")
        if isinstance(start, datetime) and since <= start < until:
            in_window.append(record)
            continue
        start_epoch = _epoch_seconds(start)
        since_epoch = since.timestamp()
        until_epoch = until.timestamp()
        if start_epoch is not None and since_epoch <= start_epoch < until_epoch:
            in_window.append(record)
    diagnoses = [
        item
        for item in _pair_diagnoses(records)
        if (item.get("current_start_epoch") or 0) >= since.timestamp()
        and (item.get("current_start_epoch") or 0) < until.timestamp()
    ]
    for item in diagnoses:
        item.pop("current_start_epoch", None)
    return {
        "database": database_name,
        "since": since,
        "until": until,
        "lookbehind": _LOOKBEHIND,
        "limit": limit,
        "timeout_ms": timeout_ms,
        "truncated": len(in_window) >= limit,
        "diagnoses": diagnoses,
    }


__all__ = [
    "ADAPTER_PROMPT_CACHE_FAMILIES",
    "ADAPTER_PROMPT_CACHE_METADATA_KEY",
    "ADAPTER_PROMPT_CACHE_PRIOR_KEY",
    "ADAPTER_PROMPT_CACHE_RECENT_PAIRS_SQL",
    "attach_adapter_cache_comparison",
    "comparison_from_session_rows",
    "report_adapter_cache_pairs",
    "sanitize_adapter_prompt_cache_diagnosis",
]
