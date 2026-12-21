"""Native prompt-cache evidence for one upstream generation attempt.

Owns ``metadata.pc16_cache_evidence_v1`` identity and native counts only.
Comparison and classification modules are optional siblings. This module
does not route, bill, or rewrite historical rows.
"""

from __future__ import annotations

import contextvars
import hmac
import importlib
import inspect
import json
import re
import secrets
from collections.abc import Mapping
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

PC16_CACHE_EVIDENCE_KEY = "pc16_cache_evidence_v1"
PC16_CACHE_EVIDENCE_SCHEMA_VERSION = 1

_TERMINAL_OUTCOMES = frozenset({"completed", "failed", "cancelled", "incomplete", "error", "unsent"})
_DISPATCH_KINDS = frozenset({"primary", "retry", "fallback", "parallel_branch", "reservation"})
_PRESENCE = frozenset({"present", "missing", "invalid"})
_SEMANTIC_SOURCES = frozenset({"provider_usage", "normalized_litellm", "client_visible", "absent"})
_COUNT_STATES = frozenset(
    {
        "explicit_zero",
        "positive",
        "missing",
        "invalid",
        "unsupported",
        "ineligible",
        "error",
        "cache_creation",
        "proxy_response_cache",
        "unknown",
    }
)

_ANTHROPIC_READ_KEYS = ("cache_read_input_tokens", "cacheReadInputTokens")
_GEMINI_READ_KEYS = ("cachedContentTokenCount",)
_OPENAI_DETAIL_KEYS = (
    "prompt_tokens_details",
    "input_tokens_details",
    "promptTokensDetails",
    "inputTokensDetails",
)
_OPENAI_CACHED_KEYS = ("cached_tokens", "cachedTokens")
_INPUT_KEYS = ("prompt_tokens", "input_tokens", "input")
_WRITE_KEYS = (
    "cache_creation_input_tokens",
    "cacheCreationInputTokens",
    "cache_write_input_tokens",
    "cacheWriteInputTokens",
    "cacheWriteInputTokenCount",
    "cache_write_tokens",
)

_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|authorization|bearer|access[_-]?token|refresh[_-]?token|"
    r"password|secret|credential|prompt_cache_key|cache_key|account[_-]?id|"
    r"raw_account|user_api_key|id_token)",
    re.IGNORECASE,
)
_DROPPED_VALUE_KEYS = frozenset(
    {
        "prompt",
        "prompts",
        "messages",
        "input_text",
        "content",
        "tools",
        "account_label",
    }
)
_SAFE_DERIVED_KEYS = frozenset({"cache_key_digest"})
_FIELD_STATUS_VALUES = frozenset({"missing", "new", "equal", "changed", "removed"})
_FINGERPRINT_LIST_KEYS = frozenset(
    {
        "message_fingerprint",
        "ingress_fingerprint",
        "outbound_fingerprint",
    }
)
_FINGERPRINT_RETAINED_BOUND = 40
# Prepared-request session headers only. Authorization, cookies, and bodies
# are not inputs. The cap is the retained name bound, not a wire limit.
_PC16_SESSION_HEADER_VALUE_BOUND = 512
_PC16_SESSION_HEADER_COUNT_BOUND = 32
_PC16_SESSION_HEADER_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_PC16_EXCLUDED_HEADER_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
    }
)
_PC16_SESSION_HEADER_NAMES = frozenset(
    {
        "anthropic-beta-session-id",
        "codex-thread-id",
        "session-id",
        "session_id",
        "x-aawm-session-id",
        "x-aawm-thread-id",
        "x-agent-session-id",
        "x-claude-code-session-id",
        "x-claude-session-id",
        "x-claude-thread-id",
        "x-codex-parent-thread-id",
        "x-codex-session-id",
        "x-codex-thread-id",
        "x-conversation-id",
        "x-grok-conv-id",
        "x-grok-session-id",
        "x-litellm-session-id",
        "x-meta-ai-gateway-session-id",
        "x-session-id",
        "x-tbh-session-id",
        "x-tbh-thread-id",
        "x-thread-id",
    }
)
# In-process predecessor registry only. These never belong on durable evidence.
_PC16_REGISTRY_ONLY_KEYS = frozenset(
    {
        "_pc16_overlap",
        "_pc16_first_followup",
        "_pc16_session_relation",
        "_pc16_session_gap",
        "_pc16_seq",
        "_pc16_sort_stamp",
        "_pc16_chain_truncated",
    }
)
_CALLER_PC16_METADATA_KEYS = (
    "pc16_cache_evidence_v1",
    "pc16_comparison",
    "pc16_classification",
    "pc16_cache_comparison",
    "pc16_cache_classification",
)
_HEX_DIGEST_RE = re.compile(r"^[0-9a-fA-F]{16,128}$")
_PROVIDER_NAMES = {
    "grok": "xai",
    "oa_xai": "xai",
    "google": "gemini",
    "nvidia": "nvidia_nim",
    "nvidia-nim": "nvidia_nim",
    "nvidia_nim": "nvidia_nim",
    "opencode": "opencode_zen",
    "opencode-zen": "opencode_zen",
    "zen": "opencode_zen",
}
_NOUS_ROUTES = frozenset(
    {
        "codex_nous_chat_completions_adapter",
        "anthropic_nous_chat_completions_adapter",
    }
)
_ROUTE_PROVIDERS = {
    "codex_responses": "openai",
    "openai_responses": "openai",
    "codex_grok_native_responses_adapter": "xai",
    "codex_xai_oauth_responses_adapter": "xai",
    "grok_cli_chat_proxy": "xai",
    "xai_oauth_api": "xai",
    "codex_nous_chat_completions_adapter": "nous",
    "codex_alibaba_token_plan_chat_completions_adapter": "alibaba_token_plan",
    "anthropic_alibaba_token_plan_chat_completions_adapter": "alibaba_token_plan",
    "codex_kimi_chat_completions_adapter": "kimi_code",
    "anthropic_kimi_chat_completions_adapter": "kimi_code",
    "codex_zai_coding_plan_chat_completions_adapter": "zai_coding_plan",
    "anthropic_zai_coding_plan_chat_completions_adapter": "zai_coding_plan",
    "codex_cohere_chat_completions_adapter": "cohere",
    "codex_openrouter_completion_adapter": "openrouter",
    "codex_nvidia_completion_adapter": "nvidia_nim",
    "codex_opencode_zen_adapter": "opencode_zen",
    "codex_opencode_go_adapter": "opencode_go",
    "codex_cursor_agent_aiserver_adapter": "cursor_agent",
    "muse_code": "muse",
}


def _maybe(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _fields_set(obj: Any) -> set | None:
    fields = getattr(obj, "model_fields_set", None)
    if fields is None:
        fields = getattr(obj, "__fields_set__", None)
    if isinstance(fields, (set, frozenset)):
        return set(fields)
    return None


def _field_is_set(obj: Any, key: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, Mapping):
        return key in obj
    fields = _fields_set(obj)
    if fields is not None and key in fields:
        return True
    # Usage.__init__ assigns remaining params after the model is built.
    # Those writes live on the instance, not in model_fields_set.
    extra = getattr(obj, "__pydantic_extra__", None)
    if isinstance(extra, Mapping) and key in extra:
        return True
    instance = getattr(obj, "__dict__", None)
    if isinstance(instance, dict) and key in instance:
        return True
    if fields is not None:
        return False
    return hasattr(obj, key)


def _exact_int(value: Any) -> int | None:
    """Return an int that was already an int. Bools and other types are not counts."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _count(
    count: int | None,
    presence: str,
    semantic_source: str,
    state: str,
) -> dict[str, Any]:
    if presence not in _PRESENCE:
        presence = "invalid"
    if semantic_source not in _SEMANTIC_SOURCES:
        semantic_source = "absent"
    if state not in _COUNT_STATES:
        state = "invalid"
    if state == "proxy_response_cache":
        semantic_source = "absent"
    return {
        "count": count,
        "presence": presence,
        "semantic_source": semantic_source,
        "state": state,
    }


def _missing(state: str = "missing") -> dict[str, Any]:
    return _count(None, "missing", "absent", state)


def _invalid(semantic_source: str = "provider_usage") -> dict[str, Any]:
    return _count(None, "invalid", semantic_source, "invalid")


def _from_int(value: int, semantic_source: str, *, write: bool = False) -> dict[str, Any]:
    if value < 0:
        return _invalid(semantic_source)
    if value == 0:
        return _count(0, "present", semantic_source, "explicit_zero")
    state = "cache_creation" if write else "positive"
    return _count(value, "present", semantic_source, state)


def _first_explicit(obj: Any, keys: tuple[str, ...]) -> tuple[str, Any] | None:
    for key in keys:
        if _field_is_set(obj, key):
            return key, _maybe(obj, key)
    return None


def _semantic_source(usage: Any, metadata: Mapping[str, Any] | None) -> str:
    requested = None
    if isinstance(metadata, Mapping):
        requested = metadata.get("usage_semantic_source")
        if requested is None and metadata.get("client_visible_usage") is True:
            requested = "client_visible"
    if requested in {"provider_usage", "normalized_litellm", "client_visible"}:
        return str(requested)
    if isinstance(usage, Mapping) and (
        "prompt_tokens" in usage and ("cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage)
    ):
        return "normalized_litellm"
    fields = _fields_set(usage)
    if (
        fields is not None
        and "prompt_tokens" in fields
        and ("cache_read_input_tokens" in fields or "cache_creation_input_tokens" in fields)
    ):
        return "normalized_litellm"
    return "provider_usage"


def _details(usage: Any) -> Any:
    for key in _OPENAI_DETAIL_KEYS:
        if _field_is_set(usage, key):
            value = _maybe(usage, key)
            if value is not None:
                return value
    return None


def _openai_cached_raw(details: Any) -> Any:
    if details is None:
        return None
    presence = _maybe(details, "cached_tokens_field_present")
    if presence is False:
        return None
    for key in _OPENAI_CACHED_KEYS:
        if isinstance(details, Mapping):
            if key in details:
                return details.get(key)
            continue
        fields = _fields_set(details)
        if fields is not None:
            if key in fields:
                return _maybe(details, key)
            continue
        if hasattr(details, key):
            return _maybe(details, key)
    return None


def _presence(usage: Any) -> dict[str, Any]:
    from litellm.integrations.aawm_agent_identity.provider_cache import (
        _cached_token_presence,
    )

    state = _cached_token_presence(usage)
    if not isinstance(state, Mapping):
        return {"cached_tokens_state": "unknown", "cached_tokens": None}
    return {
        "cached_tokens_state": state.get("cached_tokens_state"),
        "cached_tokens": state.get("cached_tokens"),
    }


def _grok_timing_side_channel(metadata: Mapping[str, Any] | None) -> bool:
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("grok_side_channel") is True:
        return True
    if metadata.get("grok_side_channel_excluded") is True:
        return True
    namespace = metadata.get("grok_prompt_cache_v1")
    return isinstance(namespace, Mapping) and namespace.get("side_channel") is True


def _interpret_explicit(raw: Any, semantic_source: str, *, write: bool = False) -> dict[str, Any]:
    if raw is None:
        return _missing()
    value = _exact_int(raw)
    if value is None:
        return _invalid(semantic_source)
    return _from_int(value, semantic_source, write=write)


def _detail_mapping(usage: Any) -> Mapping[str, Any] | None:
    if not isinstance(usage, Mapping):
        return None
    for key in _OPENAI_DETAIL_KEYS:
        value = usage.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def _native_cached_field_present(usage: Any) -> bool:
    """True when this process marked the provider field, not a stored default."""

    return getattr(usage, "_aawm_cached_tokens_field_present", None) is True


def _litellm_default_cache_zero(usage: Any) -> bool:
    """True when a 0 is LiteLLM's reconstructed default, not a native counter.

    ``_extract_cache_read_input_tokens`` and the metadata usage rebuild write
    ``0`` when the provider omitted the field. That pair is not a miss.
    A nested native dict that itself sets zero is not this case.
    """
    if usage is None or _native_cached_field_present(usage):
        return False
    if isinstance(usage, Mapping):
        if usage.get("cached_tokens_state") in {"positive", "explicit_zero", "missing"}:
            return False
        read_value = None
        saw_read = False
        for key in _ANTHROPIC_READ_KEYS:
            if key in usage:
                saw_read = True
                read_value = usage.get(key)
                break
        details = _detail_mapping(usage)
        if not saw_read or read_value != 0 or not isinstance(details, Mapping):
            return False
        if details.get("cached_tokens_field_present") is True:
            return False
        cached = details.get("cached_tokens", details.get("cachedTokens"))
        return cached == 0
    private_default = getattr(usage, "_cache_read_input_tokens", None)
    fields = _fields_set(usage)
    if private_default != 0 or fields is None:
        return False
    if any(key in fields for key in _ANTHROPIC_READ_KEYS):
        return False
    details = _details(usage)
    if details is None:
        return True
    if _maybe(details, "cached_tokens_field_present") is True:
        return False
    from litellm.integrations.aawm_agent_identity.provider_cache import (
        _provider_set_cached_tokens,
    )

    return not _provider_set_cached_tokens(details)


def _nested_cached_token_value(details: Any) -> Any:
    """Cached-token counter, unwrapping one nested dict. Absent stays absent."""

    raw = _openai_cached_raw(details)
    if not isinstance(raw, Mapping):
        return raw
    for key in _OPENAI_CACHED_KEYS:
        if key in raw:
            inner = raw.get(key)
            if isinstance(inner, Mapping):
                return None
            return inner
    return None


def _unstamped_nested_cache_dict(usage: Any) -> bool:
    """True when a nested counter cannot be a measured zero.

    ``_cached_token_presence`` already returns explicit_zero when the provider
    set the field or ``cached_tokens_state`` is explicit_zero. An integer 0 in
    that case is the report. A non-integer or negative nested value is not.
    An absent field is not this case. A reconstructed default of 0, with no
    provider field, stays unknown through ``_litellm_default_cache_zero``.
    """

    details = _detail_mapping(usage)
    if not isinstance(details, Mapping):
        return False
    if _native_cached_field_present(usage):
        return False
    if details.get("cached_tokens_field_present") is True:
        return False
    if "cached_tokens" not in details and "cachedTokens" not in details:
        return False
    parsed = _exact_int(_nested_cached_token_value(details))
    return parsed is None or parsed < 0


def _cached_read(usage: Any, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if _grok_timing_side_channel(metadata):
        # Timing side channels are not provider reads, even if a nested
        # metadata blob carries a token-shaped number.
        return _missing()
    if usage is None:
        return _missing()
    if _litellm_default_cache_zero(usage):
        # A normalized default of 0 is unknown, not a native miss.
        return _missing("unknown")
    semantic = _semantic_source(usage, metadata)
    candidates: list[int] = []
    saw_invalid = False

    anthropic = _first_explicit(usage, _ANTHROPIC_READ_KEYS)
    if anthropic is not None:
        parsed = _exact_int(anthropic[1])
        if anthropic[1] is not None and parsed is None:
            saw_invalid = True
        elif parsed is not None:
            candidates.append(parsed)

    gemini = _first_explicit(usage, _GEMINI_READ_KEYS)
    if gemini is not None:
        parsed = _exact_int(gemini[1])
        if gemini[1] is not None and parsed is None:
            saw_invalid = True
        elif parsed is not None:
            candidates.append(parsed)

    raw_openai = _nested_cached_token_value(_details(usage))
    if raw_openai is not None and _exact_int(raw_openai) is None:
        saw_invalid = True

    presence = _presence(usage)
    state = presence.get("cached_tokens_state")
    # A reported 0 stays explicit_zero. Only a non-integer nested value does not.
    if state == "explicit_zero" and _unstamped_nested_cache_dict(usage):
        state = "unknown"
    if state in {"positive", "explicit_zero"}:
        parsed = _exact_int(presence.get("cached_tokens"))
        if parsed is None:
            saw_invalid = True
        else:
            candidates.append(parsed)
    elif state == "unknown":
        parsed = _exact_int(raw_openai)
        if parsed is not None and parsed < 0:
            saw_invalid = True
        elif parsed is not None and parsed > 0:
            candidates.append(parsed)

    # A reconstructed 0 must not override a stamped missing. An inferred
    # missing, with no stamp, still leaves an explicit Anthropic zero intact.
    stamped_state = usage.get("cached_tokens_state") if isinstance(usage, Mapping) else None
    if stamped_state == "missing":
        candidates = [item for item in candidates if item > 0]
        if not candidates:
            return _missing()

    if saw_invalid and not candidates:
        return _invalid(semantic)
    if not candidates:
        if state == "unknown":
            return _missing("unknown")
        return _missing()
    distinct = set(candidates)
    if len(distinct) != 1:
        return _invalid(semantic)
    return _from_int(distinct.pop(), semantic, write=False)


def _exclusive_anthropic_input(usage: Any) -> bool:
    """True only for Anthropic ``input_tokens``, which excludes cache components.

    OpenAI ``prompt_tokens`` and Responses ``input_tokens`` already include
    cached tokens. A stamped OpenAI details counter keeps that total inclusive.
    """

    if _first_explicit(usage, ("prompt_tokens",)) is not None:
        return False
    if _first_explicit(usage, ("input_tokens",)) is None:
        return False
    if _first_explicit(usage, _ANTHROPIC_READ_KEYS + _WRITE_KEYS) is None:
        return False
    return _maybe(_details(usage), "cached_tokens_field_present") is not True


def _input_count(usage: Any, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if usage is None:
        return _missing()
    semantic = _semantic_source(usage, metadata)
    # LiteLLM ``prompt_tokens`` already includes Anthropic cache read and
    # cache write once. Do not add those counters again.
    prompt = _first_explicit(usage, ("prompt_tokens",))
    if prompt is not None:
        return _interpret_explicit(prompt[1], semantic)
    found = _first_explicit(usage, ("input_tokens", "input"))
    if found is None:
        return _missing()
    base = _interpret_explicit(found[1], semantic)
    if base.get("count") is None or found[0] != "input_tokens" or not _exclusive_anthropic_input(usage):
        return base
    # Native Anthropic ``input_tokens`` excludes cache read and cache write.
    # Include each explicit component once. Cache write is not a read.
    extra = 0
    read = _cached_read(usage, metadata)
    write = _cache_write(usage, metadata)
    if read.get("state") in {"positive", "explicit_zero"} and isinstance(read.get("count"), int):
        extra += read["count"]
    if write.get("state") in {"cache_creation", "explicit_zero"} and isinstance(write.get("count"), int):
        extra += write["count"]
    if extra == 0:
        return base
    return _from_int(base["count"] + extra, semantic)


def _cache_write(usage: Any, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if usage is None:
        return _missing()
    found = _first_explicit(usage, _WRITE_KEYS)
    if found is None:
        return _missing()
    # Write tokens stay on cache_write. They are never copied onto cached_read.
    return _interpret_explicit(
        found[1],
        _semantic_source(usage, metadata),
        write=True,
    )


def normalize_pc16_native_counts(
    usage: Any,
    *,
    metadata: Any = None,
    proxy_response_cache: bool = False,
) -> dict[str, Any]:
    """Normalize provider usage once into input, cached_read, and cache_write.

    A stored integer ``0`` without native presence stays ``unknown``.
    Explicit zero is presence ``present``, count ``0``, state ``explicit_zero``.
    ``cache_creation`` and ``proxy_response_cache`` are never provider reads.
    """
    meta = metadata if isinstance(metadata, Mapping) else None
    cached_read = _cached_read(usage, meta)
    if proxy_response_cache:
        cached_read = _count(None, "missing", "absent", "proxy_response_cache")
    return {
        "input": _input_count(usage, meta),
        "cached_read": cached_read,
        "cache_write": _cache_write(usage, meta),
        "input_normalized": True,
    }


def _keep_derived_field(key: str, item: Any, parent_key: str | None) -> bool:
    if key in _SAFE_DERIVED_KEYS:
        return True
    if parent_key != "fields" or key not in {"tools", "cache_key"}:
        return False
    return item is None or item in _FIELD_STATUS_VALUES


def _strip_secrets(value: Any, *, depth: int = 0, parent_key: str | None = None) -> Any:
    if depth > 6:
        return None
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            if _keep_derived_field(key, item, parent_key):
                cleaned[key] = item if parent_key == "fields" else _strip_secrets(item, depth=depth + 1, parent_key=key)
                continue
            if key in _DROPPED_VALUE_KEYS or _SECRET_KEY_RE.search(key):
                continue
            cleaned[key] = _strip_secrets(item, depth=depth + 1, parent_key=key)
        return cleaned
    if isinstance(value, (list, tuple)):
        items = list(value)
        # Never keep a truncated fingerprint and call it the whole prefix.
        if parent_key in _FINGERPRINT_LIST_KEYS and len(items) > _FINGERPRINT_RETAINED_BOUND:
            return None
        limit = len(items) if parent_key in _FINGERPRINT_LIST_KEYS else _FINGERPRINT_RETAINED_BOUND
        return [_strip_secrets(item, depth=depth + 1, parent_key=parent_key) for item in items[:limit]]
    if isinstance(value, str):
        lowered = value.lower()
        if lowered.startswith("bearer ") or value.startswith("sk-"):
            return None
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return None


def _account_scope(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"status": "unavailable", "scope_digest": None}
    digest = raw.get("scope_digest")
    status = raw.get("status")
    if not isinstance(digest, str) or _HEX_DIGEST_RE.fullmatch(digest) is None:
        return {"status": "unavailable", "scope_digest": None}
    if status != "trustworthy":
        return {"status": "unavailable", "scope_digest": None}
    return {"status": "trustworthy", "scope_digest": digest.lower()}


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.lower().startswith("bearer ") or stripped.startswith("sk-"):
        return None
    return stripped


def _enum(value: Any, allowed: frozenset[str], default: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return default


def build_pc16_attempt_evidence(
    *,
    identity: dict,
    usage: Any,
    metadata: Any = None,
    proxy_response_cache: bool = False,
    comparison: Any = None,
    classification: Any = None,
) -> dict[str, Any]:
    """Merge identity, native counts, and optional sibling objects.

    Extra non-secret keys on identity, comparison, and classification are kept.
    Prompts, credentials, full cache keys, bearer tokens, and raw account ids
    are dropped. Account scope keeps only status and scope_digest.
    """
    safe_identity = _strip_secrets(identity if isinstance(identity, Mapping) else {})
    if not isinstance(safe_identity, dict):
        safe_identity = {}
    ordinal = safe_identity.get("attempt_ordinal")
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 1:
        ordinal = 1
    evidence: dict[str, Any] = {
        **safe_identity,
        "schema_version": PC16_CACHE_EVIDENCE_SCHEMA_VERSION,
        "logical_call_id": _clean_text(safe_identity.get("logical_call_id")),
        "attempt_id": _clean_text(safe_identity.get("attempt_id")),
        "attempt_ordinal": ordinal,
        "resolved_provider": _clean_text(safe_identity.get("resolved_provider")) or "unknown",
        "wire_model": _clean_text(safe_identity.get("wire_model")),
        "endpoint": _clean_text(safe_identity.get("endpoint")),
        "alias": _clean_text(safe_identity.get("alias")),
        "environment": _clean_text(safe_identity.get("environment")),
        "deployed_revision": _clean_text(safe_identity.get("deployed_revision")),
        "terminal_outcome": _enum(
            safe_identity.get("terminal_outcome"),
            _TERMINAL_OUTCOMES,
            "incomplete",
        ),
        "dispatch_kind": _enum(
            safe_identity.get("dispatch_kind"),
            _DISPATCH_KINDS,
            "primary",
        ),
        "mirrored_observation": safe_identity.get("mirrored_observation") is True,
        "account_scope": _account_scope(safe_identity.get("account_scope")),
        "started_at": _attempt_epoch(safe_identity.get("started_at")),
        "completed_at": _attempt_epoch(safe_identity.get("completed_at")),
    }
    evidence.update(
        normalize_pc16_native_counts(
            usage,
            metadata=metadata,
            proxy_response_cache=proxy_response_cache,
        )
    )
    if isinstance(comparison, Mapping):
        evidence["comparison"] = _strip_secrets(comparison)
    if isinstance(classification, Mapping):
        evidence["classification"] = _strip_secrets(classification)
    return evidence


def _normalize_provider_name(value: Any) -> str | None:
    text = _clean_text(value)
    if text is None:
        return None
    lowered = text.lower().replace(" ", "_")
    if lowered in {"unknown", "none", "null"}:
        return None
    return _PROVIDER_NAMES.get(lowered, lowered)


def resolve_pc16_provider(
    upstream_provider: Any,
    model: Any,
    route: Any,
    alias: Any,
) -> str:
    """Return the actual upstream provider. Alias text is not evidence.

    A concrete upstream wins. Model text and route text do not override it.
    ``grok-build`` and an xAI upstream are ``xai``. The word nous in a route
    or a Nous alias does not replace a different upstream. Solar Mini keeps
    the upstream name instead of a guessed Upstage or Nous provider.
    """
    del alias  # alias alone must not select a provider
    upstream = _normalize_provider_name(upstream_provider)
    model_text = str(model or "").strip().lower()
    if upstream in {"xai", "grok", "oa_xai"} or "grok-build" in model_text:
        return "xai"
    if "solar" in model_text:
        return upstream or "unknown"
    if upstream is not None:
        return "nous" if upstream == "nous" or upstream.startswith("nous/") else upstream
    route_text = str(route or "").strip().lower()
    if route_text in _NOUS_ROUTES:
        return "nous"
    mapped = _ROUTE_PROVIDERS.get(route_text)
    if mapped is not None:
        return mapped
    return "unknown"


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


# Same strings as litellm.router. Importing the router here would cycle.
_ROUTER_INVOCATION_SECRET_KEY = "_aawm_router_invocation_secret"
_ROUTER_INVOCATION_RETRIES_KEY = "_aawm_router_invocation_retries"
_ROUTER_FALLBACK_DEPTH_KEY = "_aawm_router_fallback_depth"
_ROUTER_INVOCATION_MAC_KEY = secrets.token_bytes(32)


def mint_router_invocation_secret() -> str:
    """Secret only ``_begin_router_invocation_retries`` asks this process to mint.

    The value is JSON-safe and survives deepcopy. A caller who repeats one
    string on the list and the metadata cannot produce the MAC.
    """

    nonce = secrets.token_hex(16)
    mac = hmac.new(_ROUTER_INVOCATION_MAC_KEY, nonce.encode("ascii"), sha256).hexdigest()
    return f"{nonce}{mac}"


def router_invocation_secret_was_minted(secret: str) -> bool:
    """True when this process minted ``secret`` during router retry setup."""

    if not isinstance(secret, str) or len(secret) != 96:
        return False
    nonce, mac = secret[:32], secret[32:]
    expected = hmac.new(_ROUTER_INVOCATION_MAC_KEY, nonce.encode("ascii"), sha256).hexdigest()
    return hmac.compare_digest(expected, mac)


def _invocation_secret(source: Mapping[str, Any]) -> str | None:
    secret = source.get(_ROUTER_INVOCATION_SECRET_KEY)
    if router_invocation_secret_was_minted(secret):
        return secret
    return None


def _router_invocation_secret(metadata: Mapping[str, Any], kwargs: Mapping[str, Any]) -> str | None:
    """Secret this router installed for the invocation. A caller secret is replaced first."""

    for source in _retry_metadata_sources(metadata, kwargs):
        secret = _invocation_secret(source)
        if secret is not None:
            return secret
    return None


def _mapping_sources(*values: Any) -> list[Mapping[str, Any]]:
    sources: list[Mapping[str, Any]] = []
    for value in values:
        if isinstance(value, Mapping) and all(value is not item for item in sources):
            sources.append(value)
    return sources


def _retry_metadata_sources(
    metadata: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """Metadata dicts that may carry the router's own retry write."""

    params = kwargs.get("litellm_params")
    standard = kwargs.get("standard_logging_object")
    nested_params = params if isinstance(params, Mapping) else {}
    nested_standard = standard if isinstance(standard, Mapping) else {}
    return _mapping_sources(
        metadata,
        metadata.get("litellm_metadata"),
        nested_params.get("metadata"),
        nested_params.get("litellm_metadata"),
        nested_standard.get("metadata"),
        nested_standard.get("litellm_metadata"),
    )


def _router_attempted_retries(metadata: Mapping[str, Any], kwargs: Mapping[str, Any]) -> int | None:
    """Failures already logged for this invocation. A caller integer is not a retry."""

    if _router_invocation_secret(metadata, kwargs) is None:
        return None
    return len(_router_previous_entries(metadata, kwargs))


def _router_fallback_depth(metadata: Mapping[str, Any], kwargs: Mapping[str, Any]) -> int:
    """Depth this router wrote while continuing a minted invocation. A caller value is not one."""

    if _router_invocation_secret(metadata, kwargs) is None:
        return 0
    for source in _retry_metadata_sources(metadata, kwargs):
        depth = source.get(_ROUTER_FALLBACK_DEPTH_KEY)
        if isinstance(depth, int) and not isinstance(depth, bool) and depth > 0:
            return depth
    return 0


def _dispatch_and_ordinal(
    metadata: Mapping[str, Any],
    standard: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> tuple[str, int]:
    """Kind and ordinal from a router-owned retry write, else the logging payload.

    Merged request metadata is not a dispatch. A caller attempted_retries integer
    stays ignored. This invocation's logged failures are the retry count.
    """

    retries = _router_attempted_retries(metadata, kwargs)
    if retries is None:
        retries = _int_or_none(standard.get("attempted_retries"))
    # fallback_model_group on caller metadata is not a fallback. The router
    # depth is. standard_logging still carries an explicit fallback fact.
    fallback = _router_fallback_depth(metadata, kwargs) > 0 or (
        standard.get("is_fallback") is True
        or standard.get("fallback") is True
        or standard.get("failover") is True
    )
    parallel = standard.get("parallel_branch") is True or standard.get("is_parallel_request") is True
    reservation = standard.get("reservation") is True or standard.get("unsent_reservation") is True
    if reservation:
        kind = "reservation"
    elif fallback:
        kind = "fallback"
    elif parallel:
        kind = "parallel_branch"
    elif retries is not None and retries > 0:
        kind = "retry"
    else:
        kind = "primary"
    if kind == "retry" or (kind == "fallback" and retries):
        return kind, (retries or 1) + 1
    return kind, 1


def _alias_name(metadata: Mapping[str, Any], inbound_alias: Any, wire_model: str | None) -> str | None:
    for key in (
        "requested_model_alias",
        "model_alias_label",
        "codex_auto_agent_alias",
        "anthropic_auto_agent_alias",
    ):
        text = _clean_text(metadata.get(key))
        if text is not None and "/" not in text:
            return text
    inbound = _clean_text(inbound_alias)
    if inbound is not None and "/" not in inbound and inbound != wire_model:
        return inbound
    return None


def _hex_digest_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.lower().startswith("sha256:"):
        text = text.split(":", 1)[1]
    if _HEX_DIGEST_RE.fullmatch(text) is None:
        return None
    return text.lower()


def _provenance_matches(candidate: Any, producer: Any) -> bool:
    try:
        module = importlib.import_module(producer[0])
        token = getattr(module, producer[1])()
    except Exception:  # noqa: BLE001 - a missing producer is an absent account
        return False
    return candidate is token


def _server_verified_account_digest(metadata: Mapping[str, Any]) -> str | None:
    """Digest this process already produced. Caller hex is not that digest."""

    validated = metadata.get("aawm_validated_xai_oauth_server_account")
    if isinstance(validated, Mapping) and _provenance_matches(
        validated.get("aawm_server_provenance"),
        (
            "litellm.proxy.pass_through_endpoints.aawm_alias_routing.xai_oauth",
            "validated_xai_oauth_server_account_provenance",
        ),
    ):
        digest = _hex_digest_text(validated.get("xai_oauth_account_hash"))
        if digest is not None:
            return digest
    try:
        zen = importlib.import_module(
            "litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime",
        )
    except Exception:  # noqa: BLE001 - zen selection is optional here
        return None
    selected = zen._selected_zen_provider_account_hash.get()
    if not zen._is_opencode_provider_account_digest(selected):
        return None
    if metadata.get("provider_account_hash") != selected:
        return None
    return _hex_digest_text(selected)


def _scope_from_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    # ``account_hash``, ``provider_account_hash``, and ``scope_digest`` stay
    # unavailable when they are only caller hex. A label is never a digest.
    digest = _server_verified_account_digest(metadata)
    if digest is None:
        return {"status": "unavailable", "scope_digest": None}
    return _account_scope({"status": "trustworthy", "scope_digest": digest})


_CALLER_IDENTITY_KEYS = frozenset(
    {
        "mirrored_observation",
        "duplicate_observation",
        "attempt_id",
        "mirrored_attempt_id",
        "dispatch_kind",
        "pc16_dispatch_kind",
        "terminal_outcome",
        "pc16_terminal_outcome",
        "attempt_ordinal",
        "attempted_retries",
        "is_fallback",
        "fallback",
        "failover",
        "fallback_model_group",
        "parallel_branch",
        "is_parallel_request",
        "reservation",
        "unsent_reservation",
        "aawm_stream_incomplete_reason",
        "aawm_stream_incomplete",
        "logical_call_id",
        "aawm_logical_call_id",
        "aawm_stream_recovery_parent_litellm_call_id",
        "cancelled",
        "litellm_fork_version",
    }
)


def _recorded_exception_was_cancelled(value: Any) -> bool:
    if value is None or isinstance(value, (str, bytes, bytearray, dict, list, tuple, int, float, bool)):
        return False
    return _cancelled_dispatch(value)


_EXPLICIT_PRE_SEND_MESSAGES = frozenset({"pre_send_aborted", "pre-send aborted"})


def _provider_call_attempted(value: Any) -> bool | None:
    """attempted_provider_call when the object states it. A missing flag is not False."""

    if isinstance(value, dict):
        flag = value.get("attempted_provider_call")
    elif isinstance(value, (str, bytes, bytearray, list, tuple, int, float, bool)) or value is None:
        return None
    else:
        flag = getattr(value, "attempted_provider_call", None)
    return flag if isinstance(flag, bool) else None


def _explicit_pre_send_message(value: Any) -> str:
    """The whole error.message, not a sentence that merely contains the words."""

    structured = _server_error_message(value).strip().lower()
    if structured:
        return structured
    if isinstance(value, BaseException):
        own = getattr(value, "message", None)
        if isinstance(own, str) and own.strip():
            return own.strip().lower()
        args = getattr(value, "args", ())
        if len(args) == 1 and isinstance(args[0], str):
            return args[0].strip().lower()
    return ""


def _server_error_message(value: Any) -> str:
    """error.message when error is a dict. Not choice text or a payload dump."""

    if isinstance(value, dict):
        error = value.get("error")
    else:
        error = getattr(value, "error", None)
    if not isinstance(error, dict):
        return ""
    message = error.get("message")
    return message if isinstance(message, str) else ""


def _usage_carried_on(value: Any) -> Any:
    """Usage on this object. Logging kwargs are not this object's usage."""

    if isinstance(value, dict):
        return value.get("usage")
    if value is None or isinstance(value, (str, bytes, bytearray, list, tuple, int, float, bool)):
        return None
    return getattr(value, "usage", None)


def _value_has_native_usage(value: Any) -> bool:
    """Provider tokens on the failure object itself, not a stale logging copy."""

    usage = _usage_carried_on(value)
    counts = normalize_pc16_native_counts(usage)
    for key in ("input", "cached_read", "cache_write"):
        part = counts.get(key)
        count = part.get("count") if isinstance(part, dict) else None
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return True
    found = _first_explicit(usage, ("completion_tokens", "output_tokens"))
    return (
        found is not None
        and isinstance(found[1], int)
        and not isinstance(found[1], bool)
        and found[1] > 0
    )


def _exception_was_not_dispatched(value: Any) -> bool:
    """Server exception fact. A caller string or metadata flag is not one."""

    if value is None or isinstance(value, (str, bytes, bytearray, list, tuple, int, float, bool)):
        return False
    flag = _provider_call_attempted(value)
    if flag is False:
        return True
    # An upstream sentence that mentions the words is still a dispatched failure.
    if flag is True:
        return False
    # Billed usage on this payload beats a bare exact pre_send message.
    if _value_has_native_usage(value):
        return False
    return _explicit_pre_send_message(value) in _EXPLICIT_PRE_SEND_MESSAGES


def _standard_status_is_incomplete(standard: Mapping[str, Any]) -> bool:
    values = [standard.get("status")]
    fields = standard.get("status_fields")
    if isinstance(fields, Mapping):
        values.append(fields.get("llm_api_status"))
    for value in values:
        if isinstance(value, str) and value.strip().lower() in {"incomplete", "response.incomplete"}:
            return True
    return False


_CHECKOUT_PARENTS = 3
_GIT_TEXT_LIMIT = 128
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _read_limited(path: Path) -> str | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read(_GIT_TEXT_LIMIT)
    except OSError:
        return None


def _sha_text(value: str | None) -> str | None:
    if not value or not value.strip():
        return None
    line = value.strip().splitlines()[0].strip().lower()
    if _GIT_SHA_RE.fullmatch(line):
        return line
    return None


def _ref_file(git_dir: Path, ref: str) -> Path | None:
    parts = ref.split("/")
    if len(parts) < 2 or parts[0] != "refs" or any(part in {"", ".", ".."} for part in parts):
        return None
    candidate = git_dir.joinpath(*parts)
    try:
        candidate.resolve().relative_to(git_dir.resolve())
    except (OSError, ValueError):
        return None
    return candidate


def _git_dir(root: Path) -> Path | None:
    entry = root / ".git"
    if entry.is_dir():
        return entry
    if not entry.is_file():
        return None
    text = _read_limited(entry)
    if text is None or not text.strip():
        return None
    line = text.strip().splitlines()[0].strip()
    prefix = "gitdir:"
    if not line.startswith(prefix):
        return None
    raw = line[len(prefix) :].strip()
    if not raw or "\x00" in raw:
        return None
    git_dir = Path(raw)
    if not git_dir.is_absolute():
        git_dir = entry.parent / git_dir
    if not git_dir.is_dir():
        return None
    return git_dir


def _sha_at_ref(git_dir: Path, ref: str) -> str | None:
    direct = _ref_file(git_dir, ref)
    if direct is not None:
        found = _sha_text(_read_limited(direct))
        if found is not None:
            return found
    common_text = _read_limited(git_dir / "commondir")
    if common_text is None or not common_text.strip():
        return None
    common = Path(common_text.strip().splitlines()[0].strip())
    if not common.is_absolute():
        common = git_dir / common
    if not common.is_dir():
        return None
    loose = _ref_file(common, ref)
    if loose is None:
        return None
    return _sha_text(_read_limited(loose))


@lru_cache(maxsize=1)
def _deployment_checkout_revision() -> str | None:
    """Checkout HEAD for this process. One read. Package versions are not a revision."""

    try:
        root = Path(__file__).resolve().parents[_CHECKOUT_PARENTS]
    except (IndexError, OSError):
        return None
    package = root / "litellm"
    try:
        owned = Path(__file__).resolve().is_relative_to(package.resolve())
    except (OSError, ValueError):
        return None
    if not owned or not (package / "__init__.py").is_file():
        return None
    git_dir = _git_dir(root)
    if git_dir is None:
        return None
    head = _read_limited(git_dir / "HEAD")
    sha = _sha_text(head)
    if sha is not None:
        return sha
    if head is None or not head.strip():
        return None
    line = head.strip().splitlines()[0].strip()
    prefix = "ref:"
    if not line.startswith(prefix):
        return None
    ref = line[len(prefix) :].strip()
    if not ref.startswith("refs/"):
        return None
    return _sha_at_ref(git_dir, ref)


def _revision_for_pc16(metadata: Mapping[str, Any], supplied: Any) -> str | None:
    """PC16 revision from the process checkout. Caller version strings are not used."""

    del metadata, supplied
    return _deployment_checkout_revision()


def _sealed_namespace_logical_id(metadata: Mapping[str, Any]) -> str | None:
    """Logical id frozen on a namespace this process sealed."""

    namespace = metadata.get("codex_prompt_cache_v1")
    if not isinstance(namespace, Mapping):
        return None
    attempts = namespace.get("attempts")
    if not isinstance(attempts, Mapping):
        return None
    sealed = any(
        isinstance(entry, Mapping) and entry.get("_pc16_attempt_token") is _PC16_ATTEMPT_TOKEN
        for entry in attempts.values()
    )
    if not sealed:
        return None
    return _clean_text(namespace.get("logical_request_id"))


def _outcome_from_server_facts(
    call: Mapping[str, Any],
    metadata: Mapping[str, Any],
    standard: Mapping[str, Any],
    dispatch_kind: str,
) -> str:
    """Outcome from sealed-independent server facts. Caller outcome strings are not facts."""

    del metadata
    current = call.get("exception")
    original = call.get("original_exception")
    if _exception_was_not_dispatched(current) or _exception_was_not_dispatched(original):
        return "unsent"
    if _recorded_exception_was_cancelled(current) or _recorded_exception_was_cancelled(original):
        return "cancelled"
    if current is not None or original is not None:
        return "failed"
    if _standard_status_is_incomplete(standard):
        return "incomplete"
    if dispatch_kind == "reservation":
        return "unsent"
    return "completed"


def build_pc16_attempt_identity(
    *,
    metadata: Mapping[str, Any] | None = None,
    kwargs: Mapping[str, Any] | None = None,
    resolved_provider: Any = None,
    wire_model: Any = None,
    route: Any = None,
    endpoint: Any = None,
    environment: Any = None,
    deployed_revision: Any = None,
    inbound_alias: Any = None,
) -> dict[str, Any]:
    """Identity for one upstream attempt. Caller flags cannot rename or mirror it."""
    meta = metadata if isinstance(metadata, Mapping) else {}
    call = kwargs if isinstance(kwargs, Mapping) else {}
    standard = call.get("standard_logging_object")
    if not isinstance(standard, Mapping):
        standard = {}
    # merged request metadata can carry these. Sealed attempts and recorded
    # exceptions are applied by the caller of this helper, not by these keys.
    server_meta = {key: value for key, value in meta.items() if key not in _CALLER_IDENTITY_KEYS}
    dispatch_kind, attempt_ordinal = _dispatch_and_ordinal(meta, standard, call)
    logical_call_id = _sealed_namespace_logical_id(meta) or _clean_text(call.get("litellm_call_id"))
    call_id = _clean_text(call.get("litellm_call_id")) or logical_call_id
    if dispatch_kind == "primary" and attempt_ordinal == 1 or call_id is not None and call_id != logical_call_id:
        attempt_id = call_id
    else:
        attempt_id = f"{logical_call_id or call_id}:{dispatch_kind}:{attempt_ordinal}"
    terminal_outcome = _outcome_from_server_facts(call, server_meta, standard, dispatch_kind)
    model = _clean_text(wire_model)
    provider = resolve_pc16_provider(resolved_provider, model, route, _alias_name(meta, inbound_alias, model))
    return {
        "logical_call_id": logical_call_id,
        "attempt_id": attempt_id,
        "attempt_ordinal": attempt_ordinal,
        "resolved_provider": provider,
        "wire_model": model,
        "endpoint": _clean_text(endpoint) or _clean_text(meta.get("user_api_key_request_route")),
        "alias": _alias_name(meta, inbound_alias, model),
        "environment": _clean_text(environment),
        "deployed_revision": _revision_for_pc16(meta, deployed_revision),
        "terminal_outcome": terminal_outcome,
        "dispatch_kind": dispatch_kind,
        "mirrored_observation": False,
        "account_scope": _scope_from_metadata(server_meta),
    }


def _digest_extension_context(context: Any) -> dict[str, Any]:
    if not isinstance(context, Mapping):
        return {}
    allowed = {
        "logical_call_id",
        "attempt_id",
        "attempt_ordinal",
        "resolved_provider",
        "wire_model",
        "endpoint",
        "alias",
        "environment",
        "deployed_revision",
        "terminal_outcome",
        "dispatch_kind",
        "mirrored_observation",
        "route",
        "scope_digest",
    }
    digested: dict[str, Any] = {}
    for key in allowed:
        if key not in context:
            continue
        value = context.get(key)
        if isinstance(value, str) and (
            value.lower().startswith("bearer ") or value.startswith("sk-") or _SECRET_KEY_RE.search(key)
        ):
            continue
        if key == "scope_digest" and not (isinstance(value, str) and _HEX_DIGEST_RE.fullmatch(value)):
            continue
        digested[key] = value
    scope = context.get("account_scope")
    if isinstance(scope, Mapping):
        digest = scope.get("scope_digest")
        if isinstance(digest, str) and _HEX_DIGEST_RE.fullmatch(digest):
            digested["scope_digest"] = digest.lower()
    return digested


def _call_optional_extension(
    module_name: str,
    function_name: str,
    context: Any,
    failure: dict[str, Any],
) -> dict[str, Any] | None:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    function = getattr(module, function_name, None)
    if function is None:
        return dict(failure)
    digested = _digest_extension_context(context)
    try:
        try:
            result = function(digested)
        except TypeError:
            result = function(**digested)
    except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
        return dict(failure)
    if not isinstance(result, Mapping):
        return dict(failure)
    stripped = _strip_secrets(result)
    return stripped if isinstance(stripped, dict) else dict(failure)


def _proxy_response_cache(kwargs: Mapping[str, Any], metadata: Mapping[str, Any]) -> bool:
    if kwargs.get("cache_hit") is True or metadata.get("cache_hit") is True:
        return True
    standard = kwargs.get("standard_logging_object")
    return isinstance(standard, Mapping) and standard.get("cache_hit") is True


def _count_metadata_for_side_channel(
    metadata: Mapping[str, Any],
    *,
    resolved_provider: Any,
    resolved_model: Any,
    usage: Any,
) -> Mapping[str, Any]:
    """Keep the caller's metadata. Zero or missing usage is not a side channel."""

    del resolved_provider, resolved_model, usage
    return metadata


_PC16_LAUNCH_WORKLOADS = frozenset({"ordinary", "subagent", "auto_review", "memory", "validation", "synthetic"})
_PC16_VALIDATION_HEADER = "x-aawm-cache-validation"
PC16_SERVER_VALIDATION_MARKER = "pc16_server_validation_marker"
PC16_REDUCED_SERVER_CONTEXT_KEY = "pc16_reduced_server_context"
_PC16_REDUCED_WORKLOADS = frozenset({"ordinary", "subagent", "auto_review", "memory"})
_PC16_VALIDATION_TOKEN = object()
_PC16_MEMORY_TOKEN = object()
_PC16_ORDINARY_TOKEN = object()
_PC16_SUBAGENT_TOKEN = object()
_PC16_AUTO_REVIEW_TOKEN = object()
_PC16_SEND_TOKEN = object()
_PC16_ATTEMPT_TOKEN = object()
_PC16_WORKLOAD_TOKENS = {
    "ordinary": ("_pc16_ordinary_token", _PC16_ORDINARY_TOKEN),
    "subagent": ("_pc16_subagent_token", _PC16_SUBAGENT_TOKEN),
    "auto_review": ("_pc16_auto_review_token", _PC16_AUTO_REVIEW_TOKEN),
}
# Drop these by key. A deep copy is a new object, and safe_json_dumps
# stringifies that object if the key is still present.
_PC16_PROCESS_MARKER_KEYS = frozenset(
    {
        "_pc16_memory_token",
        "_pc16_validation_token",
        *(key for key, _token in _PC16_WORKLOAD_TOKENS.values()),
    }
)
_PC16_AUTO_REVIEW_ALIASES = frozenset(
    {"codex-auto-review", "auto-review", "chatgpt/codex-auto-review"}
)
_PC16_PROVIDER_SEND = "pc16_provider_send"
_PC16_SESSION_RELATIONS = frozenset({"new_session", "idle_gap", "scope_change", "same_session", "unknown"})
_CALLER_VALIDATION_KEYS = (
    "validation_marker",
    "x-aawm-cache-validation",
    "pc16_validation_marker",
    PC16_SERVER_VALIDATION_MARKER,
)
_PC16_PRINCIPAL_FIELDS = ("api_key_hash", "user_api_key_hash")
_PC16_SERVER_PRINCIPAL_HASH_RE = re.compile(r"^(?:hashed-jwt-)?[0-9a-f]{64}$")
_PC16_SETTINGS_KEYS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "stream",
    "reasoning_effort",
    "service_tier",
)
def _request_state(request: Any) -> Any:
    return getattr(request, "state", None)


def _set_request_state(request: Any, name: str, value: Any) -> bool:
    """Write one attribute on this request. A missing state stores nothing."""

    state = _request_state(request)
    if state is None:
        return False
    try:
        setattr(state, name, value)
    except Exception:  # noqa: BLE001 - a missing state object is not a label
        return False
    return True


def _state_workload_kind(request: Any) -> str | None:
    kind = getattr(_request_state(request), "_pc16_server_workload_kind", None)
    if kind in {"ordinary", "subagent", "auto_review", "memory"}:
        return kind
    return None


def _state_validation(request: Any) -> bool:
    return getattr(_request_state(request), "_pc16_server_validation", False) is True


def pc16_reduced_server_context(request: Any) -> dict[str, Any] | None:
    """Kind and validation presence for this request. Nothing else."""

    reduced: dict[str, Any] = {}
    kind = _state_workload_kind(request)
    if kind is not None:
        reduced["workload"] = kind
    if _state_validation(request):
        reduced["validation"] = True
    return reduced or None


def place_pc16_reduced_server_context(carrier: Any, request: Any) -> None:
    """Copy reduced evidence onto one server logging dict.

    The carrier is the kwargs object session history already receives.
    The FastAPI request, the auth object, the body, and a dict id stay
    off that object. A missing decision removes a stale key.
    """

    if not isinstance(carrier, dict):
        return
    reduced = pc16_reduced_server_context(request)
    if reduced is None:
        carrier.pop(PC16_REDUCED_SERVER_CONTEXT_KEY, None)
        return
    carrier[PC16_REDUCED_SERVER_CONTEXT_KEY] = dict(reduced)


def _accepted_reduced_context(value: Any) -> dict[str, Any] | None:
    """Accept only a server-shaped kind and validation flag."""

    if not isinstance(value, dict) or not value:
        return None
    if set(value.keys()) - {"workload", "validation"}:
        return None
    accepted: dict[str, Any] = {}
    if "workload" in value:
        workload = value.get("workload")
        if workload not in _PC16_REDUCED_WORKLOADS:
            return None
        accepted["workload"] = workload
    if "validation" in value:
        if value.get("validation") is not True:
            return None
        accepted["validation"] = True
    return accepted or None


def _reduced_on_carrier(carrier: Any) -> dict[str, Any] | None:
    if not isinstance(carrier, Mapping):
        return None
    return _accepted_reduced_context(carrier.get(PC16_REDUCED_SERVER_CONTEXT_KEY))


def _reduced_context_from_kwargs(kwargs: Any) -> dict[str, Any] | None:
    """Read reduced evidence from logging kwargs. Metadata is not a source."""

    if not isinstance(kwargs, Mapping):
        return None
    found = _reduced_on_carrier(kwargs)
    if found is not None:
        return found
    params = kwargs.get("litellm_params")
    found = _reduced_on_carrier(params)
    if found is not None:
        return found
    if isinstance(params, Mapping):
        found = _reduced_on_carrier(params.get("proxy_server_request"))
        if found is not None:
            return found
    found = _reduced_on_carrier(kwargs.get("proxy_server_request"))
    if found is not None:
        return found
    for logging_key in ("litellm_logging_obj", "logging_obj"):
        details = getattr(kwargs.get(logging_key), "model_call_details", None)
        found = _reduced_context_from_logging_details(details)
        if found is not None:
            return found
    return _reduced_context_from_logging_details(kwargs.get("model_call_details"))


def _reduced_context_from_logging_details(details: Any) -> dict[str, Any] | None:
    if not isinstance(details, Mapping):
        return None
    found = _reduced_on_carrier(details)
    if found is not None:
        return found
    params = details.get("litellm_params")
    found = _reduced_on_carrier(params)
    if found is not None:
        return found
    if isinstance(params, Mapping):
        return _reduced_on_carrier(params.get("proxy_server_request"))
    return None


def _strip_live_process_markers(value: dict[str, Any]) -> None:
    """Drop non-JSON process objects. Client strings stay in the digest."""

    for key in _PC16_PROCESS_MARKER_KEYS:
        item = value.get(key)
        if item is not None and not isinstance(item, (str, int, float, bool)):
            value.pop(key, None)


_PC16_SCOPE_TOKENS = (
    "principal_digest",
    "environment",
    "session_digest",
    "provider",
    "model",
    "account_scope_digest",
)


def _load_pc16_function(module_name: str, function_name: str) -> Any:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    return getattr(module, function_name, None)


def _keyword_only(function: Any, name: str) -> bool:
    try:
        parameter = inspect.signature(function).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind is inspect.Parameter.KEYWORD_ONLY


def _attr(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _raw_proxy_secret(value: str) -> bool:
    """True for a raw proxy key. ``check_api_key`` already hashes ``sk-`` and JWTs."""

    stripped = value.strip()
    lowered = stripped.lower()
    if not stripped or lowered.startswith("bearer ") or stripped.startswith("sk-"):
        return True
    parts = stripped.split(".")
    return len(parts) == 3 and all(len(part) >= 8 for part in parts)


def _hashed_proxy_key(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or _raw_proxy_secret(text):
        return None
    return text


def _authenticated_principal(kwargs: Any, metadata: Any) -> str | None:
    """Hashed proxy key from ``user_api_key_dict`` only.

    ``UserAPIKeyAuth`` stores that hash on ``token``. ``api_key`` counts only
    after the same object has replaced an ``sk-`` or JWT value with the hash.
    ``user_id``, team, alias, email, metadata, and client headers are not a
    principal. A raw key is never digested.
    """

    del metadata
    objects = []
    if isinstance(kwargs, Mapping):
        objects.append(kwargs.get("user_api_key_dict"))
        litellm_params = kwargs.get("litellm_params")
        if isinstance(litellm_params, Mapping):
            objects.append(litellm_params.get("user_api_key_dict"))
    for obj in objects:
        if obj is None:
            continue
        token = _hashed_proxy_key(_attr(obj, "token"))
        if token is not None:
            return token
        api_key = _hashed_proxy_key(_attr(obj, "api_key"))
        if api_key is not None:
            return api_key
        for field in _PC16_PRINCIPAL_FIELDS:
            hashed = _hashed_proxy_key(_attr(obj, field))
            if hashed is not None:
                return hashed
    return None


def _session_text(kwargs: Any, metadata: Any) -> str | None:
    sources = []
    if isinstance(metadata, Mapping):
        sources.append(metadata)
    if isinstance(kwargs, Mapping):
        litellm_params = kwargs.get("litellm_params")
        if isinstance(litellm_params, Mapping):
            nested = litellm_params.get("metadata")
            if isinstance(nested, Mapping):
                sources.append(nested)
            sources.append(litellm_params)
        sources.append(kwargs)
    for source in sources:
        for key in ("canonical_thread_id", "session_id", "litellm_session_id"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _header_maps(kwargs: Any) -> list[Any]:
    if not isinstance(kwargs, Mapping):
        return []
    found = []
    additional = kwargs.get("additional_args")
    if isinstance(additional, Mapping):
        found.append(additional.get("headers"))
    litellm_params = kwargs.get("litellm_params")
    if isinstance(litellm_params, Mapping):
        proxy = litellm_params.get("proxy_server_request")
        if isinstance(proxy, Mapping):
            found.append(proxy.get("headers"))
    payload = kwargs.get("passthrough_logging_payload")
    if isinstance(payload, Mapping):
        found.append(payload.get("request_headers"))
    found.append(kwargs.get("headers"))
    return found


def _header_value_is_one(value: Any) -> bool:
    if type(value) is int:
        return value == 1
    return isinstance(value, str) and value == "1"


def stamp_pc16_server_validation_marker(
    metadata: Any,
    headers: Any,
    request: Any = None,
) -> bool:
    """Remember a verified ingress validation header on this request only.

    Only ``x-aawm-cache-validation`` equal to ``1`` counts. The raw header is
    not stored. The server marker string and the process object are not
    written into the body, so they cannot change its fingerprint. Omitting
    ``request`` stores nothing: a later dict must not see this header.
    """

    if not isinstance(metadata, dict):
        return False
    for key in _CALLER_VALIDATION_KEYS:
        metadata.pop(key, None)
    if not isinstance(headers, Mapping):
        return False
    saw_header = False
    for key, value in headers.items():
        if not isinstance(key, str) or key.lower() != _PC16_VALIDATION_HEADER:
            continue
        saw_header = True
        if not _header_value_is_one(value):
            return False
    if not saw_header:
        return False
    return _set_request_state(request, "_pc16_server_validation", True)


def _accept_server_validation_marker(metadata: dict[str, Any]) -> None:
    """Drop a client-merged marker. Keep one this process stamped from the header."""

    if metadata.get("_pc16_validation_token") is not _PC16_VALIDATION_TOKEN:
        metadata.pop(PC16_SERVER_VALIDATION_MARKER, None)
    metadata.pop("_pc16_validation_token", None)


def _private_validation(metadata: Any, request: Any, kwargs: Any = None) -> bool:
    """Server validation is this call's state or its reduced logging evidence."""

    if isinstance(metadata, dict) and metadata.get("_pc16_validation_token") is _PC16_VALIDATION_TOKEN:
        return True
    if _state_validation(request):
        return True
    reduced = _reduced_context_from_kwargs(kwargs)
    return reduced is not None and reduced.get("validation") is True


def _classification_headers(kwargs: Any, metadata: Any, request: Any = None) -> dict[str, Any] | None:
    server_present = _private_validation(metadata, request, kwargs)
    if isinstance(metadata, dict):
        _accept_server_validation_marker(metadata)
    if not server_present:
        # An echoed header is not this server's validation decision.
        return None
    return {_PC16_VALIDATION_HEADER: "1"}


def _validation_headers(kwargs: Any) -> dict[str, Any] | None:
    for headers in _header_maps(kwargs):
        if not isinstance(headers, Mapping):
            continue
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == _PC16_VALIDATION_HEADER:
                return {_PC16_VALIDATION_HEADER: value}
    return None


def _additional_arg_containers(kwargs: Any) -> list[Mapping[str, Any]]:
    if not isinstance(kwargs, Mapping):
        return []
    containers: list[Mapping[str, Any]] = []
    additional = kwargs.get("additional_args")
    if isinstance(additional, Mapping):
        containers.append(additional)
    for logging_key in ("litellm_logging_obj", "logging_obj"):
        details = getattr(kwargs.get(logging_key), "model_call_details", None)
        if isinstance(details, Mapping):
            nested = details.get("additional_args")
            if isinstance(nested, Mapping):
                containers.append(nested)
    details = kwargs.get("model_call_details")
    if isinstance(details, Mapping):
        nested = details.get("additional_args")
        if isinstance(nested, Mapping):
            containers.append(nested)
    return containers


def _header_pairs(headers: Any) -> list[tuple[Any, Any]]:
    try:
        multi = getattr(headers, "multi_items", None)
        if callable(multi):
            return list(multi())
        if isinstance(headers, Mapping):
            return list(headers.items())
        items = getattr(headers, "items", None)
        if callable(items):
            return list(items())
    except Exception:  # noqa: BLE001 - a bad header map must not replace the body receipt
        return []
    return []


def _bounded_header_text(value: Any) -> str | None:
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > _PC16_SESSION_HEADER_VALUE_BOUND:
        return None
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in text):
        return None
    return text


def _session_header_map(headers: Any) -> dict[str, str] | None:
    """Relevant session headers only. No authorization, cookies, or bodies."""

    if headers is None:
        return None
    found: dict[str, str] = {}
    for key, value in _header_pairs(headers):
        if not isinstance(key, str):
            continue
        name = key.strip().lower()
        if name not in _PC16_SESSION_HEADER_NAMES or name in _PC16_EXCLUDED_HEADER_NAMES:
            continue
        if _SECRET_KEY_RE.search(name):
            continue
        text = _bounded_header_text(value)
        if text is None or name in found:
            continue
        found[name] = text
    if len(found) > _PC16_SESSION_HEADER_COUNT_BOUND:
        kept = sorted(found)[:_PC16_SESSION_HEADER_COUNT_BOUND]
        found = {name: found[name] for name in kept}
    return found or None


def _keyed_session_headers_digest(headers: Any) -> str | None:
    """HMAC digest bound uses for ``session_headers``. Raw values are not returned."""

    selected = _session_header_map(headers)
    if selected is None:
        return None
    bound = _load_pc16_function(
        "litellm.integrations.aawm_session_history.pc16_cache_comparison",
        "bound_pc16_request",
    )
    if bound is None:
        return None
    try:
        bounded = bound({"attempt_id": "session-headers", "session_headers": selected})
    except Exception:  # noqa: BLE001 - header evidence must not replace the body receipt
        return None
    if not isinstance(bounded, dict):
        return None
    digest = bounded.get("session_headers_digest")
    if isinstance(digest, str) and _PC16_SESSION_HEADER_DIGEST_RE.fullmatch(digest):
        return digest
    return None


def _receipt_session_headers_digest(receipt: Any) -> str | None:
    if not isinstance(receipt, Mapping):
        return None
    digest = receipt.get("session_headers_digest")
    if isinstance(digest, str) and _PC16_SESSION_HEADER_DIGEST_RE.fullmatch(digest):
        return digest
    return None


def _receipt_from_posted_body(body: Mapping[str, Any], headers: Any = None) -> dict[str, Any] | None:
    """Digest the posted JSON and egress session headers.

    The logging envelope is not an input or output. Header values are not stored.
    """

    bound = _load_pc16_function(
        "litellm.integrations.aawm_session_history.pc16_cache_comparison",
        "bound_pc16_request",
    )
    if bound is None:
        return None
    messages = _message_parts(body)
    if not messages:
        return None
    bounded = bound(
        {
            "attempt_id": "provider-send",
            "messages": messages,
            "outbound": messages,
            "instructions": body.get("system") if body.get("system") is not None else body.get("instructions"),
            "tools": body.get("tools"),
            "cache_key": _cache_key(body),
            "settings": _selected_settings(body),
            "retention": _retention(body),
        }
    )
    if not isinstance(bounded, dict):
        return None
    fingerprints = bounded.get("message_fingerprint")
    if not isinstance(fingerprints, list) or not fingerprints:
        return None
    receipt: dict[str, Any] = {
        "upstream_sent": True,
        "message_fingerprint": fingerprints,
        "outbound_fingerprint": bounded.get("outbound_fingerprint") or fingerprints,
        "instruction_digest": bounded.get("instruction_digest"),
        "tools_digest": bounded.get("tools_digest"),
        "cache_key_digest": bounded.get("cache_key_digest"),
        "settings_digest": bounded.get("settings_digest"),
        "retention_digest": bounded.get("retention_digest"),
    }
    if bounded.get("fingerprint_exceeded_bound") is True:
        receipt["fingerprint_exceeded_bound"] = True
    session_headers_digest = _keyed_session_headers_digest(headers)
    if session_headers_digest is not None:
        receipt["session_headers_digest"] = session_headers_digest
    return receipt


_pc16_openai_send_logging: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "pc16_openai_send_logging",
    default=None,
)


def bind_pc16_openai_send_logging(logging_obj: Any) -> contextvars.Token[Any]:
    """Bind the logging object for the OpenAI SDK httpx hook on this task."""

    return _pc16_openai_send_logging.set(logging_obj)


def reset_pc16_openai_send_logging(token: contextvars.Token[Any]) -> None:
    _pc16_openai_send_logging.reset(token)


def note_pc16_openai_sdk_request(prepared_request: Any) -> None:
    """Stamp the request the OpenAI SDK httpx client has already built.

    A caller-supplied client that this process did not create has no hook.
    No logging binding means this request is not a chat-completion send.
    """

    logging_obj = _pc16_openai_send_logging.get()
    if logging_obj is None:
        return
    note_pc16_provider_send(logging_obj, prepared_request)


def note_pc16_provider_send(logging_obj: Any, prepared_request: Any) -> None:
    """Record bounded digests of the httpx body and egress session headers.

    Does not read or write ``complete_input_dict``. That envelope stays the
    pre-call payload for capture and tracing. A client marker is not a send.
    Raw header values, authorization, cookies, and message bodies are not stored.
    Failure returns without raising.
    """

    try:
        content = getattr(prepared_request, "content", None)
        if isinstance(content, str):
            raw = content.encode("utf-8")
        elif isinstance(content, bytes):
            raw = content
        else:
            return
        decoded = json.loads(raw)
        if not isinstance(decoded, dict) or not decoded:
            return
        details = getattr(logging_obj, "model_call_details", None)
        if not isinstance(details, dict):
            return
        additional = details.get("additional_args")
        if not isinstance(additional, dict):
            return
        receipt = _receipt_from_posted_body(decoded, getattr(prepared_request, "headers", None))
        if receipt is None:
            return
        receipt["_token"] = _PC16_SEND_TOKEN
        additional[_PC16_PROVIDER_SEND] = receipt
    except Exception:  # noqa: BLE001 - a diagnostic must not break the provider send
        return


def _server_send_receipt(kwargs: Any) -> dict[str, Any] | None:
    """Receipt written by ``note_pc16_provider_send``. Client dicts do not match."""

    for container in _additional_arg_containers(kwargs):
        receipt = container.get(_PC16_PROVIDER_SEND)
        if not isinstance(receipt, Mapping) or receipt.get("_token") is not _PC16_SEND_TOKEN:
            continue
        if receipt.get("upstream_sent") is not True:
            continue
        visible = {key: value for key, value in receipt.items() if key != "_token"}
        return visible
    return None


def _message_parts(body: Any) -> list[Any]:
    if not isinstance(body, Mapping):
        return []
    for key in ("messages", "input", "contents"):
        value = body.get(key)
        if isinstance(value, list):
            present = [item for item in value if item is not None and not (isinstance(item, str) and not item.strip())]
            if present:
                return present
        if key == "input" and isinstance(value, str) and value.strip():
            return [value]
    return []


def _ingress_messages(kwargs: Any) -> list[Any] | None:
    if not isinstance(kwargs, Mapping):
        return None
    messages = kwargs.get("messages")
    if isinstance(messages, list) and messages:
        return list(messages)
    payload = kwargs.get("passthrough_logging_payload")
    if isinstance(payload, Mapping):
        parts = _message_parts(payload.get("request_body"))
        if parts:
            return parts
    return None


def _selected_settings(body: Mapping[str, Any]) -> dict[str, Any] | None:
    settings = {}
    for key in _PC16_SETTINGS_KEYS:
        if key in body and body.get(key) is not None:
            settings[key] = body.get(key)
    return settings or None


def _cache_key(body: Mapping[str, Any]) -> Any:
    if body.get("prompt_cache_key") is not None:
        return body.get("prompt_cache_key")
    extra = body.get("extra_body")
    if isinstance(extra, Mapping) and extra.get("prompt_cache_key") is not None:
        return extra.get("prompt_cache_key")
    return None


def _retention(body: Mapping[str, Any]) -> dict[str, Any] | None:
    kept = {}
    for key in ("store", "retention", "expires_at", "prompt_cache_retention"):
        if key in body:
            kept[key] = body.get(key)
    return kept or None


def _session_headers(kwargs: Any) -> Mapping[str, Any] | None:
    for headers in _header_maps(kwargs):
        if isinstance(headers, Mapping) and headers:
            return headers
    return None


def _session_header_comparison_inputs(receipt: Any, kwargs: Any) -> dict[str, Any]:
    """Outbound field is the prepared-request digest. Ingress is a separate input."""

    inputs: dict[str, Any] = {}
    egress = _receipt_session_headers_digest(receipt)
    if egress is not None:
        inputs["session_headers_digest"] = egress
    ingress = _keyed_session_headers_digest(_session_headers(kwargs))
    if ingress is not None:
        inputs["ingress_session_headers_digest"] = ingress
    return inputs


def _retain_ingress_session_header_digest(bounded: dict[str, Any], inputs: Mapping[str, Any]) -> None:
    """Keep the ingress digest after bounding. Do not copy it onto the outbound field."""

    digest = inputs.get("ingress_session_headers_digest")
    if isinstance(digest, str) and _PC16_SESSION_HEADER_DIGEST_RE.fullmatch(digest):
        bounded["ingress_session_headers_digest"] = digest


def _compaction_requested(metadata: Any, identity: Mapping[str, Any]) -> bool:
    if isinstance(metadata, Mapping):
        for key in ("compaction", "is_compaction", "pc16_compaction", "is_compact_summary"):
            if metadata.get(key) is True:
                return True
    return identity.get("dispatch_kind") == "compaction"


def _server_hashed_principal(user_api_key_dict: Any) -> bool:
    """True for a hash the server stored. An echoed bearer or user id is not one."""

    if user_api_key_dict is None:
        return False
    for name in ("token", "api_key", *_PC16_PRINCIPAL_FIELDS):
        value = _attr(user_api_key_dict, name)
        if isinstance(value, str) and _PC16_SERVER_PRINCIPAL_HASH_RE.fullmatch(value.strip()):
            return True
    return False


def _prompt_cache_auth_unverified(request: Any) -> bool:
    """The permissive-auth flag is not a verified launch."""

    state = getattr(request, "state", None)
    if state is None:
        return False
    return getattr(state, "aawm_prompt_cache_auth_unverified", False) is True


def _server_auto_review_established(request: Any, resolved_alias: Any) -> bool:
    """Auto-review only after the server resolved it or set its session identity."""

    if isinstance(resolved_alias, str) and resolved_alias.strip().casefold() in _PC16_AUTO_REVIEW_ALIASES:
        return True
    try:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
            get_request_codex_auto_review_session_identity,
        )
    except Exception:  # noqa: BLE001 - missing server state is not auto-review
        return False
    try:
        return get_request_codex_auto_review_session_identity(request) is not None
    except Exception:  # noqa: BLE001 - unreadable server state is not auto-review
        return False


def _responses_metadata(body: dict[str, Any], *, create: bool) -> dict[str, Any] | None:
    """Return the logging metadata dict. Do not hide the token on a deepcopy source."""

    value = body.get("litellm_metadata")
    if isinstance(value, dict):
        return value
    if not create:
        alt = body.get("metadata")
        if isinstance(alt, dict):
            return alt
        return None
    metadata: dict[str, Any] = {}
    body["litellm_metadata"] = metadata
    return metadata


def _assign_workload_token(metadata: dict[str, Any], kind: str) -> None:
    """Keep one workload token. A second token must not make memory ambiguous."""

    for key, _token in _PC16_WORKLOAD_TOKENS.values():
        metadata.pop(key, None)
    key, token = _PC16_WORKLOAD_TOKENS[kind]
    metadata[key] = token


def _remember_server_workload(request: Any, kind: str) -> None:
    """Remember the kind on the request. Caller JSON cannot set this attribute."""

    if kind not in {"ordinary", "subagent", "auto_review", "memory"}:
        return
    state = getattr(request, "state", None)
    if state is None:
        return
    if getattr(state, "_pc16_server_workload_kind", None) == "memory" and kind != "memory":
        return
    _set_request_state(request, "_pc16_server_workload_kind", kind)


def _server_workload_kind(metadata: Mapping[str, Any]) -> str | None:
    """Canonical process tokens only. Strings and booleans are not labels."""

    if metadata.get("_pc16_memory_token") is _PC16_MEMORY_TOKEN:
        return "memory"
    for name, (key, token) in _PC16_WORKLOAD_TOKENS.items():
        if metadata.get(key) is token:
            return name
    return None


def _pop_matched_workload_tokens(metadata: dict[str, Any]) -> None:
    """Remove process markers by key. Identity is not required."""

    for key in _PC16_PROCESS_MARKER_KEYS:
        metadata.pop(key, None)


def without_pc16_process_markers(value: Any, _seen: set[int] | None = None) -> Any:
    """Drop process-marker keys. Other keys, including non-strings, stay.

    A dict or list with no marker is returned as itself.
    """

    if _seen is None:
        _seen = set()
    if isinstance(value, dict):
        identity = id(value)
        if identity in _seen:
            return value
        _seen.add(identity)
        rebuilt: dict[Any, Any] = {}
        changed = False
        for key, item in value.items():
            if isinstance(key, str) and key in _PC16_PROCESS_MARKER_KEYS:
                changed = True
                continue
            nested = without_pc16_process_markers(item, _seen)
            if nested is not item:
                changed = True
            rebuilt[key] = nested
        _seen.discard(identity)
        return rebuilt if changed else value
    if isinstance(value, list):
        identity = id(value)
        if identity in _seen:
            return value
        _seen.add(identity)
        rebuilt_list = [without_pc16_process_markers(item, _seen) for item in value]
        changed = any(nested is not item for nested, item in zip(rebuilt_list, value, strict=True))
        _seen.discard(identity)
        return rebuilt_list if changed else value
    if isinstance(value, tuple):
        identity = id(value)
        if identity in _seen:
            return value
        _seen.add(identity)
        rebuilt_tuple = tuple(without_pc16_process_markers(item, _seen) for item in value)
        changed = any(nested is not item for nested, item in zip(rebuilt_tuple, value, strict=True))
        _seen.discard(identity)
        return rebuilt_tuple if changed else value
    return value


def _apply_server_workload_kind(metadata: dict[str, Any], kind: str) -> None:
    if kind == "memory":
        metadata["_pc16_memory_token"] = _PC16_MEMORY_TOKEN
        return
    _assign_workload_token(metadata, kind)


def _strip_copied_process_objects(body: Any) -> None:
    """Drop non-JSON process objects. Do not add keys or copy a workload."""

    if not isinstance(body, dict):
        return
    _strip_live_process_markers(body)
    metadata = body.get("litellm_metadata")
    if isinstance(metadata, dict):
        _strip_live_process_markers(metadata)


def carry_pc16_server_workload(source: Any, destination: Any) -> None:
    """A copied dict does not inherit another request's workload."""

    _strip_copied_process_objects(source)
    _strip_copied_process_objects(destination)


def restamp_pc16_server_workload_body(request: Any, body: Any) -> bool:
    """Strip non-JSON markers. The kind stays on the request, not the body."""

    if not isinstance(body, dict):
        return False
    _strip_copied_process_objects(body)
    return _state_workload_kind(request) is not None


def _subagent_header_established(subagent_header: Any) -> bool:
    """True only for a server-established value a caller actually passed."""

    if not isinstance(subagent_header, str):
        return False
    cleaned = subagent_header.strip()
    if not cleaned or cleaned.casefold() == "memory_consolidation":
        return False
    return True


def _client_subagent_claim(request: Any) -> bool:
    """A client header is ambiguous context, not a child association."""

    headers = getattr(request, "headers", None)
    if not isinstance(headers, Mapping):
        return False
    for key, value in headers.items():
        if not isinstance(key, str) or key.lower() != "x-openai-subagent":
            continue
        return isinstance(value, str) and bool(value.strip())
    return False


def _validation_header_present(headers: Any) -> bool:
    if not isinstance(headers, Mapping):
        return False
    for key in headers:
        if isinstance(key, str) and key.lower() == _PC16_VALIDATION_HEADER:
            return True
    return False


def note_pc16_codex_responses_ingress(
    body: Any,
    *,
    request: Any,
    user_api_key_dict: Any,
    resolved_alias: Any = None,
    server_established: bool = False,
    subagent_header: Any = None,
) -> bool:
    """Stamp one Codex Responses workload the server has already established.

    ``responses_api`` and the OpenAI ``/v1/responses`` passthrough call this.
    Ordinary requires a verified server launch or an evidenced server route,
    and no child, review, or memory ambiguity. A launch is a server-hashed
    principal on a request the server did not mark
    ``aawm_prompt_cache_auth_unverified``. The route is ``server_established``
    from the inventory bind. Originator, user-agent, an echoed bearer,
    ``user_id``, and that unverified flag are not either one. Codex-native
    header checks stay a routing decision and are not read here.
    ``subagent_header`` counts only when this caller passes a value the
    server already established. Stock ingress does not pass it. A client
    ``x-openai-subagent`` header is not that association. With none, the
    request stays unstamped. Quota exemption is not read. The kind is
    stored on the request, not as an object in the body.
    """

    if not isinstance(body, dict):
        return False
    headers = getattr(request, "headers", None)
    unverified = _prompt_cache_auth_unverified(request)
    verified_launch = _server_hashed_principal(user_api_key_dict) and not unverified
    evidenced_route = bool(server_established) and not unverified
    auto_review = (verified_launch or evidenced_route) and _server_auto_review_established(
        request, resolved_alias
    )
    needs_workload = verified_launch or evidenced_route
    if isinstance(headers, Mapping):
        stamp_pc16_server_validation_marker(body, headers, request=request)
    metadata = body.get("litellm_metadata")
    if isinstance(metadata, dict) and isinstance(headers, Mapping):
        stamp_pc16_server_validation_marker(metadata, headers, request=request)
    _strip_copied_process_objects(body)
    if not needs_workload:
        return False
    if _state_workload_kind(request) == "memory":
        kind = "memory"
    elif _subagent_header_established(subagent_header):
        kind = "subagent"
    elif auto_review:
        kind = "auto_review"
    elif _client_subagent_claim(request):
        return False
    else:
        kind = "ordinary"
    _remember_server_workload(request, kind)
    return True


def _launch_workload(metadata: Any) -> str | None:
    """Client ``workload_type`` is not a launch label."""

    del metadata
    return None


def _server_workload_flags(metadata: Any, kwargs: Any = None, request: Any = None) -> dict[str, bool]:
    """Server workload evidence only. Caller flags stay unknown.

    Memory wins alone when this metadata dict still holds the live process
    token. Otherwise the kind is the request passed into this callback, or
    the reduced kind already on its logging kwargs. Bodies, echoed headers,
    and a dict copied into metadata are not a provenance channel. A kwargs
    dict without this call's reduced evidence does not inherit another
    call's kind. The live token is then removed from this metadata dict
    only. Client strings on the request body stay put.
    """

    kind = _server_workload_kind(metadata) if isinstance(metadata, Mapping) else None
    if kind is None:
        kind = _state_workload_kind(request)
    if kind is None:
        reduced = _reduced_context_from_kwargs(kwargs)
        if reduced is not None:
            kind = reduced.get("workload")
    flags = {
        "is_ordinary": False,
        "is_subagent": False,
        "is_auto_review": False,
        "is_memory": False,
        "is_synthetic": False,
    }
    if kind in {"ordinary", "subagent", "auto_review", "memory"}:
        flags[f"is_{kind}"] = True
    if isinstance(metadata, dict):
        _pop_matched_workload_tokens(metadata)
        _strip_live_process_markers(metadata)
    return flags


def _attempt_epoch(value: Any) -> float | None:
    """UTC epoch seconds for one attempt clock.

    Numbers, numeric strings, and datetimes match comparison ``_as_epoch``.
    RFC3339 seal timestamps are converted here so the stored value is a
    number. A non-numeric string that is not a zoned timestamp stays null.
    """

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return _rfc3339_epoch(cleaned)
    timestamp = getattr(value, "timestamp", None)
    if callable(timestamp):
        try:
            return float(timestamp())
        except (TypeError, ValueError, OSError):
            return None
    return None


def _rfc3339_epoch(value: str) -> float | None:
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    try:
        return float(parsed.timestamp())
    except (TypeError, ValueError, OSError):
        return None


def _logging_clock(kwargs: Any, name: str) -> Any:
    if not isinstance(kwargs, Mapping):
        return None
    if kwargs.get(name) is not None:
        return kwargs.get(name)
    camel = "startTime" if name == "start_time" else "endTime" if name == "end_time" else None
    standard = kwargs.get("standard_logging_object")
    if isinstance(standard, Mapping):
        if standard.get(name) is not None:
            return standard.get(name)
        if camel is not None and standard.get(camel) is not None:
            return standard.get(camel)
    return None


def _assign_attempt_clocks(
    identity: dict[str, Any],
    matched_spec: Mapping[str, Any] | None,
    call: Mapping[str, Any],
) -> None:
    """Put this attempt's own clocks on identity before evidence is built."""

    if matched_spec is not None:
        identity["started_at"] = matched_spec.get("started_at")
        identity["completed_at"] = matched_spec.get("completed_at")
        return
    identity["started_at"] = _attempt_epoch(_logging_clock(call, "start_time"))
    identity["completed_at"] = _attempt_epoch(_logging_clock(call, "end_time"))
    if identity.get("terminal_outcome") == "unsent":
        identity["started_at"] = None
        identity["completed_at"] = None


def _comparison_clock(
    identity: Mapping[str, Any],
    kwargs: Any,
    field: str,
    logging_name: str,
) -> float | None:
    """Use the attempt clock already chosen for this identity.

    A missing key falls back to this callback's own logging clock. A present
    null stays null, so a sealed attempt does not borrow the row clock.
    """

    if field in identity:
        return _attempt_epoch(identity.get(field))
    return _attempt_epoch(_logging_clock(kwargs, logging_name))


def _side_channel(metadata: Any, count_metadata: Any) -> bool:
    """True only for an explicit Grok timing marker.

    Zero or missing usage is not a side channel. Count objects are not markers.
    """

    for source in (metadata, count_metadata):
        if not isinstance(source, Mapping):
            continue
        if source.get("grok_side_channel") is True:
            return True
        namespace = source.get("grok_prompt_cache_v1")
        if isinstance(namespace, Mapping) and namespace.get("side_channel") is True:
            return True
    return False


def _scope_ready(attempt: Mapping[str, Any]) -> bool:
    # Account is not required. A missing account is not a scope switch.
    required = tuple(key for key in _PC16_SCOPE_TOKENS if key != "account_scope_digest")
    for key in required:
        value = attempt.get(key)
        if not isinstance(value, str) or not value.strip():
            return False
    return True


def _named_unavailable(build: Any, attempt_id: Any, reason: str) -> dict[str, Any]:
    current = {"attempt_id": attempt_id} if isinstance(attempt_id, str) else {}
    try:
        result = build(
            current=current,
            predecessor=None,
            nearer_rejected_reason=reason,
        )
    except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
        return {"availability": "unavailable", "reason": "diagnostic_failure"}
    if isinstance(result, dict):
        return result
    return {"availability": "unavailable", "reason": "diagnostic_failure"}


def _trusted_account_digest(identity: Mapping[str, Any]) -> str | None:
    """Use the accounting scope only when it is already a server digest.

    A caller hash, a short arbitrary hex string, or a metadata api-key field
    is not an account scope.
    """

    account = identity.get("account_scope")
    if not isinstance(account, Mapping) or account.get("status") != "trustworthy":
        return None
    digest = account.get("scope_digest")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        return None
    return digest


def _dispatch_marks(bounded: dict[str, Any]) -> dict[str, Any]:
    overlap = bounded.pop("_pc16_overlap", False) is True
    first_followup = bounded.pop("_pc16_first_followup", None)
    if not isinstance(first_followup, bool):
        first_followup = None
    relation = bounded.pop("_pc16_session_relation", None)
    if relation not in _PC16_SESSION_RELATIONS:
        relation = "unknown"
    gap = bounded.pop("_pc16_session_gap", None)
    if isinstance(gap, bool) or not isinstance(gap, (int, float)):
        gap = None
    for key in _PC16_REGISTRY_ONLY_KEYS:
        bounded.pop(key, None)
    return {
        "overlap": overlap,
        "first_followup": first_followup,
        "session_relation": relation,
        "session_gap_seconds": gap,
    }


def _stored_bounded_attempt(bounded: dict[str, Any]) -> dict[str, Any] | None:
    """Copy one bounded attempt into durable evidence without registry markers."""

    stored = _strip_secrets(bounded)
    if not isinstance(stored, dict):
        return None
    for key in _PC16_REGISTRY_ONLY_KEYS:
        stored.pop(key, None)
    # No route parses a provider-cache explanation onto this attempt.
    # A caller string, comparison label, or transport status must not survive.
    stored.pop("provider_reported_cause", None)
    return stored


def _shipped_comparison(
    *,
    build: Any,
    bound: Any,
    digest: Any,
    lookup: Any,
    identity: Mapping[str, Any],
    metadata: Any,
    kwargs: Any,
    proxy_response_cache: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    attempt_id = identity.get("attempt_id")
    empty_dispatch: dict[str, Any] = {
        "overlap": False,
        "first_followup": None,
        "session_relation": "unknown",
        "session_gap_seconds": None,
    }
    principal = _authenticated_principal(kwargs, metadata)
    if principal is None or digest is None or bound is None or lookup is None:
        return _named_unavailable(build, attempt_id, "identity_unavailable"), None, empty_dispatch
    receipt = _server_send_receipt(kwargs)
    fingerprints = receipt.get("message_fingerprint") if isinstance(receipt, Mapping) else None
    if not isinstance(fingerprints, list) or not fingerprints:
        return _named_unavailable(build, attempt_id, "final_wire_unavailable"), None, empty_dispatch
    account_digest = _trusted_account_digest(identity)
    ingress = _ingress_messages(kwargs)
    session_header_inputs = _session_header_comparison_inputs(receipt, kwargs)
    parts = {
        "attempt_id": attempt_id if isinstance(attempt_id, str) else None,
        "accepted": identity.get("terminal_outcome") == "completed" and identity.get("dispatch_kind") == "primary",
        "dispatch_kind": identity.get("dispatch_kind"),
        "terminal_outcome": identity.get("terminal_outcome"),
        "provider": identity.get("resolved_provider"),
        "model": identity.get("wire_model"),
        "environment": identity.get("environment"),
        "session": _session_text(kwargs, metadata),
        "principal_digest": digest(principal, scope="principal"),
        "account_scope_digest": account_digest,
        "message_fingerprint": fingerprints,
        "outbound_fingerprint": receipt.get("outbound_fingerprint") or fingerprints,
        "instruction_digest": receipt.get("instruction_digest"),
        "tools_digest": receipt.get("tools_digest"),
        "cache_key_digest": receipt.get("cache_key_digest"),
        "settings_digest": receipt.get("settings_digest"),
        "retention_digest": receipt.get("retention_digest"),
        **session_header_inputs,
        "compaction": _compaction_requested(metadata, identity),
        "started_at": _comparison_clock(identity, kwargs, "started_at", "start_time"),
        "completed_at": _comparison_clock(identity, kwargs, "completed_at", "end_time"),
        "proxy_response_cache": proxy_response_cache is True,
    }
    if ingress is not None:
        parts["ingress"] = ingress
    try:
        bounded = bound(parts)
    except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
        return {"availability": "unavailable", "reason": "diagnostic_failure"}, None, empty_dispatch
    if not isinstance(bounded, dict):
        return {"availability": "unavailable", "reason": "diagnostic_failure"}, None, empty_dispatch
    bounded["final_wire"] = True
    _retain_ingress_session_header_digest(bounded, session_header_inputs)
    # Metadata and a generic exception code are not a provider cache cause.
    bounded.pop("provider_reported_cause", None)
    if not _scope_ready(bounded):
        return _named_unavailable(build, attempt_id, "scope_mismatch"), None, empty_dispatch
    account_digest = bounded.get("account_scope_digest")
    if not isinstance(account_digest, str) or not account_digest.strip():
        # Missing account is not a proven switch, so do not walk predecessors.
        try:
            comparison = build(
                current=bounded,
                predecessor=None,
                nearer_rejected_reason=None,
            )
        except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
            return {"availability": "unavailable", "reason": "diagnostic_failure"}, None, empty_dispatch
        if not isinstance(comparison, dict):
            return {"availability": "unavailable", "reason": "diagnostic_failure"}, None, empty_dispatch
        dispatch = _dispatch_marks(bounded)
        return comparison, _stored_bounded_attempt(bounded), dispatch
    try:
        predecessor, nearer_reason = lookup(bounded)
        comparison = build(
            current=bounded,
            predecessor=predecessor,
            nearer_rejected_reason=nearer_reason,
        )
    except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
        return {"availability": "unavailable", "reason": "diagnostic_failure"}, None, empty_dispatch
    if not isinstance(comparison, dict):
        return {"availability": "unavailable", "reason": "diagnostic_failure"}, None, empty_dispatch
    dispatch = _dispatch_marks(bounded)
    return comparison, _stored_bounded_attempt(bounded), dispatch


def _shipped_classification(
    function: Any,
    *,
    identity: Mapping[str, Any],
    metadata: Any,
    kwargs: Any,
    count_metadata: Any,
    comparison: Mapping[str, Any],
    overlap: bool = False,
    first_followup: bool | None = None,
    dispatch_relation: str | None = None,
    session_gap_seconds: float | None = None,
    request: Any = None,
) -> dict[str, Any]:
    compaction = _compaction_requested(metadata, identity)
    reason = comparison.get("reason")
    flags = _server_workload_flags(metadata, kwargs, request)
    relation = dispatch_relation if dispatch_relation in _PC16_SESSION_RELATIONS else "unknown"
    # missing_baseline is not the same session, and scope_mismatch is not a
    # different session. Phase still uses the derived relation, not the reason.
    scope_changed = relation == "scope_change"
    same_session = relation in {"same_session", "idle_gap"}
    gap_seconds = session_gap_seconds
    if isinstance(gap_seconds, bool) or not isinstance(gap_seconds, (int, float)):
        gap_seconds = (
            comparison.get("gap_seconds")
            if isinstance(comparison.get("gap_seconds"), (int, float))
            and not isinstance(comparison.get("gap_seconds"), bool)
            else None
        )
    try:
        result = function(
            headers=_classification_headers(kwargs, metadata, request),
            launch_workload=_launch_workload(metadata),
            is_ordinary=flags["is_ordinary"],
            is_subagent=flags["is_subagent"],
            is_auto_review=flags["is_auto_review"],
            is_memory=flags["is_memory"],
            is_synthetic=flags["is_synthetic"],
            is_side_channel=_side_channel(metadata, count_metadata),
            is_compaction=compaction,
            prior_was_compaction=reason == "compaction_boundary" and not compaction,
            has_predecessor=isinstance(comparison.get("predecessor_attempt_id"), str),
            append_only=(comparison.get("append_only") if comparison.get("availability") == "available" else None),
            first_followup=first_followup if isinstance(first_followup, bool) else None,
            gap_seconds=gap_seconds,
            overlap=overlap is True,
            scope_changed=scope_changed,
            same_session=same_session,
            session_relation=relation,
            logical_request_id=_clean_text(identity.get("logical_call_id")),
            attempt_id=_clean_text(identity.get("attempt_id")),
            terminal_outcome=_clean_text(identity.get("terminal_outcome")),
            dispatch_kind=_clean_text(identity.get("dispatch_kind")),
            upstream_provider=_clean_text(identity.get("resolved_provider")),
            model=_clean_text(identity.get("wire_model")),
            alias=_clean_text(identity.get("alias")),
        )
    except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
        return {"workload": "unknown"}
    if isinstance(result, dict):
        # An empty registry after restart or eviction is not a new session.
        # Leave phase unset so the report SQL can still tell the session's
        # first durable row from a missing predecessor.
        if (
            relation == "unknown"
            and not isinstance(comparison.get("predecessor_attempt_id"), str)
            and result.get("timing_only_side_channel") is not True
            and result.get("phase") in {"cold", "unknown"}
        ):
            result = {**result, "phase": None}
        return result
    return {"workload": "unknown"}


def _ordinal_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int) and value >= 1:
        return value
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        if parsed >= 1:
            return parsed
    return default


def _cancelled_dispatch(value: Any) -> bool:
    if isinstance(value, str):
        return "cancel" in value.lower()
    if value is None:
        return False
    return "cancel" in type(value).__name__.lower()


def _map_sealed_outcome(outcome: Any) -> str | None:
    # These calls never reached the provider. They stay unsent, not a send.
    if outcome in {"synthetic", "pre_send_aborted"}:
        return "unsent"
    if outcome in {"dispatch_exception", "error"}:
        return "failed"
    if outcome == "disconnected":
        return "cancelled"
    if isinstance(outcome, str) and outcome in _TERMINAL_OUTCOMES:
        return outcome
    return "failed"


def _sealed_attempt_times(entry: Mapping[str, Any], outcome: str) -> tuple[float | None, float | None]:
    """Dispatch and completion epochs from this seal only.

    ``followup_started_at_utc`` is not the dispatch start. An unsent attempt
    has neither clock. A missing seal field stays null.
    """

    if outcome == "unsent":
        return None, None
    return (
        _attempt_epoch(entry.get("dispatched_at_utc")),
        _attempt_epoch(entry.get("native_terminal_observed_at_utc")),
    )


def _sealed_component(field: Any) -> Any:
    """One ``to_attempt_fields`` usage component. Absent stays absent."""

    if not isinstance(field, Mapping):
        return None
    state = field.get("state")
    if state in {None, "absent"}:
        return None
    if state == "invalid":
        return "invalid"
    if state == "reported":
        value = field.get("value")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return "invalid"
        return value
    return None


def _sealed_native_usage(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Native tokens from a sealed attempt. Labels and account hashes are not copied."""

    input_value = _sealed_component(entry.get("input_tokens"))
    cached_value = _sealed_component(entry.get("cached_tokens"))
    if input_value is None and cached_value is None:
        return None
    usage: dict[str, Any] = {}
    if input_value is not None:
        usage["input_tokens"] = input_value
    if cached_value is not None:
        # OpenAI Responses input already includes cached tokens. Presence makes
        # a reported zero explicit and an invalid counter invalid.
        usage["input_tokens_details"] = {
            "cached_tokens": cached_value,
            "cached_tokens_field_present": True,
        }
    return usage


def _sealed_attempt_id(
    *,
    explicit: str | None,
    call_id: str | None,
    logical: str | None,
    primary_call_id: str | None,
    kind: str,
    ordinal: int,
) -> str | None:
    """Same id the callback uses. Do not mint ``call:primary:1`` beside ``call``.

    The primary dispatch uses its litellm call id. A retry or fallback keeps
    a distinct id: its own call id when that id is not the primary's, otherwise
    ``logical:kind:ordinal``.
    """

    if explicit is not None:
        return explicit
    if ordinal == 1 and call_id and kind in {"primary", "reservation"}:
        return call_id
    owns_call = call_id is not None and call_id != primary_call_id and (logical is None or call_id != logical)
    if owns_call and kind in {"retry", "fallback"}:
        return call_id
    base = logical or call_id
    if base is None:
        return None
    return f"{base}:{kind}:{ordinal}"


def _codex_attempt_specs(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ordinal and dispatch kind from sealed ``codex_prompt_cache_v1`` attempts."""
    namespace = metadata.get("codex_prompt_cache_v1")
    if not isinstance(namespace, Mapping):
        return []
    attempts = namespace.get("attempts")
    if not isinstance(attempts, Mapping):
        return []
    logical = _clean_text(namespace.get("logical_request_id"))
    primary_call_id = None
    for entry in attempts.values():
        if isinstance(entry, Mapping) and _ordinal_int(entry.get("ordinal"), 0) == 1:
            primary_call_id = _clean_text(entry.get("litellm_call_id"))
            break
    specs: list[dict[str, Any]] = []
    for key, entry in attempts.items():
        if not isinstance(entry, Mapping):
            continue
        # Caller JSON cannot carry this process token. Unsigned bodies are ignored.
        if entry.get("_pc16_attempt_token") is not _PC16_ATTEMPT_TOKEN:
            continue
        ordinal = _ordinal_int(entry.get("ordinal", key), 0)
        if ordinal < 1:
            continue
        # Kind and id come from the seal shape. Caller attempt_id and
        # dispatch_kind on the same dict must not rename the attempt.
        if entry.get("retry_parent") or entry.get("parent"):
            kind = "retry"
        elif ordinal == 1:
            kind = "primary"
        else:
            kind = "retry"
        outcome = _map_sealed_outcome(entry.get("terminal_outcome"))
        if outcome is None:
            continue
        if outcome == "unsent":
            kind = "reservation"
        call_id = _clean_text(entry.get("litellm_call_id"))
        started_at, completed_at = _sealed_attempt_times(entry, outcome)
        specs.append(
            {
                "attempt_ordinal": ordinal,
                "dispatch_kind": kind,
                "terminal_outcome": outcome,
                "started_at": started_at,
                "completed_at": completed_at,
                "attempt_id": _sealed_attempt_id(
                    explicit=None,
                    call_id=call_id,
                    logical=logical,
                    primary_call_id=primary_call_id,
                    kind=kind,
                    ordinal=ordinal,
                ),
                "litellm_call_id": call_id,
                "wire_model": entry.get("model"),
                "native_usage": _sealed_native_usage(entry),
                "server_sealed": True,
                "sort": ordinal,
            }
        )
    specs.sort(key=lambda item: item["sort"])
    return specs


def mark_pc16_server_sealed_attempt(entry: Any) -> None:
    """Mark an attempt this process sealed. Caller JSON cannot copy the token."""

    if isinstance(entry, dict):
        entry["_pc16_attempt_token"] = _PC16_ATTEMPT_TOKEN


def server_sealed_attempts_are_unsent(attempts: Any) -> bool:
    """True only when every server-sealed attempt is unsent. Unsigned bodies are not."""

    if not isinstance(attempts, Mapping) or not attempts:
        return False
    marks: list[bool] = []
    for entry in attempts.values():
        if not isinstance(entry, Mapping) or entry.get("_pc16_attempt_token") is not _PC16_ATTEMPT_TOKEN:
            continue
        outcome = entry.get("terminal_outcome") or entry.get("state")
        marks.append(outcome in {"pre_send_aborted", "unsent", "synthetic", "reserved_not_dispatched"})
    return bool(marks) and all(marks)


def server_sealed_attempts_have_native_usage(attempts: Any) -> bool:
    """True when a server-sealed attempt carries provider token counts."""

    if not isinstance(attempts, Mapping):
        return False
    for entry in attempts.values():
        if not isinstance(entry, Mapping) or entry.get("_pc16_attempt_token") is not _PC16_ATTEMPT_TOKEN:
            continue
        if _sealed_native_usage(entry) is not None:
            return True
    return False


def _nested_attempt_mappings(item: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    found = [item]
    for key in ("metadata", "litellm_metadata"):
        nested = item.get(key)
        if isinstance(nested, Mapping):
            found.append(nested)
    return found


def _invocation_history_kind(item: Mapping[str, Any], ordinal: int, original_model: Any) -> str:
    """Kind from ordered history. A later model is a fallback, not a restarted primary."""

    if item.get("model") != original_model:
        return "fallback"
    if ordinal == 1:
        return "primary"
    return "retry"


def _provider_shaped_usage(item: Mapping[str, Any]) -> dict[str, Any] | None:
    candidates: list[Any] = []
    if isinstance(item.get("usage"), Mapping):
        candidates.append(item.get("usage"))
    for key in ("response", "model_response"):
        nested = item.get(key)
        if isinstance(nested, Mapping) and isinstance(nested.get("usage"), Mapping):
            candidates.append(nested.get("usage"))
    for usage in candidates:
        if isinstance(usage, Mapping) and any(
            name in usage for name in ("prompt_tokens", "input_tokens", "completion_tokens", "output_tokens")
        ):
            return dict(usage)
    return None


def _previous_call_id(item: Mapping[str, Any]) -> str | None:
    for source in _nested_attempt_mappings(item):
        call_id = _clean_text(source.get("litellm_call_id"))
        if call_id is not None:
            return call_id
    return None


def _router_previous_entries(metadata: Mapping[str, Any], kwargs: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """This invocation's failed sends. The shared previous_models list is not history."""

    secret = _router_invocation_secret(metadata, kwargs)
    if secret is None:
        return []
    for source in _retry_metadata_sources(metadata, kwargs):
        if _invocation_secret(source) != secret:
            continue
        invocation = source.get(_ROUTER_INVOCATION_RETRIES_KEY)
        if not isinstance(invocation, list):
            continue
        return [
            item
            for item in invocation
            if isinstance(item, Mapping) and item.get(_ROUTER_INVOCATION_SECRET_KEY) == secret
        ]
    return []


def _previous_model_specs(metadata: Mapping[str, Any], kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
    previous = _router_previous_entries(metadata, kwargs)
    if not previous:
        return []
    current_call = _clean_text(kwargs.get("litellm_call_id"))
    logical = (
        _clean_text(metadata.get("logical_call_id"))
        or _clean_text(metadata.get("aawm_logical_call_id"))
        or current_call
        or "attempt"
    )
    # attempted_retries restarts on the next model. Position in this list does not.
    original_model = previous[0].get("model")
    specs: list[dict[str, Any]] = []
    for ordinal, item in enumerate(previous, start=1):
        if not isinstance(item, Mapping):
            continue
        call_id = _previous_call_id(item)
        native_usage = _provider_shaped_usage(item)
        # Caller is_fallback and fallback_model_group do not reclassify a send.
        kind = _invocation_history_kind(item, ordinal, original_model)
        outcome = (
            "cancelled"
            if _cancelled_dispatch(item.get("exception_type")) or _cancelled_dispatch(item.get("exception_string"))
            else "failed"
        )
        if kind == "primary" and call_id is not None:
            attempt_id = call_id
        else:
            attempt_id = f"{logical}:{kind}:{ordinal}"
        specs.append(
            {
                "attempt_ordinal": ordinal,
                "dispatch_kind": kind,
                "terminal_outcome": outcome,
                "attempt_id": attempt_id,
                "litellm_call_id": call_id,
                "wire_model": item.get("model"),
                "resolved_provider": item.get("custom_llm_provider"),
                "native_usage": native_usage,
                "started_at": None,
                "completed_at": None,
                "sort": ordinal,
            }
        )
    specs.sort(key=lambda item: item["sort"])
    return specs


def _prior_dispatches(metadata: Mapping[str, Any], kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Sealed attempts stay authoritative. Invocation history is used only when nothing was sealed."""

    sealed = _codex_attempt_specs(metadata)
    if sealed:
        return sealed
    # Caller previous_models never reach here. The invocation list is this call's failures.
    return _previous_model_specs(metadata, kwargs)


def _sealed_same_call_success(
    specs: list[dict[str, Any]],
    current_call: str,
) -> dict[str, Any] | None:
    """Sealed successful retry for this call. Ordinal 2 wins when it is present."""

    found: list[dict[str, Any]] = []
    for spec in specs:
        if _clean_text(spec.get("litellm_call_id")) != current_call:
            continue
        if spec.get("dispatch_kind") != "retry":
            continue
        if spec.get("terminal_outcome") not in {"completed", "incomplete"}:
            continue
        ordinal = spec.get("attempt_ordinal")
        if isinstance(ordinal, int) and ordinal >= 2:
            found.append(spec)
    for spec in found:
        if spec.get("attempt_ordinal") == 2:
            return spec
    return found[0] if found else None


_SAME_CALL_SEALED_OUTCOMES = frozenset({"failed", "cancelled", "incomplete", "unsent"})


def _with_sealed_target(
    identity: Mapping[str, Any],
    spec: Mapping[str, Any],
    logical: str,
) -> dict[str, Any]:
    """Copy one sealed attempt's kind, ordinal, id, and outcome onto the callback."""

    updated = dict(identity)
    updated["logical_call_id"] = logical
    kind = spec.get("dispatch_kind")
    if kind in _DISPATCH_KINDS:
        updated["dispatch_kind"] = kind
    ordinal = spec.get("attempt_ordinal")
    if isinstance(ordinal, int):
        updated["attempt_ordinal"] = ordinal
    if spec.get("attempt_id"):
        updated["attempt_id"] = spec.get("attempt_id")
    outcome = spec.get("terminal_outcome")
    if isinstance(outcome, str) and outcome in _TERMINAL_OUTCOMES:
        updated["terminal_outcome"] = outcome
    return updated


def _same_call_specs(
    specs: list[dict[str, Any]],
    current_call: str,
    outcomes: frozenset[str],
) -> list[dict[str, Any]]:
    return [
        spec
        for spec in specs
        if _clean_text(spec.get("litellm_call_id")) == current_call and spec.get("terminal_outcome") in outcomes
    ]


def _match_same_call_sealed(
    identity: Mapping[str, Any],
    specs: list[dict[str, Any]],
    current_call: str,
) -> dict[str, Any] | None:
    """The sealed failed, cancelled, incomplete, or unsent attempt this callback is."""

    candidates = _same_call_specs(specs, current_call, _SAME_CALL_SEALED_OUTCOMES)
    if not candidates:
        return None
    attempt_id = _clean_text(identity.get("attempt_id"))
    if attempt_id is not None:
        for spec in candidates:
            if _clean_text(spec.get("attempt_id")) == attempt_id:
                return spec
    ordinal = identity.get("attempt_ordinal")
    if isinstance(ordinal, int):
        for spec in candidates:
            if spec.get("attempt_ordinal") == ordinal:
                return spec
    if len(candidates) == 1:
        return candidates[0]
    return None


def _unambiguous_sealed_primary_observation(
    identity: Mapping[str, Any],
    specs: list[dict[str, Any]],
    current_call: str,
) -> dict[str, Any] | None:
    """The one server-sealed primary a failed callback observes under a different row id.

    Failure publication keeps the sealed primary's call id while the logging
    callback can carry a different row id. Only a process-sealed primary with
    the same model, and no other primary candidate, can be the same dispatch.
    Caller session labels and invocation-history retries are never enough.
    """

    if current_call is None or identity.get("dispatch_kind") != "primary" or identity.get("attempt_ordinal") != 1:
        return None
    if identity.get("terminal_outcome") != "failed":
        return None
    candidates = [
        spec
        for spec in specs
        if spec.get("server_sealed") is True
        and spec.get("dispatch_kind") == "primary"
        and spec.get("attempt_ordinal") == 1
        and spec.get("terminal_outcome") == "failed"
        and spec.get("litellm_call_id") != current_call
        and _clean_text(spec.get("wire_model")) is not None
        and _clean_text(spec.get("wire_model")) == _clean_text(identity.get("wire_model"))
    ]
    return candidates[0] if len(candidates) == 1 else None


def _mint_retry_ordinal(
    identity: Mapping[str, Any],
    specs: list[dict[str, Any]],
    logical: str,
) -> dict[str, Any]:
    """A later dispatch. Primary usage is not required for the new ordinal to exist."""

    taken = {_clean_text(spec.get("attempt_id")) for spec in specs}
    taken.discard(None)
    updated = dict(identity)
    updated["logical_call_id"] = logical
    if updated.get("attempt_id") not in taken and updated.get("dispatch_kind") == "retry":
        return updated
    ordinals = [spec.get("attempt_ordinal") for spec in specs if isinstance(spec.get("attempt_ordinal"), int)]
    ordinal = max(ordinals) + 1 if ordinals else 2
    while f"{logical}:retry:{ordinal}" in taken:
        ordinal += 1
    updated["dispatch_kind"] = "retry"
    updated["attempt_ordinal"] = ordinal
    updated["attempt_id"] = f"{logical}:retry:{ordinal}"
    return updated


def _retarget_same_call_retry(
    identity: dict[str, Any],
    specs: list[dict[str, Any]],
    call: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind this callback to the sealed attempt before inventing another send."""

    current_call = _clean_text(call.get("litellm_call_id"))
    if current_call is None:
        return identity
    logical = _clean_text(identity.get("logical_call_id")) or current_call
    if identity.get("terminal_outcome") in {"completed", "incomplete"}:
        sealed_success = _sealed_same_call_success(specs, current_call)
        if sealed_success is not None:
            return _with_sealed_target(identity, sealed_success, logical)
    taken = {_clean_text(spec.get("attempt_id")) for spec in specs}
    taken.discard(None)
    if identity.get("dispatch_kind") == "retry" and _clean_text(identity.get("attempt_id")) not in taken:
        updated = dict(identity)
        updated["logical_call_id"] = logical
        return updated
    # A failed, cancelled, or incomplete seal is this dispatch. Do not mint max+1.
    if identity.get("terminal_outcome") != "completed":
        matched = _match_same_call_sealed(identity, specs, current_call)
        if matched is not None:
            return _with_sealed_target(identity, matched, logical)
        if identity.get("terminal_outcome") == "failed":
            observed_primary = _unambiguous_sealed_primary_observation(identity, specs, current_call)
            if observed_primary is not None:
                return _with_sealed_target(identity, observed_primary, logical)
    prior_failures = _same_call_specs(specs, current_call, frozenset({"failed", "cancelled"}))
    if identity.get("terminal_outcome") == "completed" and prior_failures:
        # The router already classified this send as the fallback. Do not rename it to a retry.
        if identity.get("dispatch_kind") == "fallback":
            return identity
        return _mint_retry_ordinal(identity, specs, logical)
    return identity


def _cache_read_state(usage: Any) -> str | None:
    if usage is None:
        return None
    state = _cached_read(usage, None).get("state")
    return state if isinstance(state, str) else None


def _trusted_callback_read(usage: Any) -> bool:
    """A measured or invalid callback read. Missing and unknown are not."""

    return _cache_read_state(usage) in {"positive", "explicit_zero", "invalid"}


def _sealed_read_details(native_usage: Any) -> dict[str, Any] | None:
    """Reported cached-token details from this matched seal only."""

    if not isinstance(native_usage, Mapping):
        return None
    read = _cached_read(native_usage, None)
    if read.get("state") not in {"positive", "explicit_zero"}:
        return None
    for key in _OPENAI_DETAIL_KEYS:
        details = native_usage.get(key)
        if not isinstance(details, Mapping):
            continue
        if details.get("cached_tokens_field_present") is not True:
            continue
        count = _exact_int(details.get("cached_tokens", details.get("cachedTokens")))
        if count is None or count < 0:
            continue
        return dict(details)
    return None


def _usage_snapshot(usage: Any) -> dict[str, Any]:
    """A private mapping. Nothing is written back onto ``usage``."""

    if isinstance(usage, Mapping):
        return dict(usage)
    model_dump = getattr(usage, "model_dump", None)
    if not callable(model_dump):
        return {}
    try:
        dumped = model_dump(exclude_none=True)
    except TypeError:
        dumped = model_dump()
    return dict(dumped) if isinstance(dumped, dict) else {}


def _private_pc16_usage(usage: Any, details: Mapping[str, Any]) -> dict[str, Any]:
    """Count view for this seal. The caller's usage instance stays as it was.

    A missing stamp or a reconstructed zero is not a measured read. Those
    signals stay on the caller and are omitted here so they cannot hide a
    sealed zero or disagree with a sealed positive count. Inputs and writes
    stay.
    """

    private = _usage_snapshot(usage)
    for key in (
        *_OPENAI_DETAIL_KEYS,
        *_ANTHROPIC_READ_KEYS,
        *_GEMINI_READ_KEYS,
        "cached_tokens",
        "cachedTokens",
        "cached_tokens_state",
    ):
        private.pop(key, None)
    private["input_tokens_details"] = dict(details)
    return private


def _add_matched_native_read(usage: Any, native_usage: Any) -> Any:
    """Return a private count view when this seal has the only trusted read.

    A missing partial callback and an unknown unstamped 0 are not trusted
    reads. A sealed 0 or a sealed positive count fills that gap. A trusted
    positive, explicit zero, or invalid callback read stays. No read on the
    matched seal leaves the callback unchanged. The original usage object is
    not given cached tokens or token-detail fields.
    """

    if usage is None or _trusted_callback_read(usage):
        return usage
    details = _sealed_read_details(native_usage)
    if details is None:
        return usage
    return _private_pc16_usage(usage, details)


def _usage_for_matched_seal(
    identity: dict[str, Any],
    matched_spec: Mapping[str, Any] | None,
    usage: Any,
) -> Any:
    """Keep the sealed outcome and native counts for this same dispatch."""

    if not isinstance(matched_spec, Mapping):
        return usage
    outcome = matched_spec.get("terminal_outcome")
    if outcome == "unsent":
        identity["terminal_outcome"] = "unsent"
        identity["dispatch_kind"] = "reservation"
    elif outcome in {"failed", "cancelled", "incomplete"}:
        identity["terminal_outcome"] = outcome
        kind = matched_spec.get("dispatch_kind")
        if kind in _DISPATCH_KINDS:
            identity["dispatch_kind"] = kind
    elif outcome == "completed":
        return _add_matched_native_read(usage, matched_spec.get("native_usage"))
    else:
        return usage
    sealed_usage = matched_spec.get("native_usage")
    if sealed_usage is not None:
        return sealed_usage
    return usage


def _attempt_snapshot(evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in evidence.items() if key not in {"attempts", "conflicts"}}


def _same_sealed_dispatch(
    spec: Mapping[str, Any],
    identity: Mapping[str, Any],
    call: Mapping[str, Any],
) -> bool:
    """A sealed attempt and this callback are one dispatch."""

    spec_attempt = _clean_text(spec.get("attempt_id"))
    current_attempt = _clean_text(identity.get("attempt_id"))
    if spec_attempt is not None and current_attempt is not None and spec_attempt == current_attempt:
        return True
    spec_call = _clean_text(spec.get("litellm_call_id"))
    current_call = _clean_text(call.get("litellm_call_id"))
    if spec_call is None or current_call is None or spec_call != current_call:
        return False
    return spec.get("attempt_ordinal") == identity.get("attempt_ordinal")


def _matched_sealed_spec(
    specs: list[dict[str, Any]],
    identity: Mapping[str, Any],
    call: Mapping[str, Any],
) -> dict[str, Any] | None:
    for spec in specs:
        if _same_sealed_dispatch(spec, identity, call):
            return spec
    return None


def _evidence_for_spec(
    spec: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any],
    kwargs: Mapping[str, Any],
    resolved_provider: Any,
    wire_model: Any,
    inbound_alias: Any,
    route: Any,
    endpoint: Any,
    environment: Any,
    deployed_revision: Any,
) -> dict[str, Any] | None:
    prior_meta = dict(metadata)
    prior_meta["dispatch_kind"] = spec.get("dispatch_kind")
    prior_meta["pc16_dispatch_kind"] = spec.get("dispatch_kind")
    prior_meta["attempt_ordinal"] = spec.get("attempt_ordinal")
    prior_meta["terminal_outcome"] = spec.get("terminal_outcome")
    prior_meta["pc16_terminal_outcome"] = spec.get("terminal_outcome")
    prior_meta.pop("attempted_retries", None)
    prior_meta.pop("is_fallback", None)
    prior_meta.pop("fallback", None)
    if spec.get("attempt_id"):
        prior_meta["attempt_id"] = spec.get("attempt_id")
    else:
        prior_meta.pop("attempt_id", None)
    identity = build_pc16_attempt_identity(
        metadata=prior_meta,
        kwargs=kwargs,
        resolved_provider=spec.get("resolved_provider") or resolved_provider,
        wire_model=spec.get("wire_model") or wire_model,
        route=route,
        endpoint=endpoint,
        environment=environment,
        deployed_revision=deployed_revision,
        inbound_alias=inbound_alias,
    )
    # The sealed outcome wins even when kwargs still carry the final exception.
    identity["terminal_outcome"] = spec.get("terminal_outcome")
    identity["dispatch_kind"] = spec.get("dispatch_kind")
    identity["attempt_ordinal"] = spec.get("attempt_ordinal")
    if spec.get("attempt_id"):
        identity["attempt_id"] = spec.get("attempt_id")
    identity["started_at"] = spec.get("started_at")
    identity["completed_at"] = spec.get("completed_at")
    # Sealed native tokens only. Do not replace them with a missing usage.
    return build_pc16_attempt_evidence(
        identity=identity,
        usage=spec.get("native_usage"),
        metadata=prior_meta,
    )


def _explicit_unsent_override(
    metadata: Mapping[str, Any],
    call: Mapping[str, Any],
    matched_spec: Mapping[str, Any] | None,
) -> bool:
    """Flags that stay unsent even when a callback still carries token counts."""

    if isinstance(matched_spec, Mapping) and matched_spec.get("terminal_outcome") == "unsent":
        return True
    # Caller dispatch_state is not an unsent seal. A used upstream error stays failed.
    for key in ("exception", "original_exception"):
        if _provider_call_attempted(call.get(key)) is False:
            return True
    namespace = metadata.get("codex_prompt_cache_v1")
    attempts = namespace.get("attempts") if isinstance(namespace, Mapping) else None
    return server_sealed_attempts_are_unsent(attempts)


def _relabel_billed_pre_send_as_failed(
    identity: dict[str, Any],
    metadata: Mapping[str, Any],
    call: Mapping[str, Any],
    matched_spec: Mapping[str, Any] | None,
    usage: Any,
) -> None:
    """A row that keeps provider usage is a failed send, not an unsent preflight.

    The exact message may sit on ``exception`` while the tokens sit on the
    response. An explicit preflight flag or an unsent seal wins. Caller
    dispatch_state does not.
    """

    if identity.get("terminal_outcome") != "unsent":
        return
    if _explicit_unsent_override(metadata, call, matched_spec):
        return
    if not _value_has_native_usage({"usage": usage}):
        return
    identity["terminal_outcome"] = "failed"


def _discard_caller_pc16_metadata(metadata: dict[str, Any]) -> None:
    """Drop caller evidence before the server diagnostic is computed."""

    for key in _CALLER_PC16_METADATA_KEYS:
        metadata.pop(key, None)


def _server_diagnostic_failure() -> dict[str, Any]:
    return {
        "schema_version": PC16_CACHE_EVIDENCE_SCHEMA_VERSION,
        "comparison": {"availability": "unavailable", "reason": "diagnostic_failure"},
        "classification": {"workload": "unknown"},
    }


def attach_pc16_generation_evidence(
    *,
    metadata: Any,
    kwargs: Mapping[str, Any] | None = None,
    usage: Any = None,
    resolved_provider: Any = None,
    wire_model: Any = None,
    inbound_alias: Any = None,
    call_type: Any = None,
    environment: Any = None,
    deployed_revision: Any = None,
    request: Any = None,
) -> dict[str, Any] | None:
    """Attach evidence for one generation attempt. Diagnostic failures stay local.

    ``request`` is the server context for this invocation. It is not written
    into metadata. Omitting it reads reduced evidence already on ``kwargs``.
    A kwargs dict without that evidence does not reuse an earlier call's label.
    """
    if not isinstance(metadata, dict):
        return None
    _discard_caller_pc16_metadata(metadata)
    _accept_server_validation_marker(metadata)
    call = kwargs if isinstance(kwargs, Mapping) else {}
    try:
        route = metadata.get("passthrough_route_family") or metadata.get("route_family")
        endpoint = metadata.get("user_api_key_request_route") or call_type
        identity = build_pc16_attempt_identity(
            metadata=metadata,
            kwargs=call,
            resolved_provider=resolved_provider,
            wire_model=wire_model,
            route=route,
            endpoint=endpoint,
            environment=environment,
            deployed_revision=deployed_revision,
            inbound_alias=inbound_alias,
        )
        sealed_specs = _prior_dispatches(metadata, call)
        identity = _retarget_same_call_retry(identity, sealed_specs, call)
        matched_spec = _matched_sealed_spec(sealed_specs, identity, call)
        usage = _usage_for_matched_seal(identity, matched_spec, usage)
        _relabel_billed_pre_send_as_failed(identity, metadata, call, matched_spec, usage)
        _assign_attempt_clocks(identity, matched_spec, call)
        if usage is None and isinstance(matched_spec, Mapping) and matched_spec.get("native_usage"):
            usage = matched_spec.get("native_usage")
        count_metadata = _count_metadata_for_side_channel(
            metadata,
            resolved_provider=resolved_provider,
            resolved_model=wire_model,
            usage=usage,
        )
        scope = identity.get("account_scope")
        extension_context = {
            **identity,
            "route": _clean_text(route),
            "scope_digest": scope.get("scope_digest") if isinstance(scope, Mapping) else None,
        }
        evidence = attach_pc16_cache_evidence(
            metadata,
            identity=identity,
            usage=usage,
            count_metadata=count_metadata,
            proxy_response_cache=_proxy_response_cache(call, metadata),
            comparison_context=extension_context,
            classification_context=extension_context,
            request_kwargs=call,
            server_request=request,
        )
        if not isinstance(evidence, dict):
            return evidence
        attempts: dict[str, Any] = {}
        for spec in sealed_specs:
            if _same_sealed_dispatch(spec, identity, call):
                # The sealed row and this callback are one dispatch.
                continue
            prior = _evidence_for_spec(
                spec,
                metadata=metadata,
                kwargs=call,
                resolved_provider=resolved_provider,
                wire_model=wire_model,
                inbound_alias=inbound_alias,
                route=route,
                endpoint=endpoint,
                environment=environment,
                deployed_revision=deployed_revision,
            )
            if not isinstance(prior, dict):
                continue
            prior_id = _clean_text(prior.get("attempt_id"))
            if prior_id is None:
                continue
            attempts[prior_id] = _attempt_snapshot(prior)
        current_id = _clean_text(evidence.get("attempt_id")) or "attempt"
        sealed = attempts.get(current_id)
        if isinstance(sealed, dict) and sealed.get("terminal_outcome") in {"failed", "cancelled"}:
            if evidence.get("terminal_outcome") not in {"failed", "cancelled"}:
                # A later partial or success observation must not replace the
                # sealed failed or cancelled dispatch.
                evidence.clear()
                evidence.update(sealed)
        else:
            attempts[current_id] = _attempt_snapshot(evidence)
        if attempts:
            evidence["attempts"] = attempts
        return evidence
    except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
        _discard_caller_pc16_metadata(metadata)
        diagnostic = _server_diagnostic_failure()
        metadata[PC16_CACHE_EVIDENCE_KEY] = diagnostic
        return diagnostic


def attach_pc16_cache_evidence(
    metadata: Any,
    *,
    identity: dict,
    usage: Any,
    count_metadata: Any = None,
    proxy_response_cache: bool = False,
    comparison_context: Any = None,
    classification_context: Any = None,
    request_kwargs: Any = None,
    server_request: Any = None,
) -> dict[str, Any] | None:
    """Attach evidence onto session-history metadata. Never raises.

    The current attempt is not registered here. Predecessor advance happens
    only in ``record_pc16_durable_acceptance`` after a durable write.
    """
    if not isinstance(metadata, dict):
        return None
    _discard_caller_pc16_metadata(metadata)
    try:
        safe_identity = identity if isinstance(identity, Mapping) else {}
        comparison_module = "litellm.integrations.aawm_session_history.pc16_cache_comparison"
        classification_module = "litellm.integrations.aawm_session_history.pc16_cache_classification"
        build_comparison = _load_pc16_function(comparison_module, "build_pc16_comparison")
        build_classification = _load_pc16_function(classification_module, "build_pc16_classification")
        bounded = None
        dispatch: dict[str, Any] = {
            "overlap": False,
            "first_followup": None,
            "session_relation": "unknown",
            "session_gap_seconds": None,
        }
        failure = {"availability": "unavailable", "reason": "diagnostic_failure"}
        if _keyword_only(build_comparison, "current"):
            comparison, bounded, dispatch = _shipped_comparison(
                build=build_comparison,
                bound=_load_pc16_function(comparison_module, "bound_pc16_request"),
                digest=_load_pc16_function(comparison_module, "digest_pc16_text"),
                lookup=_load_pc16_function(comparison_module, "lookup_pc16_registered_predecessor"),
                identity=safe_identity,
                metadata=metadata,
                kwargs=request_kwargs if isinstance(request_kwargs, Mapping) else {},
                proxy_response_cache=proxy_response_cache is True,
            )
        else:
            comparison = _call_optional_extension(
                comparison_module,
                "build_pc16_comparison",
                comparison_context,
                failure,
            )
        if not isinstance(comparison, Mapping):
            comparison = dict(failure)
        if _keyword_only(build_classification, "headers"):
            classification = _shipped_classification(
                build_classification,
                identity=safe_identity,
                metadata=metadata,
                kwargs=request_kwargs if isinstance(request_kwargs, Mapping) else {},
                count_metadata=count_metadata,
                comparison=comparison,
                overlap=dispatch.get("overlap") is True,
                first_followup=dispatch.get("first_followup")
                if isinstance(dispatch.get("first_followup"), bool)
                else None,
                dispatch_relation=dispatch.get("session_relation")
                if isinstance(dispatch.get("session_relation"), str)
                else None,
                session_gap_seconds=dispatch.get("session_gap_seconds")
                if isinstance(dispatch.get("session_gap_seconds"), (int, float))
                and not isinstance(dispatch.get("session_gap_seconds"), bool)
                else None,
                request=server_request,
            )
        else:
            classification = _call_optional_extension(
                classification_module,
                "build_pc16_classification",
                classification_context,
                {"workload": "unknown"},
            )
        if not isinstance(classification, Mapping) or "workload" not in classification:
            classification = {"workload": "unknown"}
        evidence = build_pc16_attempt_evidence(
            identity=identity,
            usage=usage,
            metadata=count_metadata if count_metadata is not None else metadata,
            proxy_response_cache=proxy_response_cache,
            comparison=comparison,
            classification=classification,
        )
        if isinstance(bounded, dict):
            evidence["bounded_attempt"] = _stored_bounded_attempt(bounded)
        metadata[PC16_CACHE_EVIDENCE_KEY] = evidence
        return evidence
    except Exception:  # noqa: BLE001 - evidence failures stay diagnostic and must not raise
        _discard_caller_pc16_metadata(metadata)
        diagnostic = _server_diagnostic_failure()
        metadata[PC16_CACHE_EVIDENCE_KEY] = diagnostic
        return diagnostic


def _inventory_row(
    provider_family: str,
    route_kind: str,
    tier: str,
    cache_usage: str,
    note: str,
) -> dict[str, str]:
    return {
        "provider_family": provider_family,
        "route_kind": route_kind,
        "tier": tier,
        "cache_usage": cache_usage,
        "note": note,
    }


def generation_route_inventory() -> list[dict[str, str]]:
    """Code-level route inventory. This is not a live probe and claims no row."""
    grok_note = (
        "Native usage cached_tokens can be measured. Timing-only "
        "grok_side_channel and grok_prompt_cache_v1.side_channel records "
        "are excluded from measured reads."
    )
    return [
        _inventory_row(
            "openai",
            "direct",
            "subscription",
            "supported",
            "Codex OAuth responses. prompt_tokens_details.cached_tokens is the native read.",
        ),
        _inventory_row(
            "openai",
            "direct",
            "paid",
            "supported",
            "Direct OpenAI API usage uses the same cached_tokens field.",
        ),
        _inventory_row(
            "openai",
            "managed_alias",
            "subscription",
            "supported",
            "Managed Codex aliases such as basic, oai_basic, and sota-openai stay on Codex OAuth.",
        ),
        _inventory_row(
            "xai",
            "direct",
            "unknown",
            "supported",
            "xAI Grok native responses and grok-build. " + grok_note,
        ),
        _inventory_row(
            "xai",
            "managed_alias",
            "subscription",
            "supported",
            "Managed oa_xai, sota-xai, and xai_basic sends. Codex ingress still resolves to xai. " + grok_note,
        ),
        _inventory_row(
            "muse",
            "direct",
            "unknown",
            "unobserved",
            "Muse direct muse_code gateway exists. This change does not claim a native cache-usage row.",
        ),
        _inventory_row(
            "muse",
            "managed_alias",
            "unknown",
            "unobserved",
            "sota-meta and meta_basic select Muse. No native prompt-cache usage is claimed.",
        ),
        _inventory_row(
            "nous",
            "direct",
            "unknown",
            "unobserved",
            "Nous Portal is OpenAI-like. Nous is used only when the upstream send says nous.",
        ),
        _inventory_row(
            "nous",
            "managed_alias",
            "free",
            "unobserved",
            "nous_basic and basic-other use Solar Mini through the Nous compatibility adapter. "
            "Attribute the actual upstream, not a guessed Upstage name. No live cache row is claimed.",
        ),
        _inventory_row(
            "alibaba_token_plan",
            "direct",
            "subscription",
            "unobserved",
            "Token Plan adapter drops the inbound Codex prompt_cache_key. No native cache counter is read here.",
        ),
        _inventory_row(
            "alibaba_token_plan",
            "managed_alias",
            "subscription",
            "unobserved",
            "ali_basic, sota-alibaba, sota-deepseek, and provider-alibaba share that adapter.",
        ),
        _inventory_row(
            "kimi_code",
            "direct",
            "subscription",
            "supported",
            "Chat usage cached_tokens is a read when Kimi sends it. "
            "The inbound Codex prompt_cache_key is dropped and is not a read.",
        ),
        _inventory_row(
            "kimi_code",
            "managed_alias",
            "subscription",
            "supported",
            "provider-kimi_code and sota-moonshot use the Kimi chat adapter.",
        ),
        _inventory_row(
            "zai_coding_plan",
            "direct",
            "subscription",
            "unobserved",
            "Z.AI coding-plan adapter drops the inbound Codex prompt_cache_key. No live native cache row is claimed.",
        ),
        _inventory_row(
            "zai_coding_plan",
            "managed_alias",
            "subscription",
            "unobserved",
            "sota-zai, zai_basic, and basic-other Z.AI candidates use the same adapter.",
        ),
        _inventory_row(
            "cohere",
            "direct",
            "unknown",
            "supported",
            "Cohere V2 maps usage.cached_tokens into prompt_tokens_details when that field is present.",
        ),
        _inventory_row(
            "cohere",
            "managed_alias",
            "unknown",
            "supported",
            "cohere_basic and provider-cohere use codex_cohere_chat_completions_adapter.",
        ),
        _inventory_row(
            "openrouter",
            "managed_alias",
            "free",
            "unobserved",
            "Configured OpenRouter aliases are free canaries. "
            "Passthrough may carry OpenAI-style usage; no live row is claimed.",
        ),
        _inventory_row(
            "nvidia_nim",
            "managed_alias",
            "unknown",
            "unobserved",
            "NVIDIA completion adapter exists. This change does not claim native prompt-cache usage.",
        ),
        _inventory_row(
            "opencode_zen",
            "managed_alias",
            "free",
            "unobserved",
            "OpenCode Zen adapter candidates are present. Native cache usage is unobserved.",
        ),
        _inventory_row(
            "opencode_go",
            "managed_alias",
            "unknown",
            "unobserved",
            "opencode_basic uses the OpenCode Go adapter. Native cache usage is unobserved.",
        ),
        _inventory_row(
            "cursor_agent",
            "managed_alias",
            "unknown",
            "supported",
            "Cursor Agent Connect reads cacheReadTokens into input_tokens_details.cached_tokens.",
        ),
        _inventory_row(
            "anthropic",
            "direct",
            "paid",
            "supported",
            "cache_read_input_tokens is a read. cache_creation_input_tokens is a write, not a read.",
        ),
        _inventory_row(
            "gemini",
            "direct",
            "paid",
            "supported",
            "cachedContentTokenCount is the native Gemini read when the usage field is set.",
        ),
        _inventory_row(
            "local",
            "direct",
            "free",
            "unsupported",
            "Alpha local generation qwen3-heretic-gguf does not expose native prompt-cache usage.",
        ),
        _inventory_row(
            "local",
            "direct",
            "free",
            "unsupported",
            "Alpha local generation ministral3-3b-adjudicator-q4-k-m does not expose native prompt-cache usage.",
        ),
        _inventory_row(
            "openrouter",
            "direct",
            "unknown",
            "unobserved",
            "Direct openrouter/qwen/qwen3.5-flash-02-23. No OpenRouter-native cache field is read.",
        ),
        _inventory_row(
            "openrouter",
            "direct",
            "unknown",
            "unobserved",
            "Direct openrouter/qwen/qwen3.6-flash. No OpenRouter-native cache field is read.",
        ),
        _inventory_row(
            "openrouter",
            "direct",
            "free",
            "unobserved",
            "Direct openrouter/deepseek/deepseek-v4-flash:free. No OpenRouter-native cache field is read.",
        ),
        _inventory_row(
            "openrouter",
            "direct",
            "unknown",
            "unobserved",
            "Direct openrouter/inclusionai/ling-2.6-flash. No OpenRouter-native cache field is read.",
        ),
        _inventory_row(
            "openrouter",
            "direct",
            "unknown",
            "unobserved",
            "Direct openrouter/* wildcard. No OpenRouter-native cache field is read.",
        ),
    ]
