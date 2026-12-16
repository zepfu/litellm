"""Native prompt-cache evidence for one upstream generation attempt.

Owns ``metadata.pc16_cache_evidence_v1`` identity and native counts only.
Comparison and classification modules are optional siblings. This module
does not route, bill, or rewrite historical rows.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Mapping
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
_DROPPED_VALUE_KEYS = frozenset({"prompt", "prompts", "messages", "input_text", "content", "tools"})
_SAFE_DERIVED_KEYS = frozenset({"cache_key_digest"})
_FIELD_STATUS_VALUES = frozenset({"missing", "new", "equal", "changed"})
_FINGERPRINT_LIST_KEYS = frozenset(
    {
        "message_fingerprint",
        "ingress_fingerprint",
        "outbound_fingerprint",
    }
)
_FINGERPRINT_RETAINED_BOUND = 40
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
    if fields is not None:
        return key in fields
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


def _cached_read(usage: Any, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if _grok_timing_side_channel(metadata):
        # Timing side channels are not provider reads, even if a nested
        # metadata blob carries a token-shaped number.
        return _missing()
    if usage is None:
        return _missing()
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

    raw_openai = _openai_cached_raw(_details(usage))
    if raw_openai is not None and _exact_int(raw_openai) is None:
        saw_invalid = True

    presence = _presence(usage)
    state = presence.get("cached_tokens_state")
    if state in {"positive", "explicit_zero"}:
        parsed = _exact_int(presence.get("cached_tokens"))
        if parsed is None:
            saw_invalid = True
        else:
            candidates.append(parsed)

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


def _input_count(usage: Any, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if usage is None:
        return _missing()
    found = _first_explicit(usage, _INPUT_KEYS)
    if found is None:
        return _missing()
    return _interpret_explicit(found[1], _semantic_source(usage, metadata))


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


def _xai_upstream(upstream: str | None, model: Any, route: Any) -> bool:
    if upstream in {"xai", "grok", "oa_xai"}:
        return True
    model_text = str(model or "").strip().lower()
    route_text = str(route or "").strip().lower()
    if "grok-build" in model_text or model_text.startswith("grok"):
        return True
    return bool("grok" in route_text or "xai" in route_text)


def _nous_upstream(upstream: str | None, route: Any) -> bool:
    if upstream == "nous" or (upstream or "").startswith("nous/"):
        return True
    route_text = str(route or "").strip().lower()
    return bool(route_text in _NOUS_ROUTES or "nousresearch" in route_text)


def resolve_pc16_provider(
    upstream_provider: Any,
    model: Any,
    route: Any,
    alias: Any,
) -> str:
    """Return the actual upstream provider. Alias text is not evidence.

    Codex traffic whose upstream is xAI or ``grok-build`` is ``xai``.
    Nous is ``nous`` only when the upstream provider or its send route says
    so. A Solar Mini model string is not guessed as Upstage or Nous.
    """
    del alias  # alias alone must not select a provider
    upstream = _normalize_provider_name(upstream_provider)
    if _xai_upstream(upstream, model, route):
        return "xai"
    if _nous_upstream(upstream, route):
        return "nous"
    model_text = str(model or "").lower()
    if "solar" in model_text:
        # Compatibility adapters keep the real upstream name. Do not invent
        # ``upstage`` or ``nous`` from the model string.
        return upstream or "unknown"
    if upstream is not None:
        return upstream
    route_text = str(route or "").strip().lower()
    mapped = _ROUTE_PROVIDERS.get(route_text)
    if mapped is not None:
        return mapped
    return "unknown"


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _first_int(*values: Any) -> int | None:
    for value in values:
        parsed = _int_or_none(value)
        if parsed is not None:
            return parsed
    return None


def _dispatch_and_ordinal(
    metadata: Mapping[str, Any],
    standard: Mapping[str, Any],
) -> tuple[str, int]:
    explicit = metadata.get("dispatch_kind") or metadata.get("pc16_dispatch_kind")
    retries = _first_int(
        metadata.get("attempted_retries"),
        standard.get("attempted_retries"),
    )
    fallback = (
        metadata.get("is_fallback") is True
        or metadata.get("fallback") is True
        or metadata.get("failover") is True
        or bool(metadata.get("fallback_model_group"))
    )
    parallel = metadata.get("parallel_branch") is True or metadata.get("is_parallel_request") is True
    reservation = metadata.get("reservation") is True or metadata.get("unsent_reservation") is True
    if isinstance(explicit, str) and explicit in _DISPATCH_KINDS:
        kind = explicit
    elif reservation:
        kind = "reservation"
    elif fallback:
        kind = "fallback"
    elif parallel:
        kind = "parallel_branch"
    elif retries is not None and retries > 0:
        kind = "retry"
    else:
        kind = "primary"
    supplied = _int_or_none(metadata.get("attempt_ordinal"))
    if supplied is not None and supplied >= 1:
        return kind, supplied
    if kind == "retry":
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


def _scope_from_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    digest = metadata.get("provider_account_hash") or metadata.get("scope_digest")
    status = "trustworthy" if isinstance(digest, str) and _HEX_DIGEST_RE.fullmatch(digest) else "unavailable"
    return _account_scope({"status": status, "scope_digest": digest})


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
    """Identity for one upstream attempt. Mirrored rows reuse the original attempt."""
    meta = metadata if isinstance(metadata, Mapping) else {}
    call = kwargs if isinstance(kwargs, Mapping) else {}
    standard = call.get("standard_logging_object")
    if not isinstance(standard, Mapping):
        standard = {}
    mirrored = meta.get("mirrored_observation") is True or meta.get("duplicate_observation") is True
    dispatch_kind, attempt_ordinal = _dispatch_and_ordinal(meta, standard)
    logical_call_id = _clean_text(
        meta.get("logical_call_id")
        or meta.get("aawm_logical_call_id")
        or meta.get("aawm_stream_recovery_parent_litellm_call_id")
        or call.get("litellm_call_id")
    )
    call_id = _clean_text(call.get("litellm_call_id")) or logical_call_id
    supplied_attempt = _clean_text(meta.get("attempt_id") or meta.get("mirrored_attempt_id"))
    if mirrored:
        attempt_id = supplied_attempt or logical_call_id
    elif supplied_attempt is not None:
        attempt_id = supplied_attempt
    elif dispatch_kind == "primary" and attempt_ordinal == 1 or call_id is not None and call_id != logical_call_id:
        attempt_id = call_id
    else:
        attempt_id = f"{logical_call_id or call_id}:{dispatch_kind}:{attempt_ordinal}"
    explicit_outcome = meta.get("terminal_outcome") or meta.get("pc16_terminal_outcome")
    if isinstance(explicit_outcome, str) and explicit_outcome in _TERMINAL_OUTCOMES:
        terminal_outcome = explicit_outcome
    elif meta.get("cancelled") is True:
        terminal_outcome = "cancelled"
    elif meta.get("aawm_stream_incomplete_reason"):
        terminal_outcome = "incomplete"
    elif call.get("exception") is not None or call.get("original_exception") is not None:
        terminal_outcome = "failed"
    elif dispatch_kind == "reservation":
        terminal_outcome = "unsent"
    else:
        terminal_outcome = "completed"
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
        "deployed_revision": _clean_text(deployed_revision),
        "terminal_outcome": terminal_outcome,
        "dispatch_kind": dispatch_kind,
        "mirrored_observation": mirrored,
        "account_scope": _scope_from_metadata(meta),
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
    if _grok_timing_side_channel(metadata):
        return metadata
    provider = str(resolved_provider or "").strip().lower()
    model = str(resolved_model or "").strip().lower()
    route = str(metadata.get("passthrough_route_family") or "").strip().lower()
    if provider not in {"xai", "grok"} or route != "grok_cli_chat_proxy":
        return metadata
    if model not in {"", "unknown", "grok-build"}:
        return metadata
    counts = normalize_pc16_native_counts(usage, metadata=metadata)
    read_count = counts["cached_read"]["count"] or 0
    input_count = counts["input"]["count"] or 0
    if read_count or input_count:
        return metadata
    return {**dict(metadata), "grok_side_channel": True}


_PC16_LAUNCH_WORKLOADS = frozenset({"ordinary", "subagent", "auto_review", "memory", "validation", "synthetic"})
_PC16_VALIDATION_HEADER = "x-aawm-cache-validation"
_PC16_PRINCIPAL_FIELDS = ("api_key_hash", "user_api_key_hash")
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


def _authenticated_principal(kwargs: Any, metadata: Any) -> str | None:
    """Principal from the proxy auth object only.

    ``api_key_hash`` and ``user_api_key_hash`` count when they already sit on
    ``user_api_key_dict``. Caller metadata, arbitrary hex, and client headers
    are not a verified principal or account scope.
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
        for field in _PC16_PRINCIPAL_FIELDS:
            candidate = _attr(obj, field)
            if not isinstance(candidate, str):
                continue
            text = candidate.strip()
            if not text or text.lower().startswith("bearer ") or text.startswith("sk-"):
                continue
            return text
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


def _validation_headers(kwargs: Any) -> dict[str, Any] | None:
    for headers in _header_maps(kwargs):
        if not isinstance(headers, Mapping):
            continue
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == _PC16_VALIDATION_HEADER:
                return {_PC16_VALIDATION_HEADER: value}
    return None


def _final_outbound_body(kwargs: Any) -> Mapping[str, Any] | None:
    """Body captured at provider send after transformation.

    ``additional_args.complete_input_dict`` is that retained send body.
    ``proxy_server_request.body`` is the original ingress copy taken on
    entry and is not the outbound serialization. Inbound ``messages`` are
    not a substitute. Absence is ``final_wire_unavailable``.
    """

    if not isinstance(kwargs, Mapping):
        return None
    candidates = []
    additional = kwargs.get("additional_args")
    if isinstance(additional, Mapping):
        candidates.append(additional.get("complete_input_dict"))
    for logging_key in ("litellm_logging_obj", "logging_obj"):
        details = getattr(kwargs.get(logging_key), "model_call_details", None)
        if isinstance(details, Mapping):
            nested = details.get("additional_args")
            if isinstance(nested, Mapping):
                candidates.append(nested.get("complete_input_dict"))
    details = kwargs.get("model_call_details")
    if isinstance(details, Mapping):
        nested = details.get("additional_args")
        if isinstance(nested, Mapping):
            candidates.append(nested.get("complete_input_dict"))
    for candidate in candidates:
        if isinstance(candidate, Mapping) and len(candidate) > 0:
            return candidate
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
    for key in ("store", "retention", "expires_at"):
        if key in body:
            kept[key] = body.get(key)
    return kept or None


def _session_headers(kwargs: Any) -> Mapping[str, Any] | None:
    for headers in _header_maps(kwargs):
        if isinstance(headers, Mapping) and headers:
            return headers
    return None


def _compaction_requested(metadata: Any, identity: Mapping[str, Any]) -> bool:
    if isinstance(metadata, Mapping):
        for key in ("compaction", "is_compaction", "pc16_compaction", "is_compact_summary"):
            if metadata.get(key) is True:
                return True
    return identity.get("dispatch_kind") == "compaction"


def _launch_workload(metadata: Any) -> str | None:
    if not isinstance(metadata, Mapping):
        return None
    workload = metadata.get("workload_type")
    if workload == "agent_memory":
        return "memory"
    if isinstance(workload, str) and workload in _PC16_LAUNCH_WORKLOADS:
        return workload
    return None


def _server_workload_flags(metadata: Any) -> dict[str, bool]:
    """Ingress flags only when the server already set them. Never invented."""

    flags = {
        "is_subagent": False,
        "is_auto_review": False,
        "is_memory": False,
        "is_synthetic": False,
    }
    if not isinstance(metadata, Mapping):
        return flags
    workload = metadata.get("workload_type")
    if workload == "subagent":
        flags["is_subagent"] = True
    elif workload == "auto_review":
        flags["is_auto_review"] = True
    elif workload in {"memory", "agent_memory"}:
        flags["is_memory"] = True
    elif workload == "synthetic":
        flags["is_synthetic"] = True
    if metadata.get("is_subagent") is True:
        flags["is_subagent"] = True
    if metadata.get("is_auto_review") is True:
        flags["is_auto_review"] = True
    if metadata.get("is_memory") is True or metadata.get("agent_memory") is True:
        flags["is_memory"] = True
    if metadata.get("is_synthetic") is True or metadata.get("aawm_stream_synthetic_terminal") is True:
        flags["is_synthetic"] = True
    return flags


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


def _side_channel(metadata: Any, count_metadata: Any) -> bool:
    for source in (count_metadata, metadata):
        if not isinstance(source, Mapping):
            continue
        if source.get("grok_side_channel") is True:
            return True
        namespace = source.get("grok_prompt_cache_v1")
        if isinstance(namespace, Mapping) and namespace.get("side_channel") is True:
            return True
    return False


def _scope_ready(attempt: Mapping[str, Any]) -> bool:
    for key in _PC16_SCOPE_TOKENS:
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
    bounded.pop("_pc16_seq", None)
    return {"overlap": overlap, "first_followup": first_followup}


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
    empty_dispatch: dict[str, Any] = {"overlap": False, "first_followup": None}
    principal = _authenticated_principal(kwargs, metadata)
    if principal is None or digest is None or bound is None or lookup is None:
        return _named_unavailable(build, attempt_id, "identity_unavailable"), None, empty_dispatch
    body = _final_outbound_body(kwargs)
    outbound = _message_parts(body)
    if body is None or not outbound:
        return _named_unavailable(build, attempt_id, "final_wire_unavailable"), None, empty_dispatch
    account_digest = _trusted_account_digest(identity)
    ingress = _ingress_messages(kwargs)
    session_headers = _session_headers(kwargs)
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
        "messages": outbound,
        "outbound": outbound,
        "instructions": body.get("system") or body.get("instructions"),
        "tools": body.get("tools"),
        "cache_key": _cache_key(body),
        "settings": _selected_settings(body),
        "retention": _retention(body),
        "session_headers": session_headers,
        "compaction": _compaction_requested(metadata, identity),
        "started_at": _logging_clock(kwargs, "start_time"),
        "completed_at": _logging_clock(kwargs, "end_time"),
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
    cause = metadata.get("provider_reported_cause") if isinstance(metadata, Mapping) else None
    if isinstance(cause, str) and cause.strip():
        bounded["provider_reported_cause"] = cause.strip()
    if not _scope_ready(bounded):
        return _named_unavailable(build, attempt_id, "scope_mismatch"), None, empty_dispatch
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
    stored = _strip_secrets(bounded)
    if not isinstance(stored, dict):
        stored = None
    return comparison, stored, dispatch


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
) -> dict[str, Any]:
    compaction = _compaction_requested(metadata, identity)
    reason = comparison.get("reason")
    flags = _server_workload_flags(metadata)
    try:
        result = function(
            headers=_validation_headers(kwargs),
            launch_workload=_launch_workload(metadata),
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
            gap_seconds=(
                comparison.get("gap_seconds")
                if isinstance(comparison.get("gap_seconds"), (int, float))
                and not isinstance(comparison.get("gap_seconds"), bool)
                else None
            ),
            overlap=overlap is True,
            scope_changed=reason == "scope_mismatch",
            same_session=reason != "scope_mismatch",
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
        return result
    return {"workload": "unknown"}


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
) -> dict[str, Any] | None:
    """Attach evidence for one generation attempt. Diagnostic failures stay local."""
    if not isinstance(metadata, dict):
        return None
    _discard_caller_pc16_metadata(metadata)
    call = kwargs if isinstance(kwargs, Mapping) else {}
    try:
        route = metadata.get("passthrough_route_family") or metadata.get("route_family")
        endpoint = metadata.get("user_api_key_request_route") or call_type
        count_metadata = _count_metadata_for_side_channel(
            metadata,
            resolved_provider=resolved_provider,
            resolved_model=wire_model,
            usage=usage,
        )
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
        scope = identity.get("account_scope")
        extension_context = {
            **identity,
            "route": _clean_text(route),
            "scope_digest": scope.get("scope_digest") if isinstance(scope, Mapping) else None,
        }
        return attach_pc16_cache_evidence(
            metadata,
            identity=identity,
            usage=usage,
            count_metadata=count_metadata,
            proxy_response_cache=_proxy_response_cache(call, metadata),
            comparison_context=extension_context,
            classification_context=extension_context,
            request_kwargs=call,
        )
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
        dispatch: dict[str, Any] = {"overlap": False, "first_followup": None}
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
            evidence["bounded_attempt"] = bounded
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
    ]
