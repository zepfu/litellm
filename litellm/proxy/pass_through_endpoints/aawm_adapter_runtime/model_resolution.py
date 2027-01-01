"""Wave 4 extraction: model_resolution pure-leaf functions.

Behavior-preserving extraction from llm_passthrough_endpoints.py.
Do not import llm_passthrough_endpoints at module scope.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

from litellm.proxy._types import ProxyException
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    OPENCODE_GO_MODEL_PREFIXES,
    recognize_opencode_go_direct_namespace,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from fastapi import Request

    # Host-global modules (bound via install())
    _alibaba_token_plan_adapters: Any

    # Host-global constants
    _OPENCODE_ZEN_PROVIDER: str
    _OPENCODE_ZEN_FREE_MODELS: frozenset
    _OPENCODE_GO_PROVIDER: str
    _OPENCODE_GO_FREE_MODELS: frozenset
    _ANTHROPIC_RESPONSES_ADAPTER_ENDPOINTS: frozenset
    _ANTHROPIC_OPENAI_RESPONSES_ADAPTER_ALLOWED_MODELS: frozenset
    _ANTHROPIC_NVIDIA_RESPONSES_ADAPTER_ALLOWED_MODELS: frozenset
    _ANTHROPIC_OPENROUTER_COMPLETION_ADAPTER_ALLOWED_MODELS: frozenset
    _ANTHROPIC_OPENROUTER_RESPONSES_ADAPTER_ALLOWED_MODELS: frozenset

    # Host-global functions
    def _extract_claude_agent_and_tenant_from_request_body(request_body: dict) -> tuple: ...
    def _load_claude_agent_declared_model(agent_name: str) -> Optional[str]: ...
    def _is_openai_responses_endpoint(endpoint: str) -> bool: ...
    def is_oa_xai_model(model: str) -> bool: ...
    def normalize_grok_native_oauth_model(model: Any) -> Optional[str]: ...

from types import FunctionType


_HOST_FUNCTION_NAMES = (
    "_normalize_anthropic_adapter_model_name",
    "_split_anthropic_adapter_provider_prefix",
    "_get_anthropic_adapter_model_candidates",
    "_has_anthropic_responses_adapter_endpoint",
    "_normalize_anthropic_openai_responses_adapter_model_name",
    "_normalize_anthropic_nvidia_responses_adapter_model_name",
    "_normalize_anthropic_openrouter_adapter_model_name",
    "_get_openrouter_completion_adapter_upstream_model",
    "_normalize_opencode_zen_adapter_model_name",
    "_normalize_opencode_go_adapter_model_name",
    "_normalize_kimi_code_chat_completions_adapter_model_name",
    "_normalize_alibaba_token_plan_adapter_model_name",
    "_normalize_zai_coding_plan_adapter_model_name",
    "_normalize_nvidia_completion_adapter_model_name",
    "_resolve_codex_opencode_zen_adapter_model",
    "_resolve_codex_opencode_go_adapter_model",
    "_resolve_codex_nous_chat_completions_adapter_model",
    "_resolve_codex_cursor_agent_adapter_model",
    "_resolve_codex_kimi_chat_completions_adapter_model",
    "_resolve_codex_alibaba_token_plan_adapter_model",
    "_resolve_codex_zai_coding_plan_adapter_model",
    "_resolve_codex_nvidia_completion_adapter_model",
    "_resolve_anthropic_opencode_zen_adapter_model",
    "_resolve_anthropic_kimi_chat_completions_adapter_model",
    "_resolve_anthropic_alibaba_token_plan_adapter_model",
    "_resolve_codex_auto_agent_alias_model",
    "_resolve_anthropic_openai_responses_adapter_model",
    "_resolve_anthropic_xai_oauth_adapter_model",
    "_resolve_anthropic_grok_native_oauth_adapter_model",
    "_resolve_anthropic_openrouter_completion_adapter_model",
    "_resolve_anthropic_nvidia_responses_adapter_model",
    "_resolve_anthropic_openrouter_responses_adapter_model",
)


def install(host_globals: dict) -> None:
    """Rebind moved functions to host_globals for live lookup.

    Each named function's __globals__ is replaced with the host module's
    live namespace dict, preserving monkeypatch compatibility.  The same
    rebound object is published to both this module and the host module.
    """
    _mod = globals()
    for _name in _HOST_FUNCTION_NAMES:
        _obj = _mod[_name]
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
        _mod[_name] = _rebound
        host_globals[_name] = _rebound


# ── Extracted functions ─────────────────────────────────────────────

def _normalize_anthropic_adapter_model_name(model: Any) -> Optional[str]:
    if not isinstance(model, str):
        return None
    normalized_model = model.strip()
    return normalized_model or None

def _split_anthropic_adapter_provider_prefix(
    model: Any,
) -> tuple[Optional[str], Optional[str]]:
    normalized_model = _normalize_anthropic_adapter_model_name(model)
    if normalized_model is None:
        return None, None
    if "/" not in normalized_model:
        return None, normalized_model

    prefix, remainder = normalized_model.split("/", 1)
    provider = {
        "chatgpt": "openai",
        "nvidia_nim": "nvidia",
        "opencode": _OPENCODE_ZEN_PROVIDER,  # noqa: F821
        "opencode-zen": _OPENCODE_ZEN_PROVIDER,  # noqa: F821
        "zen": _OPENCODE_ZEN_PROVIDER,  # noqa: F821
        "opencode-go": _OPENCODE_GO_PROVIDER,  # noqa: F821
        "opencode_go": _OPENCODE_GO_PROVIDER,  # noqa: F821
        "nous": "nous",
    }.get(
        prefix,
        prefix
        if prefix
        in (
            "openai",
            "openrouter",
            "nvidia",
            "nous",
            _OPENCODE_ZEN_PROVIDER,  # noqa: F821
            _OPENCODE_GO_PROVIDER,  # noqa: F821
        )
        else None,
    )
    if provider is None:
        return None, normalized_model
    return provider, remainder.strip()

def _get_anthropic_adapter_model_candidates(request_body: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    requested_model = _normalize_anthropic_adapter_model_name(request_body.get("model"))
    if requested_model is not None:
        candidates.append(requested_model)

    agent_name, _tenant = _extract_claude_agent_and_tenant_from_request_body(request_body)
    if not agent_name:
        return candidates

    agent_model = _normalize_anthropic_adapter_model_name(_load_claude_agent_declared_model(agent_name))
    if agent_model is not None:
        candidates.append(agent_model)
    return candidates

def _has_anthropic_responses_adapter_endpoint(endpoint: str) -> bool:
    normalized_endpoint = endpoint.strip()
    if not normalized_endpoint.startswith("/"):
        normalized_endpoint = f"/{normalized_endpoint}"
    return normalized_endpoint in _ANTHROPIC_RESPONSES_ADAPTER_ENDPOINTS  # noqa: F821

def _normalize_anthropic_openai_responses_adapter_model_name(
    model: Any,
) -> Optional[str]:
    explicit_provider, candidate = _split_anthropic_adapter_provider_prefix(model)
    if explicit_provider not in (None, "openai") or candidate is None:
        return None
    if candidate in _ANTHROPIC_OPENAI_RESPONSES_ADAPTER_ALLOWED_MODELS:  # noqa: F821
        return candidate
    return None

def _normalize_anthropic_nvidia_responses_adapter_model_name(
    model: Any,
) -> Optional[str]:
    explicit_provider, candidate = _split_anthropic_adapter_provider_prefix(model)
    if explicit_provider not in (None, "nvidia") or candidate is None:
        return None

    requested_model = model.strip() if isinstance(model, str) else ""
    has_explicit_nvidia_prefix = requested_model.startswith("nvidia/")
    normalized_candidate = candidate.strip()
    nvidia_model_aliases = {
        "minimax/minimax-m2.7": "minimaxai/minimax-m2.7",
    }
    normalized_candidate = nvidia_model_aliases.get(normalized_candidate, normalized_candidate)
    is_openrouter_namespace_model = requested_model in _ANTHROPIC_OPENROUTER_RESPONSES_ADAPTER_ALLOWED_MODELS  # noqa: F821
    if has_explicit_nvidia_prefix and not is_openrouter_namespace_model:
        return normalized_candidate or None
    if normalized_candidate in _ANTHROPIC_NVIDIA_RESPONSES_ADAPTER_ALLOWED_MODELS:  # noqa: F821
        return normalized_candidate
    return None

def _normalize_anthropic_openrouter_adapter_model_name(
    model: Any,
) -> Optional[str]:
    explicit_provider, candidate = _split_anthropic_adapter_provider_prefix(model)
    if explicit_provider == "nous":
        return None
    if explicit_provider == "openrouter":
        if candidate is None:
            return None
        remainder = candidate.strip()
        if not remainder:
            return None
        # Canonical OpenRouter-owned IDs are openrouter/<model> with no extra
        # slash.  That openrouter/ segment is part of the model name
        # (openrouter/auto, openrouter/free, openrouter/elephant-alpha), not a
        # LiteLLM transport prefix.  Third-party IDs are
        # openrouter/<vendor>/<model>; drop exactly one outer prefix.
        normalized_candidate = (
            remainder if "/" in remainder else f"openrouter/{remainder}"
        )
    else:
        normalized_candidate = _normalize_anthropic_adapter_model_name(model)
        if normalized_candidate is None:
            return None

    openrouter_model_aliases = {
        "free": "openrouter/free",
        "elephant-alpha": "openrouter/elephant-alpha",
        "meta-llama/llama-3.3-70b-instructfree": ("meta-llama/llama-3.3-70b-instruct:free"),
    }
    normalized_candidate = openrouter_model_aliases.get(normalized_candidate, normalized_candidate)
    return normalized_candidate or None

def _get_openrouter_completion_adapter_upstream_model(
    model: Any,
) -> Optional[str]:
    # OR-030: wire identity is the shared OpenRouter adapter normalizer.
    # Canonical owned IDs (openrouter/auto, openrouter/free,
    # openrouter/elephant-alpha) stay on the wire; third-party
    # openrouter/<vendor>/<model> loses exactly one outer prefix; shorthands
    # collapse through the same alias table.
    explicit_provider, _candidate = _split_anthropic_adapter_provider_prefix(model)
    if explicit_provider == "nous":
        # "nous/" is a third-party vendor namespace on OpenRouter; the
        # adapter-admission normalizer excludes it, but the upstream wire
        # model is still the full requested ID.
        return _normalize_anthropic_adapter_model_name(model)
    return _normalize_anthropic_openrouter_adapter_model_name(model)

def _normalize_opencode_zen_adapter_model_name(model: Any) -> Optional[str]:
    explicit_provider, candidate = _split_anthropic_adapter_provider_prefix(model)
    if explicit_provider != _OPENCODE_ZEN_PROVIDER or candidate is None:  # noqa: F821
        return None
    normalized_candidate = candidate.strip()
    if normalized_candidate in _OPENCODE_ZEN_FREE_MODELS:  # noqa: F821
        return normalized_candidate
    return None


_OPENCODE_GO_DIRECT_NAMESPACE_PHASE = "opencode_go_direct_namespace_pre_egress"
_OPENCODE_GO_DIRECT_NAMESPACE_CODE = "opencode_go_direct_namespace_unsupported"
_OPENCODE_GO_DIRECT_REJECTED_SUFFIXES = frozenset({"empty", "unsupported"})


class OpencodeGoDirectNamespaceUnsupported(ProxyException):
    """Bounded pre-egress rejection for a claimed but unusable Go suffix.

    Raised before any Go request and before default OpenAI pass-through.
    Prefix and suffix class are closed values; the raw model is omitted.
    """

    def __init__(self, *, suffix_class: str, claimed_prefix: str) -> None:
        bounded_suffix = (
            suffix_class
            if suffix_class in _OPENCODE_GO_DIRECT_REJECTED_SUFFIXES
            else "unsupported"
        )
        bounded_prefix = (
            claimed_prefix
            if claimed_prefix in OPENCODE_GO_MODEL_PREFIXES
            else "opencode_go"
        )
        if bounded_suffix == "empty":
            message = "OpenCode Go model suffix is empty."
        else:
            message = "OpenCode Go model is unsupported."
        fields = {
            "code": _OPENCODE_GO_DIRECT_NAMESPACE_CODE,
            "failure_phase": _OPENCODE_GO_DIRECT_NAMESPACE_PHASE,
            "attempted_provider_call": False,
            "suffix_class": bounded_suffix,
            "claimed_prefix": bounded_prefix,
        }
        super().__init__(
            message=message,
            type="invalid_request_error",
            param="model",
            code=400,
            provider_specific_fields=fields,
        )
        setattr(self, "status_code", 400)
        setattr(self, "failure_phase", _OPENCODE_GO_DIRECT_NAMESPACE_PHASE)
        setattr(self, "attempted_provider_call", False)
        setattr(
            self,
            "detail",
            {
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": _OPENCODE_GO_DIRECT_NAMESPACE_CODE,
                },
                "failure_phase": _OPENCODE_GO_DIRECT_NAMESPACE_PHASE,
                "attempted_provider_call": False,
                "suffix_class": bounded_suffix,
                "claimed_prefix": bounded_prefix,
            },
        )


def _opencode_go_direct_model_or_reject(model: Any) -> Optional[str]:
    """Return a supported bare Go id, or reject a claimed bad suffix.

    Unclaimed names, including bare catalog ids, return ``None``. Callers
    must run alias resolution before this direct check.
    """

    recognized = recognize_opencode_go_direct_namespace(model)
    if (
        recognized.disposition == "supported"
        and recognized.canonical_model is not None
    ):
        return recognized.canonical_model
    if (
        recognized.disposition in _OPENCODE_GO_DIRECT_REJECTED_SUFFIXES
        and recognized.claimed_prefix is not None
    ):
        raise OpencodeGoDirectNamespaceUnsupported(
            suffix_class=recognized.disposition,
            claimed_prefix=recognized.claimed_prefix,
        )
    return None


def _normalize_opencode_go_adapter_model_name(model: Any) -> Optional[str]:
    # Binding-safe: install() rebinds this function into host_globals, so a
    # module-imported helper name would disappear from the visible namespace.
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        normalize_opencode_go_adapter_model_name as _normalize_go_adapter_model_name,
    )

    return _normalize_go_adapter_model_name(model)

def _normalize_kimi_code_chat_completions_adapter_model_name(
    model: Any,
) -> Optional[str]:
    # Binding-safe: install() rebinds this function into host_globals, so a
    # module-imported helper name would disappear from the visible namespace.
    # Resolve the policy helper at call time instead (host-owned dependencies
    # stay late-bound through host_globals).
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        normalize_kimi_code_chat_completions_adapter_model_name as _normalize_kimi_code_adapter_model_name,
    )

    return _normalize_kimi_code_adapter_model_name(model)

def _normalize_alibaba_token_plan_adapter_model_name(
    model: Any,
) -> Optional[str]:
    return _alibaba_token_plan_adapters.normalize_alibaba_token_plan_adapter_model_name(  # noqa: F821
        model,
    )


def _normalize_zai_coding_plan_adapter_model_name(
    model: Any,
) -> Optional[str]:
    # Binding-safe: install() rebinds this function into host_globals, so a
    # module-imported helper name would disappear from the visible namespace.
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        normalize_zai_coding_plan_adapter_model_name as _normalize_zai_coding_plan_model_name,
    )

    return _normalize_zai_coding_plan_model_name(model)


def _normalize_nvidia_completion_adapter_model_name(
    model: Any,
) -> Optional[str]:
    # Binding-safe: install() rebinds this function into host_globals, so a
    # module-imported helper name would disappear from the visible namespace.
    # Resolve the policy helper at call time instead (host-owned dependencies
    # stay late-bound through host_globals).
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        normalize_nvidia_completion_adapter_model_name as _normalize_nvidia_adapter_model_name,
    )

    return _normalize_nvidia_adapter_model_name(model)


def _resolve_codex_opencode_zen_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    return _normalize_opencode_zen_adapter_model_name(request_body.get("model"))


def _resolve_codex_opencode_go_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    # Binding-safe: install() rebinds this function into host_globals, so the
    # rejection helper must be imported locally rather than looked up there.
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        model_resolution as _go_model_resolution,
    )

    return _go_model_resolution._opencode_go_direct_model_or_reject(
        request_body.get("model")
    )


def _resolve_codex_nous_chat_completions_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    model = request_body.get("model")
    if not isinstance(model, str):
        return None
    normalized = model.strip()
    nous_provider = globals().get("_NOUS_PROVIDER", "nous")
    prefix = f"{nous_provider}/"
    if not normalized.startswith(prefix):
        return None
    remainder = normalized[len(prefix) :].strip()
    return remainder or None


def _resolve_codex_cursor_agent_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    requested_model = request_body.get("model")
    if not isinstance(requested_model, str):
        return None
    normalized_model = requested_model.strip()
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.catalog import (
        SERVED_CONCRETE_MODELS,
    )

    for published_id, _lookup_key, owned_by in SERVED_CONCRETE_MODELS:
        if owned_by == "cursor_agent" and normalized_model == published_id:
            return normalized_model
    return None


def _resolve_codex_kimi_chat_completions_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    return _normalize_kimi_code_chat_completions_adapter_model_name(request_body.get("model"))

def _resolve_codex_alibaba_token_plan_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    return _normalize_alibaba_token_plan_adapter_model_name(request_body.get("model"))


def _resolve_codex_zai_coding_plan_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    return _normalize_zai_coding_plan_adapter_model_name(request_body.get("model"))


def _resolve_codex_nvidia_completion_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    requested_model = request_body.get("model")
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        is_reserved_openrouter_nvidia_nemotron_free_model,
    )

    if is_reserved_openrouter_nvidia_nemotron_free_model(requested_model):
        return None
    return _normalize_nvidia_completion_adapter_model_name(requested_model)

def _resolve_anthropic_opencode_zen_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = _normalize_opencode_zen_adapter_model_name(candidate)
        if normalized_model is not None:
            return normalized_model
    return None

def _resolve_anthropic_kimi_chat_completions_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = _normalize_kimi_code_chat_completions_adapter_model_name(candidate)
        if normalized_model is not None:
            return normalized_model
    return None

def _resolve_anthropic_alibaba_token_plan_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = _normalize_alibaba_token_plan_adapter_model_name(candidate)
        if normalized_model is not None:
            return normalized_model
    return None


def _resolve_codex_auto_agent_alias_model(
    request_body: dict[str, Any],
    endpoint: str,
    *,
    request: "Request",
) -> Optional[str]:
    if not _is_openai_responses_endpoint(endpoint):
        return None
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
        _lookup_active_snapshot_canonical_alias,
    )

    requested_model = request_body.get("model")
    if (
        isinstance(requested_model, str)
        and requested_model.strip().casefold() == "chatgpt/codex-auto-review"
    ):
        requested_model = "codex-auto-review"

    resolved_alias = _lookup_active_snapshot_canonical_alias(
        requested_model,
        request=request,
    )
    if resolved_alias is None and isinstance(requested_model, str):
        startup_state = None
        alias_count = None
        configured_alias = False
        try:
            from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
                get_startup_alias_diagnostic_status,
            )

            startup_status = get_startup_alias_diagnostic_status()
            startup_state = startup_status.get("state")
            alias_count = startup_status.get("alias_count")
            configured_alias = requested_model in set(
                startup_status.get("aliases") or ()
            )
        except Exception:
            pass
        if configured_alias:
            logger.warning(
                "AAWM_ALIAS_ROUTE alias_resolution_miss model=%r endpoint=%s "
                "startup_state=%s alias_count=%s",
                requested_model,
                endpoint,
                startup_state,
                alias_count,
            )
    return resolved_alias


def _resolve_anthropic_openai_responses_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = _normalize_anthropic_openai_responses_adapter_model_name(candidate)
        if normalized_model is not None:
            return normalized_model
    return None

def _resolve_anthropic_xai_oauth_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        if is_oa_xai_model(candidate):
            return candidate
    return None

def _resolve_anthropic_grok_native_oauth_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = normalize_grok_native_oauth_model(candidate)
        if normalized_model is not None:
            return normalized_model
    return None

def _resolve_anthropic_openrouter_completion_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = _normalize_anthropic_openrouter_adapter_model_name(candidate)
        if normalized_model in _ANTHROPIC_OPENROUTER_COMPLETION_ADAPTER_ALLOWED_MODELS:  # noqa: F821
            return normalized_model
    return None

def _resolve_anthropic_nvidia_responses_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = _normalize_anthropic_nvidia_responses_adapter_model_name(candidate)
        if normalized_model is not None:
            return normalized_model
    return None

def _resolve_anthropic_openrouter_responses_adapter_model(
    request_body: dict[str, Any],
    endpoint: str,
) -> Optional[str]:
    if not _has_anthropic_responses_adapter_endpoint(endpoint):
        return None
    for candidate in _get_anthropic_adapter_model_candidates(request_body):
        normalized_model = _normalize_anthropic_openrouter_adapter_model_name(candidate)
        if normalized_model in _ANTHROPIC_OPENROUTER_RESPONSES_ADAPTER_ALLOWED_MODELS:  # noqa: F821
            return normalized_model
        explicit_provider, _ = _split_anthropic_adapter_provider_prefix(candidate)
        if explicit_provider == "openrouter" and normalized_model is not None:
            return normalized_model
    return None
