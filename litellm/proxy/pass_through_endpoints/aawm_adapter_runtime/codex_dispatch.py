"""Wave 6F extraction: Codex dispatch gate for the OpenAI pass-through handler.

Behavior-preserving extraction of the ``is_codex_responses_request`` dispatch
cascade from ``BaseOpenAIPassThroughHandler._base_openai_pass_through_handler``
in ``llm_passthrough_endpoints.py``.

Do not import ``llm_passthrough_endpoints`` at module scope.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

from fastapi import HTTPException, Request, Response

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
    bind_codex_collaboration_tool_identities,
    normalize_codex_collaboration_dispatch_body,
)

if TYPE_CHECKING:

    # Host-global functions (bound via install())
    def _resolve_codex_auto_agent_alias_model(
        request_body: dict[str, Any],
        *,
        endpoint: str,
        request: Request,
    ) -> Optional[str]: ...
    def _apply_codex_auto_agent_prevention_guidance_to_request_body(
        request_body: dict[str, Any],
    ) -> tuple[dict[str, Any], Any]: ...
    def _apply_codex_auto_review_decision_shaping_to_request_body(
        request_body: dict[str, Any],
        *,
        alias: Optional[str],
    ) -> dict[str, Any]: ...
    def _apply_aawm_read_agent_guidance_to_request_body(
        request_body: dict[str, Any],
        *,
        target_field: str,
    ) -> tuple[dict[str, Any], Any]: ...
    def _prepare_request_body_for_passthrough_observability(
        *, request: Request, request_body: dict[str, Any]
    ) -> dict[str, Any]: ...
    def _safe_set_request_parsed_body(
        request: Request, body: dict[str, Any]
    ) -> None: ...
    async def _handle_codex_auto_agent_alias_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        target_url: str,
        api_key: Optional[str],
        forward_headers: bool,
        canonical_alias: str,
    ) -> Response: ...
    def _resolve_codex_opencode_zen_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> Optional[str]: ...
    async def _handle_codex_opencode_zen_adapter_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        adapter_model: str,
    ) -> Response: ...
    def _resolve_codex_opencode_go_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> Optional[str]: ...
    def _resolve_codex_cursor_agent_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> str | None: ...
    async def _handle_codex_opencode_go_adapter_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        adapter_model: str,
    ) -> Response: ...
    def _resolve_codex_nous_chat_completions_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> Optional[str]: ...
    async def _handle_codex_nous_chat_completions_adapter_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        adapter_model: str,
    ) -> Response: ...
    def _resolve_codex_kimi_chat_completions_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> Optional[str]: ...
    async def _handle_codex_kimi_chat_completions_adapter_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        adapter_model: str,
        validator_request_body: dict[str, Any] | None = None,
    ) -> Response: ...
    def _resolve_codex_alibaba_token_plan_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> Optional[str]: ...
    async def _handle_codex_alibaba_token_plan_adapter_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        adapter_model: str,
    ) -> Response: ...
    def _resolve_codex_zai_coding_plan_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> Optional[str]: ...
    async def _handle_codex_zai_coding_plan_adapter_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        adapter_model: str,
    ) -> Response: ...
    def _resolve_codex_nvidia_completion_adapter_model(
        request_body: dict[str, Any], *, endpoint: str
    ) -> Optional[str]: ...
    async def _handle_codex_nvidia_completion_adapter_route(
        *,
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        prepared_request_body: dict[str, Any],
        adapter_model: str,
    ) -> Response: ...
    def _normalize_codex_reasoning_effort_for_resolved_route(
        request_body: dict[str, Any], *, resolved_route: dict[str, Any]
    ) -> tuple[dict[str, Any], Any]: ...

from types import FunctionType


_HOST_FUNCTION_NAMES = (
    "try_dispatch_codex_request",
    "_prepare_opencode_zen_direct_tools_mode",
    "_session_affinity_mod",
    "_stash_codex_nested_owner_consult",
    "_consult_codex_nested_session_owner",
    "_ensure_codex_nested_session_owner_pre_egress",
    "_finalize_nested_session_owner_lease",
    "_direct_adapter_http_error",
    "_direct_adapter_http_exception",
    "_direct_adapter_upstream_error_code",
)


def install(
    host_globals: dict[str, Any],
    *,
    publish_to_module: bool = False,
) -> None:
    """Rebind moved functions to *host_globals* for live lookup.

    Each named function's ``__globals__`` is replaced with the host module's
    live namespace dict, preserving monkeypatch compatibility. Production
    installation may also publish the rebound object to this module; secondary
    hosts receive isolated rebound copies without replacing the canonical
    production facade.
    """
    _mod = globals()
    host_globals.setdefault(
        "normalize_codex_collaboration_dispatch_body",
        normalize_codex_collaboration_dispatch_body,
    )
    host_globals.setdefault(
        "bind_codex_collaboration_tool_identities",
        bind_codex_collaboration_tool_identities,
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
# ── Extracted function ──────────────────────────────────────────────


def _prepare_opencode_zen_direct_tools_mode(
    request: Request,
    prepared_request_body: dict[str, Any],
    *,
    direct_adapter_model: Optional[str],
) -> dict[str, Any]:
    """D1-574: pre-alias tools-mode defaulting for direct OpenCode Zen models.

    Ensures litellm_metadata.opencode_zen_unsupported_tools_mode='drop' is
    set for supported direct OpenCode Zen models before the auto-agent alias
    route.  Only applies when the request body directly selects a supported
    OpenCode Zen model (not arbitrary aliases/candidates).  Explicit body
    metadata wins; absent header and no explicit mode injects 'drop' by
    default so supported direct dispatch no longer depends on the run-scoped
    x-aawm-opencode-zen-unsupported-tools-mode header; an explicitly supplied
    invalid/empty header value raises bounded 400.
    """
    if direct_adapter_model is None:
        return prepared_request_body

    header_value = request.headers.get(
        "x-aawm-opencode-zen-unsupported-tools-mode"
    )
    mode = header_value.strip() if isinstance(header_value, str) else "drop"

    existing_metadata = prepared_request_body.get("litellm_metadata")
    existing_mode = (
        existing_metadata.get("opencode_zen_unsupported_tools_mode")
        if isinstance(existing_metadata, dict)
        else None
    )
    if existing_mode is not None:
        return prepared_request_body

    if mode != "drop":
        from litellm.proxy._types import ProxyException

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
    meta = dict(prepared_request_body.get("litellm_metadata") or {})
    meta["opencode_zen_unsupported_tools_mode"] = "drop"
    prepared_request_body["litellm_metadata"] = meta
    return prepared_request_body


def _session_affinity_mod():
    """Lazy session_affinity import (safe under module rebinding / tests)."""
    import sys as _sys

    _sa = _sys.modules.get(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity"
    )
    if _sa is None:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity as _sa,
        )
    return _sa


async def _finalize_nested_session_owner_lease(request, response=None, *, exc=None):
    """Promote on success / release on failure for nested adapter egress."""
    _sa = _session_affinity_mod()
    return await _sa.finalize_request_session_owner_lease(
        request,
        response,
        exc=exc,
        failure_phase="session_owner_codex_nested_promote",
    )


def _stash_codex_nested_owner_consult(
    request,
    *,
    session_identity,
    owner_record,
    cache_key,
) -> None:
    """Expose consult-only owner state for compatible nested route choice."""
    state = getattr(request, "state", None)
    if state is None:
        return
    _sa = _session_affinity_mod()
    consult_record = owner_record if isinstance(owner_record, dict) else None
    consult_affinity = (
        _sa.owner_record_as_affinity_hint(
            consult_record,
            preserve_account_identity=True,
        )
        if consult_record is not None
        else None
    )
    setattr(state, "_aawm_session_owner_consult_identity", session_identity)
    setattr(state, "_aawm_session_owner_consult_cache_key", cache_key)
    setattr(state, "_aawm_session_owner_consult_record", consult_record)
    setattr(state, "_aawm_session_owner_consult_affinity", consult_affinity)


async def _consult_codex_nested_session_owner(
    *,
    request,
    prepared_request_body,
) -> None:
    """Early nested ownership consult only (no generic exact compare/reserve).

    Fail closed on durable-store errors. When an owned record exists, stash
    concrete owner affinity for route choice. Exact match/reserve happens only
    after each nested route resolves concrete provider/model/route attributes.
    """

    _sa = _session_affinity_mod()
    if _sa.request_session_owner_already_guarded(request):
        return
    session_identity = _sa.resolve_canonical_session_identity(
        request, prepared_request_body
    )
    if session_identity is None:
        return
    owner_record, cache_key, error = await _sa.get_session_owner_record(
        session_identity=session_identity
    )
    if error is not None:
        _sa.raise_session_owner_redispatch_required(
            session_identity=session_identity,
            failure_phase="session_owner_codex_nested_redis",
            guard=_sa.SessionOwnerGuardResult(
                decision=_sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                session_identity=session_identity,
                cache_key=cache_key,
                mismatch_reason=error,
                provenance=_sa.build_session_owner_provenance(
                    session_identity=session_identity,
                    decision="redispatch_required",
                    mismatch_reason=error,
                    cache_key=cache_key,
                ),
            ),
            request=request,
        )
    _stash_codex_nested_owner_consult(
        request,
        session_identity=session_identity,
        owner_record=owner_record,
        cache_key=cache_key,
    )


async def _ensure_codex_nested_session_owner_pre_egress(
    *,
    request,
    request_body,
    session_identity=None,
    provider,
    model,
    route_family,
    endpoint_contract: str = "openai_responses",
    state_format: str = "openai_responses",
    failure_phase: str = "session_owner_codex_nested_pre_egress",
) -> None:
    """Exact guard/reserve with concrete nested Codex attrs before provider send.

    Idempotent:
    - alias candidate_loop that already reserved concrete same-owner attrs is
      renewed in place (valid continuation)
    - generic ``codex_nested`` placeholders are upgraded to the concrete
      resolved identity before send
    - concrete mismatch against an existing owner raises redispatch_required
      before provider I/O
    """

    _sa = _session_affinity_mod()
    body = request_body if isinstance(request_body, dict) else {}
    existing = _sa.get_request_session_owner_lease(request)
    prior = (
        existing.attributes
        if existing is not None and isinstance(existing.attributes, dict)
        else None
    )
    prior_route = str((prior or {}).get("route_family") or "").strip().lower()
    prior_is_generic_placeholder = (not prior) or prior_route in {
        "",
        "codex_nested",
        "anthropic_nested",
    }

    account_identity = _sa.extract_account_identity_from_context(
        request=request,
        request_body=body,
    )
    consult_affinity = getattr(
        request.state,
        "_aawm_session_owner_consult_affinity",
        None,
    )
    if isinstance(consult_affinity, Mapping):
        hint_route_matches = (
            str(consult_affinity.get("provider") or "").strip().casefold()
            == str(provider or "").strip().casefold()
            and str(consult_affinity.get("model") or "").strip()
            == str(model or "").strip()
            and str(consult_affinity.get("route_family") or "")
            .strip()
            .casefold()
            == str(route_family or "").strip().casefold()
        )
        hint_account_keys = {
            "account_label": ("account_label", "codex_oauth_account_label"),
            "account_hash": ("account_hash", "codex_oauth_account_hash"),
            "account_lane": ("account_lane", "codex_oauth_lane_key"),
        }
        for account_key, source_keys in hint_account_keys.items():
            if not hint_route_matches and account_identity.get(account_key):
                continue
            for source_key in source_keys:
                if consult_affinity.get(source_key):
                    account_identity[account_key] = consult_affinity[source_key]
                    break
    concrete_attrs = _sa.build_session_owner_attributes(
        provider=provider,
        model=model,
        route_family=route_family,
        endpoint_contract=endpoint_contract,
        state_format=state_format,
        ingress="codex_nested_pre_egress",
        requested_model=body.get("model") if isinstance(body, dict) else None,
        extra=account_identity,
    )

    resolved_sid = (
        session_identity
        or (existing.session_identity if existing is not None else None)
        or _sa.resolve_canonical_session_identity(request, body)
    )

    if (
        existing is not None
        and existing.held_reservation
        and prior
        and not prior_is_generic_placeholder
    ):
        # Same-owner continuation (e.g. candidate_loop already reserved).
        await _sa.ensure_session_owner_guard_for_request(
            request=request,
            request_body=body,
            session_identity=resolved_sid,
            requested_attributes=prior,
            alias_model=str(model) if model is not None else None,
            require_exact_attributes=True,
            failure_phase=failure_phase,
        )
        return

    if existing is not None and existing.held_reservation and prior_is_generic_placeholder:
        _sa.refresh_request_session_owner_lease_attributes(request, concrete_attrs)

    await _sa.ensure_session_owner_guard_for_request(
        request=request,
        request_body=body,
        session_identity=resolved_sid,
        requested_attributes=concrete_attrs,
        alias_model=str(model) if model is not None else None,
        require_exact_attributes=True,
        failure_phase=failure_phase,
    )


def _direct_adapter_http_error(
    exc: Exception,
    *,
    adapter_label: str,
) -> HTTPException | None:
    """Translate a mapped direct-adapter provider failure for FastAPI.

    ``litellm.acompletion`` remaps provider failures to ``litellm`` exceptions.
    ``openai_proxy_route`` catches only ``HTTPException``, ``ProxyException`` and
    ``XaiOAuthIdentityMismatchError``, so an unhandled mapped exception escapes to
    Hypercorn as ``Error in ASGI Framework`` and the client receives a statusless
    500. Only the classes evidenced on the direct Alibaba and Z.AI routes are
    translated. Anything else keeps its existing behavior.

    A provider 429 stays a 429. Alibaba keeps the ALI-032 quota-versus-throttle
    split and its fixed sanitized messages. Z.AI keeps the provider's own
    sanitized message class because its business codes carry the reset semantics.
    A mapped timeout becomes 504 and a mapped connection/internal failure becomes
    502. Each returned error preserves provider attribution for downstream
    route logging and failure classification.

    ``provider_returned`` comes only from the adapter's ``handle_exception``
    marker, which accepts a chained response addressed to the real upstream
    endpoint. A mapped ``litellm`` exception's own ``response`` is synthetic and
    is never treated as evidence of an upstream reply.
    """

    import litellm

    provider_returned = getattr(exc, "_aawm_provider_returned", False) is True
    if isinstance(exc, litellm.RateLimitError):
        if adapter_label == "Alibaba Token Plan":
            upstream_code = _direct_adapter_upstream_error_code(exc)
            if upstream_code == "insufficient_quota":
                openai_code = "insufficient_quota"
                message = "Alibaba Token Plan quota is exhausted."
            else:
                openai_code = "rate_limit_exceeded"
                message = "Alibaba Token Plan rate limit exceeded."
        else:
            openai_code = "rate_limit_exceeded"
            message = f"{adapter_label} rate limit exceeded."
        return _direct_adapter_http_exception(
            exc,
            status_code=429,
            error_type="rate_limit_error",
            openai_code=openai_code,
            message=message,
            provider_returned=provider_returned,
        )
    if isinstance(exc, litellm.Timeout):
        return _direct_adapter_http_exception(
            exc,
            status_code=504,
            error_type="timeout_error",
            openai_code="upstream_timeout",
            message=f"{adapter_label} request timed out.",
            provider_returned=provider_returned,
        )
    if isinstance(exc, (litellm.InternalServerError, litellm.APIConnectionError)):
        # ``InternalServerError`` means the provider replied with a 5xx; it
        # is not evidence of a connection failure. ``APIConnectionError`` is
        # the class with no upstream response. Keep one neutral client
        # classification for both and let ``provider_returned`` carry the
        # distinction for route logging.
        return _direct_adapter_http_exception(
            exc,
            status_code=502,
            error_type="upstream_error",
            openai_code="upstream_error",
            message=f"{adapter_label} upstream request failed.",
            provider_returned=provider_returned,
        )
    return None


def _direct_adapter_http_exception(
    exc: Exception,
    *,
    status_code: int,
    error_type: str,
    openai_code: str,
    message: str,
    provider_returned: bool,
) -> HTTPException:
    """Build a sanitized client error that keeps provider attribution."""

    http_exc = HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "message": message,
                "type": error_type,
                "code": openai_code,
            },
            "provider_returned": provider_returned,
            "attempted_provider_call": True,
        },
    )
    # ``openai_proxy_route`` reads these from the exception first and the
    # detail mapping second. Set both so the translated error keeps the same
    # provider-return and attempt evidence the original carried.
    http_exc.attempted_provider_call = True
    http_exc._aawm_provider_returned = provider_returned
    for field in (
        "_aawm_zai_reset_after_seconds",
        "_aawm_zai_business_code",
    ):
        if hasattr(exc, field):
            setattr(http_exc, field, getattr(exc, field))
    return http_exc


def _direct_adapter_upstream_error_code(exc: Exception) -> str | None:
    """Read ``error.code`` from the real upstream 429 on the exception chain.

    ``litellm.RateLimitError.response`` is a synthetic Vertex AI response. The
    real provider response survives only on ``__cause__``/``__context__``.
    """

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        body = getattr(response, "text", None) if response is not None else None
        if getattr(response, "status_code", None) == 429 and isinstance(body, str):
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            error = parsed.get("error") if isinstance(parsed, dict) else None
            if isinstance(error, dict) and isinstance(error.get("code"), str):
                return error["code"]
        current = current.__cause__ or current.__context__
    return None


async def try_dispatch_codex_request(  # noqa: PLR0915
    *,
    endpoint: str,
    request: Request,
    request_body: dict[str, Any],
    prepared_request_body: dict[str, Any],
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    target_url: str,
    api_key: Optional[str],
    forward_headers: bool,
) -> Optional[Response]:
    """Attempt to dispatch a Codex responses request to an adapter route.

    Returns the dispatched ``Response`` when a supported Codex/AAWM adapter
    path matches, or ``None`` when no adapter matched so the caller can fall
    through to the default pass-through path.

    This is a behavior-preserving extraction of the ``elif
    is_codex_responses_request:`` block inside
    ``BaseOpenAIPassThroughHandler._base_openai_pass_through_handler``.
    """
    import litellm

    codex_collaboration_identities = []
    try:
        normalized_request_body = normalize_codex_collaboration_dispatch_body(
            prepared_request_body,
            identity_collector=codex_collaboration_identities,
            request=request,
        )
    except Exception as exc:
        # Normalization is pre-egress and may fail before the route guard's
        # normal exception finalizer runs. Release any inherited reservation.
        _sa = _session_affinity_mod()
        await _sa.finalize_request_session_owner_lease(
            request=request,
            exc=exc,
            failure_phase="codex_collaboration_dispatch_preflight",
            raise_on_promote_failure=False,
        )
        raise
    bind_codex_collaboration_tool_identities(
        request,
        codex_collaboration_identities,
    )
    if normalized_request_body is not prepared_request_body:
        prepared_request_body.clear()
        prepared_request_body.update(normalized_request_body)
        _safe_set_request_parsed_body(request, prepared_request_body)

    # D1-612: early nested ownership is consult-only. Do not exact-compare a
    # concrete owner against generic openai/<inbound>/codex_nested. Concrete
    # guard/reserve runs after each nested route resolves and before send.
    _sa = _session_affinity_mod()
    await _consult_codex_nested_session_owner(
        request=request,
        prepared_request_body=prepared_request_body,
    )
    _sid = _sa.resolve_canonical_session_identity(request, prepared_request_body)

    opencode_zen_adapter_model = _resolve_codex_opencode_zen_adapter_model(
        prepared_request_body,
        endpoint=endpoint,
    )
    prepared_request_body = _prepare_opencode_zen_direct_tools_mode(
        request,
        prepared_request_body,
        direct_adapter_model=opencode_zen_adapter_model,
    )

    try:
        codex_auto_agent_alias = _resolve_codex_auto_agent_alias_model(
            prepared_request_body,
            endpoint=endpoint,
            request=request,
        )
    except TypeError:
        # Host/test stubs may omit the request kwarg.
        codex_auto_agent_alias = _resolve_codex_auto_agent_alias_model(
            prepared_request_body,
            endpoint=endpoint,
        )
    from fastapi import HTTPException

    from litellm.proxy.common_utils.http_parsing_utils import (
        _safe_get_request_headers,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.alpha_probe_control import (
        ALPHA_PROBE_PLAN_HEADER,
        ALPHA_OVERLOAD_PROBE_PLAN_HEADER,
        resolve_alpha_probe_control,
        resolve_alpha_overload_probe,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.audit_build import (
        _codex_auto_agent_request_has_continuation_state,
    )

    # Resolve the control before removing its header from the request-local
    # forwarding cache. Non-alias Codex routes still need the server-only
    # header removed before their pass-through path runs.
    # The ownership consult is intentionally read-only here: any consulted
    # owned-record evidence is part of the one-time freshness classification.
    alpha_probe_control = (
        resolve_alpha_probe_control(
            request,
            user_api_key_dict=user_api_key_dict,
        )
        if codex_auto_agent_alias is not None
        else None
    )
    resolve_alpha_overload_probe(
        request,
        user_api_key_dict=user_api_key_dict,
        request_body=prepared_request_body,
        session_identity=_sid,
    )

    # _safe_get_request_headers caches the forwarding map on request state.
    # Replace that map without mutating the caller's body or raw Starlette
    # scope, so no Codex route can forward the server-only control header.
    alpha_probe_headers = _safe_get_request_headers(request)
    alpha_probe_state = getattr(request, "state", None)
    if alpha_probe_state is None or not isinstance(alpha_probe_headers, dict):
        raise HTTPException(
            status_code=503,
            detail={
                "error": "alpha_probe_request_state_unavailable",
                "message": "alpha probe request state unavailable",
            },
        )
    setattr(
        alpha_probe_state,
        "_cached_headers",
        {
            key: value
            for key, value in alpha_probe_headers.items()
            if not (
                isinstance(key, str)
                and key.casefold()
                in {
                    ALPHA_PROBE_PLAN_HEADER.casefold(),
                    ALPHA_OVERLOAD_PROBE_PLAN_HEADER.casefold(),
                }
            )
        },
    )

    if codex_auto_agent_alias is not None:
        if alpha_probe_control is not None:
            alpha_probe_rejection_reason: Optional[str] = None
            if _codex_auto_agent_request_has_continuation_state(
                prepared_request_body
            ):
                alpha_probe_rejection_reason = "non_fresh_or_bound_body"
            elif _sa.request_session_owner_already_guarded(request):
                alpha_probe_rejection_reason = "session_owner_guarded"
            elif _sa.get_request_session_owner_lease(request) is not None:
                alpha_probe_rejection_reason = "session_owner_lease"
            elif _sa.request_has_effective_session_identity(request):
                alpha_probe_rejection_reason = "effective_session_identity"
            else:
                request_state = getattr(request, "state", None)
                consult_identity = getattr(
                    request_state,
                    "_aawm_session_owner_consult_identity",
                    None,
                )
                consult_cache_key = getattr(
                    request_state,
                    "_aawm_session_owner_consult_cache_key",
                    None,
                )
                consult_record = getattr(
                    request_state,
                    "_aawm_session_owner_consult_record",
                    None,
                )
                expected_cache_key = (
                    _sa.build_aawm_alias_routing_session_owner_cache_key(
                        session_identity=_sid
                    )
                    if _sid is not None
                    else None
                )
                consulted_owner_id = (
                    _sa._clean_optional_str(consult_record.get("owner"))
                    if isinstance(consult_record, dict)
                    else None
                )
                consulted_owned_thread = (
                    _sid is not None
                    and consult_identity == _sid
                    and consult_cache_key == expected_cache_key
                    and isinstance(consult_record, dict)
                    and _sa._record_state(consult_record) == "owned"
                    and consulted_owner_id is not None
                )
                if consulted_owned_thread:
                    alpha_probe_rejection_reason = "session_owner_consult_owned"

            if alpha_probe_rejection_reason is not None:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "alpha_probe_requires_fresh_unbound_request",
                        "message": (
                            "alpha probe requires a fresh, unbound Codex "
                            "auto-agent request"
                        ),
                        "reason": alpha_probe_rejection_reason,
                    },
                )

        is_codex_auto_review_alias = (
            isinstance(codex_auto_agent_alias, str)
            and codex_auto_agent_alias.strip().casefold()
            in {
                "codex-auto-review",
                "auto-review",
                "chatgpt/codex-auto-review",
            }
        )
        if is_codex_auto_review_alias:
            prepared_request_body = (
                _apply_codex_auto_review_decision_shaping_to_request_body(
                    prepared_request_body,
                    alias=codex_auto_agent_alias,
                )
            )
        else:
            (
                prepared_request_body,
                _codex_auto_agent_guidance_changes,
            ) = _apply_codex_auto_agent_prevention_guidance_to_request_body(
                prepared_request_body
            )
            (
                prepared_request_body,
                _codex_read_guidance_changes,
            ) = _apply_aawm_read_agent_guidance_to_request_body(
                prepared_request_body,
                target_field="instructions",
            )
        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)
        return await _handle_codex_auto_agent_alias_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            prepared_request_body=prepared_request_body,
            target_url=target_url,
            api_key=api_key,
            forward_headers=forward_headers,
            canonical_alias=codex_auto_agent_alias,
        )

    def _attach_direct_selected_route_metadata(
        body: Any,
        *,
        provider: str,
        model: str,
        route_family: str,
    ) -> Any:
        """Attach concrete selected-route identity for direct adapter dispatch."""
        if not isinstance(body, dict):
            return body
        metadata = body.get("litellm_metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            body["litellm_metadata"] = metadata
        metadata["codex_auto_agent_selected_provider"] = provider
        metadata["codex_auto_agent_selected_model"] = model
        metadata["codex_auto_agent_selected_route_family"] = route_family
        return body

    cursor_agent_adapter_model = _resolve_codex_cursor_agent_adapter_model(
        prepared_request_body,
        endpoint=endpoint,
    )
    if cursor_agent_adapter_model is not None:
        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        prepared_request_body = _attach_direct_selected_route_metadata(
            prepared_request_body,
            provider="cursor_agent",
            model=cursor_agent_adapter_model,
            route_family="codex_cursor_agent_aiserver_adapter",
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)

        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="cursor_agent",
            model=cursor_agent_adapter_model,
            route_family="codex_cursor_agent_aiserver_adapter",
        )
        try:
            from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
                codex_candidate_calls as _cursor_candidate_calls,
            )

            _resp = await _cursor_candidate_calls._perform_codex_auto_agent_alias_candidate_request(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                candidate={
                    "provider": "cursor_agent",
                    "model": cursor_agent_adapter_model,
                    "route_family": "codex_cursor_agent_aiserver_adapter",
                },
                candidate_body=prepared_request_body,
                target_url=target_url,
                api_key=api_key,
                forward_headers=forward_headers,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            raise
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    opencode_go_adapter_model = _resolve_codex_opencode_go_adapter_model(
        prepared_request_body,
        endpoint=endpoint,
    )
    if opencode_go_adapter_model is not None:
        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)

        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="opencode_go",
            model=opencode_go_adapter_model,
            route_family="codex_opencode_go_adapter",
        )
        try:
            _resp = await _handle_codex_opencode_go_adapter_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                prepared_request_body=prepared_request_body,
                adapter_model=opencode_go_adapter_model,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            raise
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    nous_adapter_model = _resolve_codex_nous_chat_completions_adapter_model(
        prepared_request_body,
        endpoint=endpoint,
    )
    if nous_adapter_model is not None:
        from litellm.proxy.pass_through_endpoints.aawm_request_policy.observability_metadata import (
            _merge_litellm_metadata,
        )

        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        canonical_thread_id = (
            _sa.get_request_codex_memory_consolidation_base_session_identity(request)
            or _sid
        )
        attribution_fields = {
            "codex_adapter_original_model": prepared_request_body.get("model")
        }
        if canonical_thread_id is not None:
            attribution_fields["canonical_thread_id"] = canonical_thread_id
        prepared_request_body = _merge_litellm_metadata(
            prepared_request_body,
            extra_fields=attribution_fields,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)

        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="nous",
            model=nous_adapter_model,
            route_family="codex_nous_chat_completions_adapter",
        )
        try:
            _resp = await _handle_codex_nous_chat_completions_adapter_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                prepared_request_body=prepared_request_body,
                adapter_model=nous_adapter_model,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            raise
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    if opencode_zen_adapter_model is not None:
        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)

        # Concrete pre-egress reserve after opencode_zen route resolution.
        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="opencode_zen",
            model=opencode_zen_adapter_model,
            route_family="codex_opencode_zen_adapter",
        )
        try:
            _resp = await _handle_codex_opencode_zen_adapter_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                prepared_request_body=prepared_request_body,
                adapter_model=opencode_zen_adapter_model,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            raise
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    kimi_code_adapter_model = _resolve_codex_kimi_chat_completions_adapter_model(
        prepared_request_body,
        endpoint=endpoint,
    )
    if kimi_code_adapter_model is not None:
        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)
        prepared_request_body = _attach_direct_selected_route_metadata(
            prepared_request_body,
            provider="kimi_code",
            model=kimi_code_adapter_model,
            route_family="codex_kimi_chat_completions_adapter",
        )

        # Concrete pre-egress reserve after kimi route resolution.
        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="kimi_code",
            model=kimi_code_adapter_model,
            route_family="codex_kimi_chat_completions_adapter",
        )
        try:
            _resp = await _handle_codex_kimi_chat_completions_adapter_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                prepared_request_body=prepared_request_body,
                adapter_model=kimi_code_adapter_model,
                validator_request_body=request_body,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            raise
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    alibaba_token_plan_adapter_model = _resolve_codex_alibaba_token_plan_adapter_model(
        prepared_request_body,
        endpoint=endpoint,
    )
    if alibaba_token_plan_adapter_model is not None:
        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)
        prepared_request_body = _attach_direct_selected_route_metadata(
            prepared_request_body,
            provider="alibaba_token_plan",
            model=alibaba_token_plan_adapter_model,
            route_family="codex_alibaba_token_plan_chat_completions_adapter",
        )
        canonical_thread_id = (
            _sa.get_request_codex_memory_consolidation_base_session_identity(request)
            or _sid
        )
        if canonical_thread_id is not None:
            from litellm.proxy.pass_through_endpoints.aawm_request_policy.observability_metadata import (
                _merge_litellm_metadata,
            )

            prepared_request_body = _merge_litellm_metadata(
                prepared_request_body,
                extra_fields={
                    "canonical_thread_id": canonical_thread_id,
                    "session_id": canonical_thread_id,
                },
            )
            if prepared_request_body is not request_body:
                _safe_set_request_parsed_body(request, prepared_request_body)

        # Imported inside the rebound function so a tiny host dict still
        # reaches the real helper. A block happens before the pre-egress
        # reserve and does not fall through to another adapter.
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.selection import (
            alibaba_token_plan_direct_route_admission,
        )

        admission = await alibaba_token_plan_direct_route_admission(
            alibaba_token_plan_adapter_model
        )
        if not admission.get("admit", False):
            raise HTTPException(
                status_code=429,
                detail={
                    "error": {
                        "message": (
                            "Alibaba Token Plan direct route "
                            f"{alibaba_token_plan_adapter_model} is unavailable: "
                            f"{admission.get('reason')}."
                        ),
                        "type": "rate_limit_error",
                        "code": admission.get("reason"),
                        "provider": "alibaba_token_plan",
                        "model": alibaba_token_plan_adapter_model,
                    },
                    "provider": "alibaba_token_plan",
                    "model": alibaba_token_plan_adapter_model,
                    "reason": admission.get("reason"),
                    "subscription_identity": admission.get(
                        "subscription_identity"
                    ),
                },
            )

        # Concrete pre-egress reserve after alibaba route resolution.
        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="alibaba_token_plan",
            model=alibaba_token_plan_adapter_model,
            route_family="codex_alibaba_token_plan_chat_completions_adapter",
        )
        try:
            _resp = await _handle_codex_alibaba_token_plan_adapter_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                prepared_request_body=prepared_request_body,
                adapter_model=alibaba_token_plan_adapter_model,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            _http_exc = _direct_adapter_http_error(
                _exc, adapter_label="Alibaba Token Plan"
            )
            if _http_exc is None:
                raise
            raise _http_exc from _exc
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    zai_coding_plan_adapter_model = _resolve_codex_zai_coding_plan_adapter_model(
        prepared_request_body,
        endpoint=endpoint,
    )
    if zai_coding_plan_adapter_model is not None:
        from litellm.proxy.pass_through_endpoints.aawm_request_policy.observability_metadata import (
            _merge_litellm_metadata,
        )

        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        canonical_thread_id = (
            _sa.get_request_codex_memory_consolidation_base_session_identity(request)
            or _sid
        )
        if canonical_thread_id is not None:
            prepared_request_body = _merge_litellm_metadata(
                prepared_request_body,
                extra_fields={"canonical_thread_id": canonical_thread_id},
            )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)

        # Concrete pre-egress reserve after coding-plan route resolution.
        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="zai_coding_plan",
            model=zai_coding_plan_adapter_model,
            route_family="codex_zai_coding_plan_chat_completions_adapter",
        )
        try:
            _resp = await _handle_codex_zai_coding_plan_adapter_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                prepared_request_body=prepared_request_body,
                adapter_model=zai_coding_plan_adapter_model,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            _http_exc = _direct_adapter_http_error(
                _exc, adapter_label="Z.AI Coding Plan"
            )
            if _http_exc is None:
                raise
            raise _http_exc from _exc
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    resolve_nvidia = globals().get("_resolve_codex_nvidia_completion_adapter_model")
    nvidia_adapter_model = (
        resolve_nvidia(prepared_request_body, endpoint=endpoint)
        if callable(resolve_nvidia)
        else None
    )
    if nvidia_adapter_model is not None:
        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)

        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="nvidia",
            model=nvidia_adapter_model,
            route_family="codex_nvidia_completion_adapter",
        )
        try:
            _resp = await _handle_codex_nvidia_completion_adapter_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                prepared_request_body=prepared_request_body,
                adapter_model=nvidia_adapter_model,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            raise
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    reserved_openrouter_model = None
    requested_model = (
        prepared_request_body.get("model")
        if isinstance(prepared_request_body, dict)
        else None
    )
    if isinstance(requested_model, str) and requested_model.strip():
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
            is_reserved_openrouter_nvidia_nemotron_free_model,
        )

        if is_reserved_openrouter_nvidia_nemotron_free_model(requested_model):
            reserved_openrouter_model = requested_model.strip()
            if reserved_openrouter_model.casefold().startswith("openrouter/"):
                reserved_openrouter_model = reserved_openrouter_model.split("/", 1)[1]
    if reserved_openrouter_model:
        from litellm.proxy.pass_through_endpoints.providers.openrouter.runtime import (
            OpenRouterMissingHandlerError,
        )
        openrouter_handler = globals().get(
            "_perform_codex_auto_agent_openrouter_responses_request"
        )
        if not callable(openrouter_handler):
            raise OpenRouterMissingHandlerError(ingress_model=requested_model)

        if prepared_request_body.get("model") != reserved_openrouter_model:
            prepared_request_body = dict(prepared_request_body)
            prepared_request_body["model"] = reserved_openrouter_model

        prepared_request_body = _prepare_request_body_for_passthrough_observability(
            request=request,
            request_body=prepared_request_body,
        )
        if prepared_request_body is not request_body:
            _safe_set_request_parsed_body(request, prepared_request_body)

        await _ensure_codex_nested_session_owner_pre_egress(
            request=request,
            request_body=prepared_request_body,
            session_identity=_sid,
            provider="openrouter",
            model=reserved_openrouter_model,
            route_family=CODEX_AUTO_AGENT_OPENROUTER_RESPONSES_ROUTE_FAMILY,
        )
        try:
            _resp = await openrouter_handler(
                endpoint=endpoint,
                request=request,
                user_api_key_dict=user_api_key_dict,
                adapter_model=reserved_openrouter_model,
                request_body=prepared_request_body,
            )
        except Exception as _exc:
            await _finalize_nested_session_owner_lease(request, exc=_exc)
            raise
        await _finalize_nested_session_owner_lease(request, _resp)
        return _resp

    # No adapter matched -- apply direct-model reasoning effort normalization,
    # then compile the exact OpenAI wire body before falling through.
    direct_model = prepared_request_body.get("model")
    if isinstance(direct_model, str) and direct_model:
        (
            normalized_request_body,
            _direct_reasoning_effort_metadata,
        ) = _normalize_codex_reasoning_effort_for_resolved_route(
            prepared_request_body,
            resolved_route={
                "provider": litellm.LlmProviders.OPENAI.value,
                "model": direct_model,
                "route_family": "codex_responses",
            },
        )
        if normalized_request_body is not prepared_request_body:
            prepared_request_body.clear()
            prepared_request_body.update(normalized_request_body)

    return None
