"""Wave 7 owner: BaseOpenAIPassThroughHandler extraction.

Behavior-preserving extraction of the ``BaseOpenAIPassThroughHandler`` class
from ``llm_passthrough_endpoints.py`` (god module, lines 8979-9297).

Defines:
- ``OpenAIPassThroughHandlerRuntime``: frozen typed dependency bundle for all
  host callbacks consumed by the handler methods.
- ``BaseOpenAIPassThroughHandler``: facade class with identical static-method
  API.  Pure utility methods (``_join_url_paths``,
  ``_normalize_endpoint_for_target``) are self-contained; DI-dependent methods
  delegate through the class-level ``_runtime``.
- ``build_runtime_from_host``: lazy factory that imports the god module ONLY
  when called (never at module scope).

Do NOT import ``llm_passthrough_endpoints`` at module scope.
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    ClassVar,
    Optional,
    Union,
)

import httpx
from fastapi import HTTPException
from starlette.responses import StreamingResponse

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.aawm_session_history.waits import (
    record_responses_terminal_delivery,
)
from litellm.llms.xai.route_descriptors import (
    GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
    GROK_NATIVE_OAUTH_ROUTE_FAMILY,
    XAI_OAUTH_CREDENTIAL_FAMILY,
    XAI_OAUTH_ROUTE_FAMILY,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
    bind_codex_collaboration_tool_identities,
    normalize_codex_collaboration_dispatch_body,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.deferred_success import (
    finalize_deferred_failure,
    finalize_deferred_success,
)
from litellm.proxy.pass_through_endpoints.aawm_text_watermark.config import (
    load_text_watermark_config,
)
from litellm.proxy.pass_through_endpoints.aawm_text_watermark.policy import (
    apply_request_watermark_intake,
)

if TYPE_CHECKING:
    from fastapi import Request, Response

    from litellm.proxy._types import UserAPIKeyAuth


def _managed_xai_credential_error() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={
            "error": {
                "message": "A managed xAI OAuth credential is unavailable.",
                "type": "authentication_error",
                "code": "xai_oauth_credential_unavailable",
            },
            "failure_phase": "credential_readiness",
            "attempted_provider_call": False,
        },
    )


def _watermark_endpoint_from_path(*parts: Any) -> str:
    combined = " ".join(
        str(part or "") for part in parts if part is not None
    ).lower()
    if "chat/completions" in combined or "chat_completions" in combined:
        return "chat_completions"
    return "responses"


def _get_runtime_text_watermark_config() -> Any:
    payload = None
    try:
        from litellm.proxy.proxy_server import general_settings as _gs

        if isinstance(_gs, dict):
            payload = _gs.get("openai_passthrough_text_watermark")
        else:
            payload = getattr(_gs, "openai_passthrough_text_watermark", None)
    except Exception:
        payload = None
    return load_text_watermark_config(payload)


def _identity_codex_tool_adapter(
    request_body: dict[str, Any],
) -> tuple[dict[str, Any], list[Any]]:
    return request_body, []


def _identity_codex_adapter_model_resolver(
    request_body: dict[str, Any],
    *,
    endpoint: str,
) -> Optional[str]:
    return None


def _direct_responses_go_model_after_alias(
    request_body: Any,
    *,
    alias_resolved: bool,
    codex_dispatch_entered: bool,
) -> Optional[str]:
    """Return a bare Go model for a direct Responses claim.

    Alias resolution has already run. Codex-authenticated requests enter
    ``try_dispatch_codex_request``, which performs the same check. This path
    covers every other Responses request, including ordinary API keys, and
    does not consult Codex authentication or inventory classification. Bare
    catalog ids and foreign namespaces stay unclaimed. A claimed empty or
    unsupported suffix raises before any provider call.
    """

    if alias_resolved or codex_dispatch_entered:
        return None
    if not isinstance(request_body, dict):
        return None
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.model_resolution import (
        _opencode_go_direct_model_or_reject,
    )

    return _opencode_go_direct_model_or_reject(request_body.get("model"))


# ---------------------------------------------------------------------------
# Typed runtime / dependency bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenAIPassThroughHandlerRuntime:
    """Immutable bundle of every host callback the handler class needs.

    Construction is deferred to ``build_runtime_from_host`` so the god module
    is never imported at module scope.
    """

    # -- xAI / Grok request preparation ------------------------------------
    prepare_oa_xai_passthrough_request_fn: Callable[
        ..., Awaitable[tuple[bool, Optional[str], Optional[str]]]
    ]
    is_openai_responses_endpoint_fn: Callable[[str], bool]
    to_xai_native_passthrough_model_fn: Callable[[Any], str]
    get_openai_passthrough_route_family_fn: Callable[[str], str]
    merge_litellm_metadata_fn: Callable[..., dict[str, Any]]
    prepare_grok_native_oauth_passthrough_request_fn: Callable[
        ..., Awaitable[tuple[bool, Optional[str], dict[str, Any], dict[str, Any]]]
    ]
    join_grok_passthrough_url_fn: Callable[..., str]

    # -- Codex dispatch chain ----------------------------------------------
    request_uses_codex_native_auth_fn: Callable[["Request"], bool]
    resolve_codex_auto_agent_alias_model_fn: Callable[
        ..., Optional[str]
    ]
    resolve_auto_agent_alias_route_host_attribution_fn: Callable[
        ["Request"], Awaitable[dict[str, Optional[str]]]
    ]
    add_route_family_logging_metadata_fn: Callable[
        [dict[str, Any], str], dict[str, Any]
    ]
    apply_codex_tool_description_patches_fn: Callable[
        [dict[str, Any]], tuple[dict[str, Any], Any]
    ]
    drop_unsupported_codex_hosted_tools_fn: Callable[
        [dict[str, Any]], tuple[dict[str, Any], Any]
    ]
    drop_unsupported_codex_request_params_fn: Callable[
        [dict[str, Any]], tuple[dict[str, Any], Any]
    ]
    drop_unsupported_codex_input_items_fn: Callable[
        [dict[str, Any]], tuple[dict[str, Any], Any]
    ]
    is_oa_xai_request_body_fn: Callable[[dict[str, Any]], bool]
    is_grok_native_oauth_request_body_fn: Callable[[dict[str, Any]], bool]
    drop_tool_choice_without_tools_fn: Callable[
        [dict[str, Any]], tuple[dict[str, Any], Any]
    ]
    add_codex_request_breakout_logging_metadata_fn: Callable[
        [dict[str, Any]], dict[str, Any]
    ]

    # -- Observability / request body --------------------------------------
    prepare_request_body_for_passthrough_observability_fn: Callable[
        ..., dict[str, Any]
    ]
    safe_set_request_parsed_body_fn: Callable[..., None]
    get_request_body_fn: Callable[..., Awaitable[dict[str, Any]]]

    # -- Pass-through infrastructure ---------------------------------------
    create_pass_through_route_fn: Callable[..., Any]
    try_dispatch_codex_request_fn: Callable[
        ..., Awaitable[Optional["Response"]]
    ]
    validate_codex_auto_agent_responses_payload_fn: Callable[
        ..., Awaitable["Response"]
    ]

    # -- Route checks ------------------------------------------------------
    is_assistants_api_request_fn: Callable[["Request"], bool]

    # -- Direct managed xAI tool adaptation --------------------------------
    adapt_codex_custom_tools_to_functions_fn: Callable[
        [dict[str, Any]], tuple[dict[str, Any], Any]
    ] = _identity_codex_tool_adapter
    adapt_codex_namespace_tools_to_functions_fn: Callable[
        [dict[str, Any]], tuple[dict[str, Any], Any]
    ] = _identity_codex_tool_adapter
    # -- Direct Codex Kimi model resolution -------------------------------
    resolve_codex_kimi_chat_completions_adapter_model_fn: Callable[
        ..., Optional[str]
    ] = _identity_codex_adapter_model_resolver


# ---------------------------------------------------------------------------
# Facade class (identical static-method API to the god-module original)
# ---------------------------------------------------------------------------


class BaseOpenAIPassThroughHandler:
    """Drop-in replacement for the god-module ``BaseOpenAIPassThroughHandler``.

    Pure utility methods are self-contained.  DI-dependent methods read
    ``_runtime``; call ``install_runtime`` (or ``build_runtime_from_host``)
    before invoking them.
    """

    _runtime: ClassVar[Optional[OpenAIPassThroughHandlerRuntime]] = None

    @classmethod
    def _get_runtime(cls) -> OpenAIPassThroughHandlerRuntime:
        rt = cls._runtime
        if rt is None:
            raise RuntimeError(
                "BaseOpenAIPassThroughHandler._runtime is not configured. "
                "Call install_runtime() or build_runtime_from_host() first."
            )
        return rt

    # -- Pure utility methods (no DI needed) --------------------------------

    @staticmethod
    def _join_url_paths(
        base_url: httpx.URL,
        path: str,
        custom_llm_provider: Union[litellm.LlmProviders, str],
    ) -> str:
        """Properly joins a base URL with a path, preserving any existing
        path in the base URL."""
        if not base_url.path or base_url.path == "/":
            joined_path_str = str(base_url.copy_with(path=path))
        else:
            base_path = base_url.path.rstrip("/")
            clean_path = path.lstrip("/")
            full_path = f"{base_path}/{clean_path}"
            joined_path_str = str(base_url.copy_with(path=full_path))

        if (
            custom_llm_provider == litellm.LlmProviders.OPENAI
            and "/v1/" not in joined_path_str
        ):
            joined_path_str = joined_path_str.replace(
                "api.openai.com/", "api.openai.com/v1/"
            )

        return joined_path_str

    @staticmethod
    def _normalize_endpoint_for_target(
        endpoint: str, base_target_url: str
    ) -> str:
        normalized_endpoint = httpx.URL(endpoint).path
        if not normalized_endpoint.startswith("/"):
            normalized_endpoint = "/" + normalized_endpoint

        base_url = httpx.URL(base_target_url)
        if (
            base_url.host
            and "chatgpt.com" in base_url.host
            and base_url.path.rstrip("/") == "/backend-api/codex"
            and normalized_endpoint.startswith("/v1/")
        ):
            return normalized_endpoint[len("/v1"):]
        if base_url.path.rstrip("/") == "/v1" and normalized_endpoint.startswith(
            "/v1/"
        ):
            return normalized_endpoint[len("/v1"):]
        return normalized_endpoint

    # -- DI-dependent utility methods ---------------------------------------

    @staticmethod
    def _append_openai_beta_header(
        headers: dict, request: "Request"
    ) -> dict:
        """Appends the OpenAI-Beta header if the request is an OpenAI
        Assistants API request."""
        rt = BaseOpenAIPassThroughHandler._get_runtime()
        if rt.is_assistants_api_request_fn(request) is True and "OpenAI-Beta" not in headers:
            headers["OpenAI-Beta"] = "assistants=v2"
        return headers

    @staticmethod
    def _assemble_headers(
        api_key: Optional[str],
        request: "Request",
        extra_headers: Optional[dict] = None,
        credential_family: Optional[str] = None,
    ) -> dict:
        base_headers: dict[str, str] = {}
        if api_key is not None:
            base_headers["authorization"] = "Bearer {}".format(api_key)
            if credential_family == litellm.LlmProviders.AZURE:
                base_headers["api-key"] = "{}".format(api_key)
        if extra_headers is not None:
            base_headers.update(extra_headers)
        return BaseOpenAIPassThroughHandler._append_openai_beta_header(
            headers=base_headers,
            request=request,
        )

    @staticmethod
    def _assemble_xai_oauth_headers(
        api_key: Optional[str],
        request: "Request",
        extra_headers: Optional[dict] = None,
    ) -> dict:
        """Build managed xAI headers with bearer auth only."""
        base_headers: dict[str, str] = {}
        if api_key is not None:
            base_headers["authorization"] = f"Bearer {api_key}"
        if extra_headers is not None:
            for key, value in extra_headers.items():
                if str(key).lower() in {
                    "authorization",
                    "api-key",
                    "x-api-key",
                }:
                    continue
                base_headers[key] = value
        return BaseOpenAIPassThroughHandler._append_openai_beta_header(
            headers=base_headers,
            request=request,
        )

    # -- Async preparation methods ------------------------------------------

    @staticmethod
    async def _prepare_openai_oa_xai_context(
        *,
        endpoint: str,
        request: "Request",
        request_body: dict[str, Any],
    ) -> Optional[tuple[str, str, dict[str, Any], str]]:
        rt = BaseOpenAIPassThroughHandler._get_runtime()
        try:
            prepared, oa_xai_api_base, oa_xai_api_key = (
                await rt.prepare_oa_xai_passthrough_request_fn(
                    request_body,
                    request=request,
                    sanitize_responses_request=rt.is_openai_responses_endpoint_fn(
                        endpoint
                    ),
                )
            )
        except ValueError as exc:
            from litellm.proxy.pass_through_endpoints.providers.common import (
                _is_xai_oauth_credential_readiness_failure,
            )

            if not _is_xai_oauth_credential_readiness_failure(exc):
                raise
            raise _managed_xai_credential_error() from None
        if not prepared:
            return None
        if oa_xai_api_base is None or oa_xai_api_key is None:
            raise _managed_xai_credential_error()

        request_body["model"] = rt.to_xai_native_passthrough_model_fn(
            request_body.get("model")
        )
        openai_route_family = rt.get_openai_passthrough_route_family_fn(
            endpoint
        )
        encoded_endpoint = (
            BaseOpenAIPassThroughHandler._normalize_endpoint_for_target(
                endpoint=endpoint,
                base_target_url=oa_xai_api_base,
            )
        )
        updated_url = BaseOpenAIPassThroughHandler._join_url_paths(
            base_url=httpx.URL(oa_xai_api_base),
            path=encoded_endpoint,
            custom_llm_provider=litellm.LlmProviders.XAI,
        )
        prepared_request_body = rt.merge_litellm_metadata_fn(
            request_body,
            tags_to_add=[
                f"openai-passthrough-route:{openai_route_family}",
            ],
            extra_fields={
                "openai_passthrough_route_family": openai_route_family,
            },
        )
        return (
            oa_xai_api_base,
            oa_xai_api_key,
            prepared_request_body,
            updated_url,
        )

    @staticmethod
    async def _prepare_openai_grok_native_oauth_context(
        *,
        endpoint: str,
        request: "Request",
        request_body: dict[str, Any],
        extra_headers: Optional[dict],
    ) -> Optional[tuple[str, dict[str, Any], dict[str, Any], str]]:
        rt = BaseOpenAIPassThroughHandler._get_runtime()
        (
            prepared_grok_native,
            grok_target_base_url,
            grok_headers,
            grok_prepared_body,
        ) = await rt.prepare_grok_native_oauth_passthrough_request_fn(
            request_body,
            request=request,
            tags_to_add=[
                "openai-grok-native-responses-adapter",
            ],
            extra_fields={
                "openai_passthrough_route_family": (
                    rt.get_openai_passthrough_route_family_fn(endpoint)
                ),
                "grok_native_entrypoint": "openai_responses",
            },
        )
        if not prepared_grok_native:
            return None
        if grok_target_base_url is None:
            raise Exception(
                "OpenAI passthrough requests for Grok native OAuth models "
                "require a Grok target base URL."
            )

        merged_headers = {
            **(extra_headers or {}),
            **grok_headers,
        }
        updated_url = rt.join_grok_passthrough_url_fn(
            base_target_url=grok_target_base_url,
            endpoint="/v1/responses",
        )
        return (
            grok_target_base_url,
            merged_headers,
            grok_prepared_body,
            updated_url,
        )

    # -- Main handler -------------------------------------------------------

    @staticmethod
    async def _base_openai_pass_through_handler(  # noqa: PLR0915
        endpoint: str,
        request: "Request",
        fastapi_response: "Response",
        user_api_key_dict: "UserAPIKeyAuth",
        base_target_url: str,
        api_key: Optional[str],
        custom_llm_provider: litellm.LlmProviders,
        extra_headers: Optional[dict] = None,
        credential_family: Optional[litellm.LlmProviders] = None,
        forward_headers: bool = False,
        direct_zai_coding_plan_request: bool = False,
        direct_nous_request: bool = False,
        direct_cursor_agent_request: bool = False,
        direct_alibaba_token_plan_request: bool = False,
    ):
        rt = BaseOpenAIPassThroughHandler._get_runtime()
        direct_nous_request = (
            direct_nous_request
            and custom_llm_provider == litellm.LlmProviders.OPENAI
        )
        direct_zai_coding_plan_request = (
            direct_zai_coding_plan_request
            and custom_llm_provider == litellm.LlmProviders.OPENAI
        )
        direct_cursor_agent_request = (
            direct_cursor_agent_request
            and custom_llm_provider == litellm.LlmProviders.OPENAI
        )
        direct_alibaba_token_plan_request = (
            direct_alibaba_token_plan_request
            and custom_llm_provider == litellm.LlmProviders.OPENAI
        )

        encoded_endpoint = (
            BaseOpenAIPassThroughHandler._normalize_endpoint_for_target(
                endpoint=endpoint,
                base_target_url=base_target_url,
            )
        )

        base_url = httpx.URL(base_target_url)
        updated_url = BaseOpenAIPassThroughHandler._join_url_paths(
            base_url=base_url,
            path=encoded_endpoint,
            custom_llm_provider=custom_llm_provider,
        )
        egress_credential_family: Optional[str] = None
        expected_target_family: Optional[str] = None
        selected_openai_headers: Optional[dict[str, str]] = None
        openai_selected_credential_family: Optional[str] = None
        if forward_headers:
            openai_selected_credential_family = "codex_oauth"
        endpoint_custom_body: Optional[dict[str, Any]] = None
        canonical_managed_oa_xai_request_body: Optional[dict[str, Any]] = None
        bound_codex_oauth_identity: Optional[dict[str, str]] = None
        managed_xai_oauth_request = False
        grok_native_oauth_request = False
        try:
            from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_oauth import (
                _get_bound_codex_oauth_candidate_identity as _get_bound_identity,
            )

            bound_codex_oauth_identity = _get_bound_identity(request)
        except Exception:  # noqa: BLE001
            bound_codex_oauth_identity = None

        if request.method == "POST":
            request_body = await rt.get_request_body_fn(request)
            codex_collaboration_identities = []
            watermark_intake = apply_request_watermark_intake(
                body=request_body,
                config=_get_runtime_text_watermark_config(),
                endpoint=_watermark_endpoint_from_path(endpoint),
                direction="request",
            )
            try:
                request.state.watermark_intake = watermark_intake
                request.state.watermark_input_audit = getattr(
                    watermark_intake, "audit", None
                )
            except Exception:  # noqa: BLE001
                pass
            prepared_request_body = request_body
            body_was_prepared = False
            is_responses_endpoint = rt.is_openai_responses_endpoint_fn(endpoint)
            if is_responses_endpoint:
                # Reject unreadable child assignments before any route or
                # session-owner classification, including API-key OpenAI.
                normalized_request_body = (
                    normalize_codex_collaboration_dispatch_body(
                        request_body,
                        identity_collector=codex_collaboration_identities,
                        request=request,
                    )
                )
                if normalized_request_body is not request_body:
                    request_body = normalized_request_body
                    prepared_request_body = normalized_request_body
                    body_was_prepared = True
                bind_codex_collaboration_tool_identities(
                    request,
                    codex_collaboration_identities,
                )
            # --- prompt-replacement hook (early, before routing) ---
            try:
                from litellm.proxy.pass_through_endpoints.aawm_request_policy.prompt_replacement_hooks import (
                    apply_prompt_replacement_to_passthrough_body,
                )
                _pr_adapter = "responses" if is_responses_endpoint else "chat"
                _pr_body = apply_prompt_replacement_to_passthrough_body(
                    request_body,
                    request=request,
                    adapter=_pr_adapter,
                )
                if _pr_body is not request_body:
                    request_body = _pr_body
                    prepared_request_body = _pr_body
            except Exception:
                verbose_proxy_logger.exception("prompt_replacement: OpenAI body hook failed")
            # --- end prompt-replacement hook ---
            is_codex_responses_request = (
                (rt.request_uses_codex_native_auth_fn(request) and is_responses_endpoint)
                or bound_codex_oauth_identity is not None
                or direct_nous_request
                or direct_zai_coding_plan_request
                or direct_cursor_agent_request
                or direct_alibaba_token_plan_request
            )
            codex_auto_agent_alias_model = (
                rt.resolve_codex_auto_agent_alias_model_fn(
                    prepared_request_body,
                    endpoint=endpoint,
                    request=request,
                )
            )
            is_managed_oa_xai_request = rt.is_oa_xai_request_body_fn(
                prepared_request_body
            )
            is_grok_native_model = rt.is_grok_native_oauth_request_body_fn(
                prepared_request_body
            )
            if (
                is_codex_responses_request
                and codex_auto_agent_alias_model is None
                and not direct_nous_request
                and not direct_zai_coding_plan_request
                and not direct_cursor_agent_request
                and not direct_alibaba_token_plan_request
                and not is_managed_oa_xai_request
                and not (is_responses_endpoint and is_grok_native_model)
            ):
                from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_oauth import (
                    _load_bound_codex_oauth_auth,
                )

                selected_auth = await _load_bound_codex_oauth_auth(request)
                selected_openai_headers = dict(selected_auth.headers)
                openai_selected_credential_family = "codex_oauth"
                if bound_codex_oauth_identity is None:
                    bound_codex_oauth_identity = {
                        "account_label": selected_auth.account_label,
                        "account_hash": selected_auth.account_hash,
                        "lane_key": selected_auth.lane_key,
                        "model": "",
                    }
            if codex_auto_agent_alias_model is not None:
                is_codex_responses_request = True
            direct_codex_kimi_adapter_model: Optional[str] = None
            if (
                is_codex_responses_request
                and codex_auto_agent_alias_model is None
            ):
                direct_codex_kimi_adapter_model = (
                    rt.resolve_codex_kimi_chat_completions_adapter_model_fn(
                        prepared_request_body,
                        endpoint=endpoint,
                    )
                )
            if is_managed_oa_xai_request:
                canonical_managed_oa_xai_request_body = copy.deepcopy(
                    prepared_request_body
                )
            if is_codex_responses_request:
                route_family = "codex_responses"
                if direct_nous_request:
                    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.adapter_config import (
                        CODEX_NOUS_CHAT_COMPLETIONS,
                    )

                    route_family = CODEX_NOUS_CHAT_COMPLETIONS.route_family
                elif direct_zai_coding_plan_request:
                    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.adapter_config import (
                        CODEX_ZAI_CODING_PLAN,
                    )

                    route_family = CODEX_ZAI_CODING_PLAN.route_family
                elif direct_cursor_agent_request:
                    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.adapter_config import (
                        CODEX_CURSOR_AGENT_AISERVER,
                    )

                    route_family = CODEX_CURSOR_AGENT_AISERVER.route_family
                elif direct_alibaba_token_plan_request:
                    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.adapter_config import (
                        CODEX_ALIBABA_TOKEN_PLAN,
                    )

                    route_family = CODEX_ALIBABA_TOKEN_PLAN.route_family
                codex_route_host_attribution = (
                    await rt.resolve_auto_agent_alias_route_host_attribution_fn(request)
                )
                litellm_metadata = prepared_request_body.get("litellm_metadata")
                if not isinstance(litellm_metadata, dict):
                    litellm_metadata = {}
                for key in (
                    "client_ip",
                    "client_ip_source",
                    "host_name",
                    "host_name_source",
                ):
                    value = codex_route_host_attribution.get(key)
                    if value is None:
                        continue
                    if key == "client_ip" and litellm_metadata.get("client_ip"):
                        continue
                    litellm_metadata[key] = value
                prepared_request_body = {
                    **prepared_request_body,
                    "litellm_metadata": litellm_metadata,
                }
                prepared_request_body = (
                    rt.add_route_family_logging_metadata_fn(
                        prepared_request_body,
                        route_family,
                    )
                )
            if (
                is_codex_responses_request
                or is_managed_oa_xai_request
                or is_grok_native_model
            ):
                normalized_request_body = (
                    normalize_codex_collaboration_dispatch_body(
                        prepared_request_body,
                        identity_collector=codex_collaboration_identities,
                        request=request,
                    )
                )
                if normalized_request_body is not prepared_request_body:
                    prepared_request_body = normalized_request_body
                bind_codex_collaboration_tool_identities(
                    request,
                    codex_collaboration_identities,
                )
                if (
                    is_managed_oa_xai_request
                    or direct_codex_kimi_adapter_model is not None
                ):
                    (
                        prepared_request_body,
                        _codex_adapted_custom_tools,
                    ) = rt.adapt_codex_custom_tools_to_functions_fn(
                        prepared_request_body
                    )
                    (
                        prepared_request_body,
                        _codex_adapted_namespace_tools,
                    ) = rt.adapt_codex_namespace_tools_to_functions_fn(
                        prepared_request_body
                    )
                (
                    prepared_request_body,
                    _codex_tool_description_patch_events,
                ) = rt.apply_codex_tool_description_patches_fn(
                    prepared_request_body
                )
                (
                    prepared_request_body,
                    _codex_unsupported_hosted_tools,
                ) = rt.drop_unsupported_codex_hosted_tools_fn(
                    prepared_request_body
                )
                (
                    prepared_request_body,
                    _codex_unsupported_request_params,
                ) = rt.drop_unsupported_codex_request_params_fn(
                    prepared_request_body
                )
                # Managed Responses verifies delivered reasoning before its
                # own provider preparation removes unsupported input items.
                if not (is_managed_oa_xai_request and is_responses_endpoint):
                    (
                        prepared_request_body,
                        _codex_unsupported_input_items,
                    ) = rt.drop_unsupported_codex_input_items_fn(
                        prepared_request_body
                    )
                if is_managed_oa_xai_request or is_grok_native_model:
                    (
                        prepared_request_body,
                        _codex_removed_empty_tool_choice,
                    ) = rt.drop_tool_choice_without_tools_fn(
                        prepared_request_body
                    )
                if is_codex_responses_request:
                    prepared_request_body = (
                        rt.add_codex_request_breakout_logging_metadata_fn(
                            prepared_request_body
                        )
                    )
            oa_xai_context = (
                await BaseOpenAIPassThroughHandler._prepare_openai_oa_xai_context(
                    endpoint=endpoint,
                    request=request,
                    request_body=prepared_request_body,
                )
            )
            if oa_xai_context is not None:
                body_was_prepared = True
                (
                    base_target_url,
                    api_key,
                    prepared_request_body,
                    updated_url,
                ) = oa_xai_context
                custom_llm_provider = litellm.LlmProviders.XAI
                forward_headers = False
                egress_credential_family = XAI_OAUTH_CREDENTIAL_FAMILY
                managed_xai_oauth_request = True
                expected_target_family = XAI_OAUTH_ROUTE_FAMILY
                openai_selected_credential_family = None
            elif rt.is_openai_responses_endpoint_fn(endpoint):
                grok_native_context = await BaseOpenAIPassThroughHandler._prepare_openai_grok_native_oauth_context(
                    endpoint=endpoint,
                    request=request,
                    request_body=prepared_request_body,
                    extra_headers=extra_headers,
                )
                direct_go_model = None
                if grok_native_context is None:
                    direct_go_model = _direct_responses_go_model_after_alias(
                        prepared_request_body,
                        alias_resolved=codex_auto_agent_alias_model is not None,
                        codex_dispatch_entered=is_codex_responses_request,
                    )
                if grok_native_context is not None:
                    body_was_prepared = True
                    grok_native_oauth_request = True
                    (
                        base_target_url,
                        extra_headers,
                        prepared_request_body,
                        updated_url,
                    ) = grok_native_context
                    api_key = None
                    custom_llm_provider = litellm.LlmProviders.XAI
                    forward_headers = False
                    egress_credential_family = GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY
                    expected_target_family = GROK_NATIVE_OAUTH_ROUTE_FAMILY
                    openai_selected_credential_family = None
                elif is_codex_responses_request or direct_go_model is not None:
                    try:
                        dispatched_response = await rt.try_dispatch_codex_request_fn(
                            endpoint=endpoint,
                            request=request,
                            request_body=request_body,
                            prepared_request_body=prepared_request_body,
                            fastapi_response=fastapi_response,
                            user_api_key_dict=user_api_key_dict,
                            target_url=str(updated_url),
                            api_key=api_key,
                            forward_headers=forward_headers,
                        )
                    except BaseException as exc:  # noqa: BLE001
                        try:
                            import sys

                            _sa = sys.modules.get(
                                "litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity"
                            )
                            if _sa is None:
                                from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
                                    session_affinity as _sa,
                                )

                            await _sa.finalize_request_session_owner_lease(
                                request,
                                exc=exc,
                                failure_phase="session_owner_codex_dispatch_preflight",
                                raise_on_promote_failure=False,
                            )
                        except Exception as cleanup_exc:
                            cleanup_exception_type = type(cleanup_exc).__name__
                            try:
                                state = getattr(request, "state", None)
                                if state is not None:
                                    setattr(
                                        state,
                                        "_aawm_session_owner_cleanup_error",
                                        cleanup_exception_type,
                                    )
                            except Exception:
                                pass
                            try:
                                verbose_proxy_logger.warning(
                                    "Codex dispatch session-owner cleanup failed; "
                                    "preserving primary_exception=%s "
                                    "cleanup_exception=%s",
                                    type(exc).__name__,
                                    cleanup_exception_type,
                                )
                            except Exception:
                                pass
                        raise
                    if dispatched_response is not None:
                        return dispatched_response
                    if direct_nous_request:
                        raise HTTPException(
                            status_code=502,
                            detail="Nous adapter did not handle the direct request.",
                        )
                    if direct_zai_coding_plan_request:
                        raise HTTPException(
                            status_code=502,
                            detail="Z.AI Coding Plan adapter did not handle the direct request.",
                        )
                    if direct_cursor_agent_request:
                        raise HTTPException(
                            status_code=502,
                            detail="Cursor Agent adapter did not handle the direct request.",
                        )
                    if direct_alibaba_token_plan_request:
                        raise HTTPException(
                            status_code=502,
                            detail="Alibaba Token Plan adapter did not handle the direct request.",
                        )
                    if direct_go_model is not None:
                        # The dispatcher did not consume a supported Go claim.
                        # Send the canonical bare model to the existing adapter
                        # instead of the default OpenAI pass-through.
                        from litellm.proxy.pass_through_endpoints import (
                            llm_passthrough_endpoints as _go_host,
                        )

                        return await _go_host._handle_codex_opencode_go_adapter_route(
                            endpoint=endpoint,
                            request=request,
                            fastapi_response=fastapi_response,
                            user_api_key_dict=user_api_key_dict,
                            prepared_request_body=prepared_request_body,
                            adapter_model=direct_go_model,
                        )
            else:
                prepared_request_body = (
                    rt.add_route_family_logging_metadata_fn(
                        prepared_request_body,
                        rt.get_openai_passthrough_route_family_fn(endpoint),
                    )
                )
            prepared_request_body = (
                rt.prepare_request_body_for_passthrough_observability_fn(
                    request=request,
                    request_body=prepared_request_body,
                )
            )
            if is_codex_responses_request:
                prepared_request_body = {
                    **prepared_request_body,
                    "store": False,
                    "stream": True,
                }
            if body_was_prepared or prepared_request_body is not request_body:
                rt.safe_set_request_parsed_body_fn(
                    request, prepared_request_body
                )
                endpoint_custom_body = prepared_request_body
        if (
            openai_selected_credential_family is None
            and custom_llm_provider == litellm.LlmProviders.OPENAI
            and api_key is not None
        ):
            openai_selected_credential_family = "openai"

        ## check for streaming
        is_streaming_request = (
            bool(prepared_request_body.get("stream"))
            if request.method == "POST"
            and rt.is_openai_responses_endpoint_fn(endpoint)
            else "stream" in str(updated_url)
        )

        # D1-612: request-scoped session-owner guard for direct OpenAI fallthrough.
        # Does not mutate the egress body (preserves caller body identity). Nested
        # alias routes return earlier; pass_through_request also renews pre-send.
        import sys

        _sa = sys.modules.get(
            "litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity"
        )
        if _sa is None:
            from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
                session_affinity as _sa,
            )

        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.alpha_probe_control import (
            ALPHA_OVERLOAD_PROBE_PLAN_HEADER,
            alpha_overload_probe_control_enabled,
            _request_header,
            get_alpha_overload_probe_control,
            resolve_alpha_overload_probe,
        )

        if alpha_overload_probe_control_enabled():
            cached_control = get_alpha_overload_probe_control(request)
            overload_plan_header = _request_header(
                request,
                ALPHA_OVERLOAD_PROBE_PLAN_HEADER,
            )
            if cached_control is not None:
                if overload_plan_header is not None:
                    resolve_alpha_overload_probe(
                        request,
                        user_api_key_dict=user_api_key_dict,
                        request_body=None,
                        session_identity=None,
                    )
            elif overload_plan_header is not None:
                direct_overload_body = (
                    endpoint_custom_body
                    if isinstance(endpoint_custom_body, dict)
                    else prepared_request_body
                    if request.method == "POST"
                    else None
                )
                resolve_alpha_overload_probe(
                    request,
                    user_api_key_dict=user_api_key_dict,
                    request_body=direct_overload_body,
                    session_identity=_sa.resolve_canonical_session_identity(
                        request,
                        direct_overload_body,
                    ),
                )

        session_owner_lease = None
        canonical_session_identity = None
        requested_attributes = None
        if not _sa.should_skip_session_owner_for_openai_models_discovery(
            request,
            endpoint=endpoint,
            url=updated_url,
        ) and not _sa.request_session_owner_already_guarded(request):
            direct_body = endpoint_custom_body if isinstance(endpoint_custom_body, dict) else {}
            canonical_session_identity = _sa.resolve_canonical_session_identity(
                request,
                direct_body,
            )
            if canonical_session_identity is not None:
                # Concrete resolved provider/model/route — not generic defaults.
                provider_name = (
                    custom_llm_provider.value
                    if isinstance(custom_llm_provider, litellm.LlmProviders)
                    else str(custom_llm_provider or "openai")
                )
                requested_model = (
                    direct_body.get("model")
                    if isinstance(direct_body, dict)
                    else None
                )
                is_responses_endpoint = bool(
                    rt.is_openai_responses_endpoint_fn(endpoint)
                )
                is_codex_native = bool(
                    rt.request_uses_codex_native_auth_fn(request)
                )
                # Prefer explicit resolved credential/target families when the
                # prepare path set them (xAI/Grok/etc). For direct Codex/OpenAI
                # fallthrough, pin an account-scoped codex_oauth family so the
                # selected ChatGPT account lane is part of owner identity.
                if egress_credential_family:
                    route_family = str(egress_credential_family)
                elif expected_target_family:
                    route_family = str(expected_target_family)
                elif (
                    bound_codex_oauth_identity is not None
                    or (is_codex_native and is_responses_endpoint)
                ):
                    route_family = "codex_oauth"
                elif is_responses_endpoint:
                    route_family = "openai_responses"
                else:
                    route_family = str(provider_name)
                endpoint_contract = (
                    "openai_responses"
                    if is_responses_endpoint
                    else "openai_passthrough"
                )
                state_format = (
                    "openai_responses" if is_responses_endpoint else "openai"
                )
                account_identity = _sa.extract_account_identity_from_context(
                    request=request,
                    request_body=direct_body,
                )
                # Prefer the server-selected inventory identity over any inbound
                # chatgpt-account-id digest so D1-612 pins the actual account lane.
                if isinstance(bound_codex_oauth_identity, dict):
                    account_identity = {
                        **account_identity,
                        **{
                            key: value
                            for key, value in {
                                "account_label": bound_codex_oauth_identity.get(
                                    "account_label"
                                ),
                                "account_hash": bound_codex_oauth_identity.get(
                                    "account_hash"
                                ),
                                "account_lane": bound_codex_oauth_identity.get(
                                    "lane_key"
                                ),
                                "credential_affinity": bound_codex_oauth_identity.get(
                                    "credential_affinity"
                                ),
                            }.items()
                            if value
                        },
                    }
                requested_attributes = _sa.build_session_owner_attributes(
                    provider=provider_name,
                    model=requested_model,
                    route_family=route_family,
                    endpoint_contract=endpoint_contract,
                    state_format=state_format,
                    ingress="openai_passthrough",
                    requested_model=requested_model,
                    extra=account_identity,
                )
                # Account-scoped direct Codex/OpenAI routes must fail closed
                # before send when safe selected account identity is missing.
                # Non-account-scoped direct routes remain valid without it.
                if _sa.route_requires_account_identity(requested_attributes):
                    incomplete = _sa.incomplete_owner_attribute_reason(
                        requested_attributes, for_promotion=True
                    )
                    if incomplete is not None:
                        _sa.raise_session_owner_redispatch_required(
                            session_identity=canonical_session_identity,
                            failure_phase=(
                                "session_owner_direct_openai_missing_account_identity"
                            ),
                            candidate=requested_attributes,
                            guard=_sa.SessionOwnerGuardResult(
                                decision=(
                                    _sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED
                                ),
                                session_identity=canonical_session_identity,
                                mismatch_reason=incomplete,
                                provenance=_sa.build_session_owner_provenance(
                                    session_identity=canonical_session_identity,
                                    decision="redispatch_required",
                                    mismatch_reason=incomplete,
                                ),
                            ),
                            request=request,
                        )
                session_owner_identity = canonical_session_identity
                session_owner_reservation_retry_attempts = 0
                while True:
                    guard = await _sa.ensure_session_owner_guard_for_request(
                        request=request,
                        request_body=direct_body,
                        session_identity=session_owner_identity,
                        requested_attributes=requested_attributes,
                        alias_model=str(requested_model)
                        if requested_model is not None
                        else None,
                        require_exact_attributes=True,
                        failure_phase="session_owner_direct_openai_pre_egress",
                        raise_on_redispatch=False,
                    )
                    if (
                        guard.decision
                        is _sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED
                    ):
                        # OPENAI-020: same hosted_provider model/account switches
                        # are COMPATIBLE_OWNER on the canonical identity and must
                        # not activate aawm-session-owner-redispatch-v1:*. Keep
                        # activate_session_owner_redispatch_effective_identity for
                        # remaining replay-safe mismatches.
                        same_hosted_provider = _sa._hosted_providers_match(
                            requested_attributes,
                            _sa._owner_attributes(guard.owner_record),
                        )
                        can_retry_with_effective_identity = (
                            not same_hosted_provider
                            and _sa.is_exact_owned_session_owner_route_mismatch(
                                guard=guard,
                                requested_attributes=requested_attributes,
                            )
                            and _sa.is_replay_safe_session_owner_redispatch_body(
                                direct_body
                            )
                            and not _sa.request_has_effective_session_identity(
                                request
                            )
                        )
                        if can_retry_with_effective_identity and _sa.clear_non_held_request_session_owner_lease(
                            request
                        ):
                            effective_identity = _sa.activate_session_owner_redispatch_effective_identity(
                                request=request,
                                base_session_identity=canonical_session_identity,
                            )
                            if effective_identity is not None:
                                session_owner_identity = effective_identity
                                guard = await _sa.ensure_session_owner_guard_for_request(
                                    request=request,
                                    request_body=direct_body,
                                    session_identity=effective_identity,
                                    requested_attributes=requested_attributes,
                                    alias_model=str(requested_model)
                                    if requested_model is not None
                                    else None,
                                    require_exact_attributes=True,
                                    failure_phase="session_owner_direct_openai_pre_egress",
                                    raise_on_redispatch=False,
                                )
                        can_retry_competing_reservation = (
                            guard.decision
                            is _sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED
                            and _sa._record_state(guard.owner_record)
                            == _sa.SessionOwnerRecordState.RESERVED.value
                            and session_owner_reservation_retry_attempts
                            < _sa.DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS
                            and _sa.is_replay_safe_session_owner_redispatch_body(
                                direct_body
                            )
                        )
                        if (
                            can_retry_competing_reservation
                            and _sa.clear_non_held_request_session_owner_lease(
                                request
                            )
                        ):
                            session_owner_reservation_retry_attempts += 1
                            await asyncio.sleep(1.0)
                            continue
                        if (
                            guard.decision
                            is _sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED
                        ):
                            _sa.raise_session_owner_redispatch_required(
                                session_identity=guard.session_identity
                                or session_owner_identity,
                                guard=guard,
                                alias_model=str(requested_model)
                                if requested_model is not None
                                else None,
                                candidate=requested_attributes,
                                failure_phase="session_owner_direct_openai_pre_egress",
                                request=request,
                            )
                    break
        if canonical_session_identity is not None:
            # The guard validates current request attributes; keep the lease's
            # success-promotion tuple synchronized for compatible-owner refresh.
            _sa.refresh_request_session_owner_lease_attributes(
                request,
                requested_attributes,
            )
        session_owner_lease = _sa.get_request_session_owner_lease(request)
        xai_validation_body = (
            request_body
            if grok_native_oauth_request
            else canonical_managed_oa_xai_request_body
        )
        defer_xai_promotion = (
            xai_validation_body is not None
            and (managed_xai_oauth_request or grok_native_oauth_request)
            and rt.is_openai_responses_endpoint_fn(endpoint)
        )
        managed_session_responses = (
            managed_xai_oauth_request
            and defer_xai_promotion
            and bool(canonical_session_identity)
        )
        xai_response = None

        async def _fail_xai_response(
            cause: Optional[BaseException],
            *,
            phase: str = "failed",
        ) -> None:
            if not defer_xai_promotion:
                return
            if isinstance(cause, asyncio.CancelledError):
                phase = "cancelled"
            elif isinstance(
                cause, (GeneratorExit, BrokenPipeError, ConnectionResetError)
            ):
                phase = "disconnected"
            elif isinstance(cause, (TimeoutError, httpx.TimeoutException)):
                phase = "timed_out"
            await finalize_deferred_failure(xai_response, phase=phase)

        try:
            if grok_native_oauth_request and isinstance(extra_headers, dict):
                from litellm.proxy.pass_through_endpoints.providers.xai.request_prep import (
                    _bind_grok_native_oauth_owner_session_header,
                )

                extra_headers = _bind_grok_native_oauth_owner_session_header(
                    extra_headers,
                    request=request,
                )
            from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
                _OPENAI_PROTECTED_PASSTHROUGH_HEADERS,
                HttpPassThroughEndpointHelpers,
            )

            if selected_openai_headers is not None:
                extra_headers = dict(
                    HttpPassThroughEndpointHelpers.canonicalize_openai_protected_headers(
                        dict(extra_headers or {}),
                        protected_headers=selected_openai_headers,
                    )
                )
            from litellm.proxy.pass_through_endpoints.aawm_alias_routing.alpha_probe_control import (
                ALPHA_OVERLOAD_PROBE_PLAN_HEADER,
            )

            if isinstance(extra_headers, dict):
                extra_headers = {
                    name: value
                    for name, value in extra_headers.items()
                    if not (
                        isinstance(name, str)
                        and name.casefold()
                        == ALPHA_OVERLOAD_PROBE_PLAN_HEADER.casefold()
                    )
                }

            def _assemble_provider_headers(current_api_key: Optional[str]):
                if managed_xai_oauth_request:
                    return BaseOpenAIPassThroughHandler._assemble_xai_oauth_headers(
                        api_key=current_api_key,
                        request=request,
                        extra_headers=extra_headers,
                    )
                return BaseOpenAIPassThroughHandler._assemble_headers(
                    api_key=current_api_key,
                    request=request,
                    extra_headers=extra_headers,
                    credential_family=credential_family,
                )

            def _build_endpoint_func(current_api_key: Optional[str]):
                bound_api_key = (
                    None if selected_openai_headers is not None else current_api_key
                )
                return rt.create_pass_through_route_fn(
                    endpoint=endpoint,
                    target=str(updated_url),
                    custom_headers=_assemble_provider_headers(bound_api_key),
                    _forward_headers=forward_headers,
                    is_streaming_request=is_streaming_request,  # type: ignore
                    custom_llm_provider=custom_llm_provider.value
                    if isinstance(custom_llm_provider, litellm.LlmProviders)
                    else custom_llm_provider,
                    egress_credential_family=(
                        egress_credential_family
                        if egress_credential_family is not None
                        else openai_selected_credential_family
                    ),
                    expected_target_family=(
                        expected_target_family
                        if expected_target_family is not None
                        else openai_selected_credential_family
                        if openai_selected_credential_family == "codex_oauth"
                        else None
                    ),
                    # Inventory-bound callers own account retries. Forwarded
                    # client OAuth still uses shared pre-first-byte retries.
                    caller_managed_hidden_retry=(
                        bound_codex_oauth_identity is not None
                    ),
                    egress_selected_openai_headers=selected_openai_headers,
                    managed_xai_oauth_request=managed_xai_oauth_request,
                    defer_session_owner_promotion=defer_xai_promotion,
                    responses_wire_owned=(
                        grok_native_oauth_request or managed_session_responses
                    ),
                    blocked_pass_through_prefixed_headers=list(
                        _OPENAI_PROTECTED_PASSTHROUGH_HEADERS
                    ) + (
                        ["x-openai-subagent"]
                        if getattr(request.state, "aawm_direct_codex_ordinary_quota_exempt", False) is True
                        else []
                    ),
                )

            endpoint_func = _build_endpoint_func(api_key)
            try:
                response = await endpoint_func(
                    request,
                    fastapi_response,
                    user_api_key_dict,
                    custom_body=endpoint_custom_body,
                )
            except Exception as exc:
                refreshed_snapshot = None
                if canonical_managed_oa_xai_request_body is not None:
                    from litellm.llms.xai.oauth import (
                        bind_xai_oauth_snapshot_to_request,
                        get_xai_oauth_snapshot_from_request,
                        reread_xai_oauth_snapshot_after_provider_401,
                    )

                    snapshot = get_xai_oauth_snapshot_from_request(request)
                    if snapshot is not None:
                        refreshed_snapshot = (
                            await reread_xai_oauth_snapshot_after_provider_401(
                                snapshot,
                                exc,
                                api_base=base_target_url,
                            )
                        )
                if refreshed_snapshot is None:
                    raise
                bind_xai_oauth_snapshot_to_request(request, refreshed_snapshot)
                from litellm.proxy.pass_through_endpoints.aawm_alias_routing.xai_oauth import (
                    preserve_xai_oauth_snapshot_refresh_context,
                )

                preserve_xai_oauth_snapshot_refresh_context(
                    request,
                    refreshed_snapshot,
                )
                api_key = refreshed_snapshot.access_token
                endpoint_func = _build_endpoint_func(api_key)
                response = await endpoint_func(
                    request,
                    fastapi_response,
                    user_api_key_dict,
                    custom_body=endpoint_custom_body,
                )
            xai_response = response
            status_code = getattr(response, "status_code", None)
            if (
                isinstance(status_code, int)
                and 200 <= status_code < 300
                and xai_validation_body is not None
                and defer_xai_promotion
            ):
                from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
                    _aawm_run_with_session_owner_lease_renewal,
                )

                provider_bound_body = (
                    endpoint_custom_body
                    if isinstance(endpoint_custom_body, dict)
                    else {}
                )
                adapter_model = str(
                    provider_bound_body.get("model")
                    or xai_validation_body.get("model")
                    or "unknown-model"
                )
                if grok_native_oauth_request:
                    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_candidate_calls import (
                        _bind_xai_responses_wire_stream,
                        _maybe_wrap_xai_passthrough_responses_stream,
                    )

                    response = _maybe_wrap_xai_passthrough_responses_stream(
                        response,
                        request=request,
                        request_body=xai_validation_body,
                        route_family=GROK_NATIVE_OAUTH_ROUTE_FAMILY,
                        resolved_model=adapter_model,
                        egress_credential_family=GROK_NATIVE_OAUTH_CREDENTIAL_FAMILY,
                    )
                    xai_response = response
                response = await _aawm_run_with_session_owner_lease_renewal(
                    request=request,
                    operation=lambda: rt.validate_codex_auto_agent_responses_payload_fn(
                        response,
                        adapter_model=adapter_model,
                        adapter=(
                            "direct_grok_native_responses"
                            if grok_native_oauth_request
                            else "direct_managed_xai_responses"
                        ),
                        adapter_label=(
                            "Grok native" if grok_native_oauth_request else "xAI OAuth"
                        ),
                        request_body=xai_validation_body,
                    ),
                )
                if managed_session_responses and isinstance(response, StreamingResponse):
                    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_candidate_calls import (
                        _bind_xai_responses_wire_stream,
                    )
                    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.xai_oauth import (
                        get_bound_xai_oauth_selected_account,
                        managed_reasoning_observer,
                    )

                    response = _bind_xai_responses_wire_stream(
                        response, request=request, adapter_model=adapter_model
                    )
                    account = get_bound_xai_oauth_selected_account(request)
                    if account is not None and canonical_session_identity:
                        response.wire_trace.register_body_delivery_callback(
                            managed_reasoning_observer(canonical_session_identity, account)
                        )
                if grok_native_oauth_request and isinstance(response, StreamingResponse):
                    response = _bind_xai_responses_wire_stream(
                        response, request=request, adapter_model=adapter_model
                    )
                    wire_trace = getattr(response, "wire_trace", None)
                    if wire_trace is not None:
                        wire_trace.register_post_finalization_callback(
                            record_responses_terminal_delivery
                        )
        except BaseException as exc:
            try:
                if grok_native_oauth_request and xai_response is not None:
                    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_candidate_calls import (
                        _abort_xai_responses_prefetch,
                    )
                    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_wire import (
                        OpenAIResponsesWireDisposition,
                    )

                    await _abort_xai_responses_prefetch(
                        xai_response,
                        OpenAIResponsesWireDisposition.CANCELLED
                        if isinstance(exc, asyncio.CancelledError)
                        else OpenAIResponsesWireDisposition.FAILED,
                    )
            finally:
                try:
                    await _sa.finalize_session_owner_lease_on_failure(session_owner_lease)
                finally:
                    await _fail_xai_response(exc)
            raise

        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int) and 200 <= status_code < 300:
            if defer_xai_promotion:
                async def _complete_xai_success() -> None:
                    await finalize_deferred_success(response)

                if _sa.bind_deferred_session_owner_lease_to_streaming_response(
                    response,
                    request=request,
                    lease=session_owner_lease,
                    failure_phase=(
                        "session_owner_direct_grok_native_stream_promote"
                        if grok_native_oauth_request
                        else "session_owner_direct_managed_xai_stream_promote"
                    ),
                    on_success=_complete_xai_success,
                    on_failure=lambda cause: _fail_xai_response(
                        cause,
                        phase="disconnected" if cause is None else "failed",
                    ),
                ):
                    return response
            try:
                promote_result = await _sa.finalize_session_owner_lease_on_success(
                    session_owner_lease,
                    attributes=(
                        session_owner_lease.attributes
                        if session_owner_lease is not None
                        else None
                    ),
                )
            except BaseException as exc:
                if defer_xai_promotion:
                    try:
                        await _sa.finalize_session_owner_lease_on_failure(
                            session_owner_lease
                        )
                    finally:
                        await _fail_xai_response(exc)
                raise
            if promote_result is not None and promote_result.outcome in {
                _sa.SessionOwnerMutationOutcome.CONFLICT,
                _sa.SessionOwnerMutationOutcome.ERROR,
                _sa.SessionOwnerMutationOutcome.NOT_HELD,
            }:
                if defer_xai_promotion:
                    try:
                        await _sa.finalize_session_owner_lease_on_failure(
                            session_owner_lease
                        )
                    finally:
                        await _fail_xai_response(None)
                _sa.raise_session_owner_redispatch_required(
                    session_identity=(
                        session_owner_lease.session_identity
                        if session_owner_lease is not None
                        else None
                    ),
                    mutation=promote_result,
                    failure_phase="session_owner_direct_openai_promote",
                    request=request,
                )
            if defer_xai_promotion:
                await _complete_xai_success()
        else:
            try:
                await _sa.finalize_session_owner_lease_on_failure(session_owner_lease)
            finally:
                await _fail_xai_response(None)
        return response


# ---------------------------------------------------------------------------
# Runtime installation
# ---------------------------------------------------------------------------


def install_runtime(runtime: OpenAIPassThroughHandlerRuntime) -> None:
    """Attach *runtime* to the facade class so DI-dependent methods work."""
    BaseOpenAIPassThroughHandler._runtime = runtime


# ---------------------------------------------------------------------------
# Lazy runtime factory (god module imported ONLY here, at call time)
# ---------------------------------------------------------------------------


def _late_bound_callback(owner: Any, owner_name: str, attribute_name: str) -> Callable[..., Any]:
    """Resolve a required host callback on every invocation.

    The runtime remains stable after installation while host monkeypatches and
    serial integration publications remain live.
    """

    def _call(*args: Any, **kwargs: Any) -> Any:
        callback = getattr(owner, attribute_name, None)
        if not callable(callback):
            raise RuntimeError(
                f"Required {owner_name} callback {attribute_name!r} is not published."
            )
        return callback(*args, **kwargs)

    return _call


def build_runtime_from_host() -> OpenAIPassThroughHandlerRuntime:
    """Construct the runtime bundle from the god module's live namespace.

    Imports ``llm_passthrough_endpoints`` lazily so this module never creates
    a module-scope import cycle. Every callback remains late-bound so host
    monkeypatches made after runtime installation are observed.
    """
    from litellm.proxy.pass_through_endpoints import (  # noqa: PLC0415
        llm_passthrough_endpoints as _host,
    )
    from litellm.proxy.auth.route_checks import RouteChecks  # noqa: PLC0415

    return OpenAIPassThroughHandlerRuntime(
        prepare_oa_xai_passthrough_request_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_prepare_oa_xai_passthrough_request",
        ),
        is_openai_responses_endpoint_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "_is_openai_responses_endpoint"
        ),
        to_xai_native_passthrough_model_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_to_xai_native_passthrough_model",
        ),
        get_openai_passthrough_route_family_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_get_openai_passthrough_route_family",
        ),
        merge_litellm_metadata_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "_merge_litellm_metadata"
        ),
        prepare_grok_native_oauth_passthrough_request_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_prepare_grok_native_oauth_passthrough_request",
        ),
        join_grok_passthrough_url_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "_join_grok_passthrough_url"
        ),
        request_uses_codex_native_auth_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_request_uses_codex_native_auth",
        ),
        resolve_codex_auto_agent_alias_model_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_resolve_codex_auto_agent_alias_model",
        ),
        resolve_codex_kimi_chat_completions_adapter_model_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_resolve_codex_kimi_chat_completions_adapter_model",
        ),
        add_route_family_logging_metadata_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_add_route_family_logging_metadata",
        ),
        apply_codex_tool_description_patches_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_apply_codex_tool_description_patches_to_request_body",
        ),
        drop_unsupported_codex_hosted_tools_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_drop_unsupported_codex_hosted_tools_from_request_body",
        ),
        drop_unsupported_codex_request_params_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_drop_unsupported_codex_request_params_from_request_body",
        ),
        drop_unsupported_codex_input_items_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_drop_unsupported_codex_input_items_from_request_body",
        ),
        is_oa_xai_request_body_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "_is_oa_xai_request_body"
        ),
        is_grok_native_oauth_request_body_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_is_grok_native_oauth_request_body",
        ),
        drop_tool_choice_without_tools_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_drop_tool_choice_without_tools_from_request_body",
        ),
        add_codex_request_breakout_logging_metadata_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_add_codex_request_breakout_logging_metadata",
        ),
        prepare_request_body_for_passthrough_observability_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_prepare_request_body_for_passthrough_observability",
        ),
        resolve_auto_agent_alias_route_host_attribution_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_aresolve_auto_agent_alias_route_host_attribution",
        ),
        safe_set_request_parsed_body_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "_safe_set_request_parsed_body"
        ),
        get_request_body_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "get_request_body"
        ),
        create_pass_through_route_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "create_pass_through_route"
        ),
        try_dispatch_codex_request_fn=_late_bound_callback(
            _host, "llm_passthrough_endpoints", "try_dispatch_codex_request"
        ),
        validate_codex_auto_agent_responses_payload_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_validate_codex_auto_agent_responses_payload",
        ),
        is_assistants_api_request_fn=_late_bound_callback(
            RouteChecks, "RouteChecks", "_is_assistants_api_request"
        ),
        adapt_codex_custom_tools_to_functions_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_adapt_codex_custom_tools_to_functions_from_request_body",
        ),
        adapt_codex_namespace_tools_to_functions_fn=_late_bound_callback(
            _host,
            "llm_passthrough_endpoints",
            "_adapt_codex_namespace_tools_to_functions_from_request_body",
        ),
    )
