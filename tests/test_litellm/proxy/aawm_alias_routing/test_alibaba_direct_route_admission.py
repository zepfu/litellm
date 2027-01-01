"""ALI-016: explicit Alibaba Codex routes stop on the real admission gate.

Each case enters through the shipped ``try_dispatch_codex_request`` and the
real ``_resolve_codex_alibaba_token_plan_adapter_model``. The gate under test
is ``alibaba_token_plan_direct_route_admission`` in
``aawm_alias_routing.selection``. Only the provider route handlers are
counted; quota evidence, the hashed account cooldown key, and the admission
decision stay real.

D1-833 extends the same harness to the direct-adapter error boundary. The
Dec25 Z.AI 429s and Dec27/29 Alibaba transport failures escaped
``openai_proxy_route`` as raw ``litellm`` exceptions and produced statusless
500 rows. Each case maps a real upstream failure through ``exception_type``,
stamps it through the adapter's real ``handle_exception`` hook, and asserts
the translated HTTP error keeps the provider-return evidence.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any, Optional

import httpx
import openai
import pytest
from fastapi import HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler

import litellm
from litellm.litellm_core_utils.exception_mapping_utils import exception_type
from litellm.llms.alibaba_token_plan.adapters import adapter as _alibaba_adapter
from litellm.llms.alibaba_token_plan.chat.transformation import (
    ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY_PREFIX,
    ALIBABA_TOKEN_PLAN_SUBSCRIPTION_ID_ENV,
    alibaba_token_plan_account_quota_cooldown_key,
    resolve_alibaba_token_plan_subscription_identity,
)
from litellm.llms.zai_coding_plan.adapters import adapter as _zai_adapter
from litellm.proxy.pass_through_endpoints import (
    llm_passthrough_endpoints as lpe,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_candidate_calls as _codex_calls,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    cooldown_state,
    durable,
    selection,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
    AliasRoutingStateManager,
)

_MODEL = "alibaba_token_plan/qwen3.8-max"
_ENDPOINT = "/v1/responses"
_IDENTITY = "a" * 64
_OTHER_IDENTITY = "b" * 64
_ENVIRONMENT = "ali-016-direct-route"
_PROVIDER_HANDLERS = (
    "_handle_codex_opencode_zen_adapter_route",
    "_handle_codex_opencode_go_adapter_route",
    "_handle_codex_nous_chat_completions_adapter_route",
    "_handle_codex_kimi_chat_completions_adapter_route",
    "_handle_codex_alibaba_token_plan_adapter_route",
    "_handle_codex_zai_coding_plan_adapter_route",
    "_handle_codex_nvidia_completion_adapter_route",
    "_handle_codex_auto_agent_alias_route",
)
_ALIBABA_HANDLER = "_handle_codex_alibaba_token_plan_adapter_route"
_ZAI_HANDLER = "_handle_codex_zai_coding_plan_adapter_route"
_ALIBABA_UPSTREAM_URL = _alibaba_adapter.ALIBABA_TOKEN_PLAN_CHAT_COMPLETIONS_URL
_ZAI_UPSTREAM_URL = _zai_adapter.ZAI_CODING_PLAN_CHAT_COMPLETIONS_URL


def _request() -> Request:
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": _ENDPOINT,
            "raw_path": _ENDPOINT.encode(),
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 0),
            "server": ("test", 80),
        }
    )


def _alibaba_observation(
    *,
    window: str,
    remaining_pct: float,
    observed_at: float,
    account_hash: str,
) -> dict[str, Any]:
    return {
        "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        "model": _MODEL,
        "account_hash": account_hash,
        "environment": _ENVIRONMENT,
        "quota_key": f"alibaba_token_plan_{window}:credits",
        "quota_period": window,
        "quota_type": "credits",
        "remaining_pct": remaining_pct,
        "observed_at": observed_at,
        "expected_reset_at": observed_at + 3600.0,
        "status": "fresh",
        "exhausted": remaining_pct <= 0,
        "source": "alibaba_token_plan_usage",
    }


def _record_observations(*observations: dict[str, Any]) -> None:
    selection.alias_routing_state.record_normalized_quota_observations(
        list(observations)
    )


class _HandlerCounts:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def handler(self, name: str):
        async def _handle(**_kwargs: Any) -> Response:
            self.calls[name] = self.calls.get(name, 0) + 1
            return Response(content=b"{}", media_type="application/json")

        return _handle

    def count(self, name: str) -> int:
        return self.calls.get(name, 0)


def _mapped_openai_failure(
    openai_exc: openai.APIError,
    *,
    provider: str = "alibaba_token_plan",
    model: str = "qwen3.8-max",
) -> Exception:
    """Run a real openai failure through LiteLLM's provider error mapping.

    The openai error is raised first so ``exception_type`` raises the mapped
    error inside its ``except`` block. The real upstream response then
    survives on the mapped error's ``__context__``; the mapped error's own
    ``response`` is a synthetic Vertex AI response.
    """

    try:
        raise openai_exc
    except openai.APIError as raised:
        try:
            exception_type(
                model=model,
                custom_llm_provider=provider,
                original_exception=raised,
            )
        except Exception as mapped:  # noqa: BLE001 - the mapped class is the subject
            return mapped
    raise AssertionError("LiteLLM did not map the upstream failure")


def _upstream_response(
    url: str,
    status_code: int,
    json_body: dict[str, Any],
) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=httpx.Request("POST", url),
        json=json_body,
    )


def _mapped_alibaba_rate_limit_error(
    *,
    upstream_code: str,
    upstream_message: str,
) -> litellm.RateLimitError:
    """Run the real upstream 429 through LiteLLM's provider error mapping."""

    mapped = _mapped_openai_failure(
        openai.RateLimitError(
            upstream_message,
            response=_upstream_response(
                _ALIBABA_UPSTREAM_URL,
                429,
                {
                    "error": {
                        "message": upstream_message,
                        "id": "chatcmpl-quota",
                        "type": upstream_code,
                        "code": upstream_code,
                    }
                },
            ),
            body=None,
        )
    )
    assert isinstance(mapped, litellm.RateLimitError)
    return mapped


async def _dispatch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str = _MODEL,
    failing_handler: str | None = None,
    raise_factory: Any = None,
) -> tuple[Any, _HandlerCounts]:
    """Call the shipped explicit-route entry with only handlers replaced.

    ``failing_handler`` is counted then raises ``raise_factory()``; the other
    handlers only count. Real resolvers and the error boundary stay active.
    """

    counts = _HandlerCounts()

    async def _raise_failure(**_kwargs: Any) -> Response:
        assert failing_handler is not None and raise_factory is not None
        counts.calls[failing_handler] = counts.count(failing_handler) + 1
        raise raise_factory()

    for name in _PROVIDER_HANDLERS:
        monkeypatch.setattr(
            lpe,
            name,
            _raise_failure if name == failing_handler else counts.handler(name),
        )
    body = {"model": model, "input": "ali-016"}
    try:
        result = await lpe.try_dispatch_codex_request(
            endpoint=_ENDPOINT,
            request=_request(),
            request_body=body,
            prepared_request_body=body,
            fastapi_response=Response(),
            user_api_key_dict=SimpleNamespace(),
            target_url="https://chatgpt.com/backend-api/codex/responses",
            api_key=None,
            forward_headers=False,
        )
    except HTTPException as exc:
        return exc, counts
    return result, counts


def _assert_only_alibaba(counts: _HandlerCounts, *, expected: int) -> None:
    assert counts.count(_ALIBABA_HANDLER) == expected
    for name in _PROVIDER_HANDLERS:
        if name == _ALIBABA_HANDLER:
            continue
        assert counts.count(name) == 0, name


def _assert_alibaba_denial(result: Any, *, reason: str) -> None:
    assert isinstance(result, HTTPException)
    assert result.status_code == 429
    detail = result.detail
    assert isinstance(detail, dict)
    error = detail["error"]
    assert error["type"] == "rate_limit_error"
    assert error["code"] == reason
    assert error["provider"] == "alibaba_token_plan"
    assert error["model"] == _MODEL
    assert detail["provider"] == "alibaba_token_plan"
    assert detail["model"] == _MODEL
    assert detail["reason"] == reason
    assert detail["subscription_identity"] == _IDENTITY


@pytest.mark.asyncio
@pytest.mark.parametrize("client_stream", [False, True])
@pytest.mark.parametrize(
    ("upstream_code", "upstream_message", "expected_code", "expected_message"),
    [
        pytest.param(
            "insufficient_quota",
            (
                "Your token-plan 1-month quota has been exhausted. "
                "The quota will reset at 12-20 16:00:00 UTC."
            ),
            "insufficient_quota",
            "Alibaba Token Plan quota is exhausted.",
            id="quota-exhausted",
        ),
        pytest.param(
            "rate_limit_exceeded",
            "Requests to the model are being rate limited. Please try again later.",
            "rate_limit_exceeded",
            "Alibaba Token Plan rate limit exceeded.",
            id="throttled",
        ),
    ],
)
async def test_direct_alibaba_provider_429_returns_sanitized_http_429(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
    client_stream: bool,
    upstream_code: str,
    upstream_message: str,
    expected_code: str,
    expected_message: str,
) -> None:
    """A provider 429 leaves as a 429 with a sanitized quota/throttle class.

    The statusless failed histories end in ``litellm.RateLimitError`` raised
    out of the Alibaba handler. ``openai_proxy_route`` handles only
    FastAPI-safe exceptions, so the raw exception escapes to Hypercorn as
    ``Error in ASGI Framework`` and the client receives a 500.
    """

    _bind_identity(monkeypatch, _IDENTITY)
    counts = _HandlerCounts()

    async def _raise_upstream_refusal(*_args: Any, **_kwargs: Any) -> Response:
        counts.calls[_ALIBABA_HANDLER] = counts.count(_ALIBABA_HANDLER) + 1
        exc = _mapped_alibaba_rate_limit_error(
            upstream_code=upstream_code,
            upstream_message=upstream_message,
        )
        # The driver runs the plan's ``handle_exception`` hook before the
        # boundary sees the error. Apply the real hook the same way.
        _alibaba_adapter._mark_provider_returned(
            exc, target_url=_ALIBABA_UPSTREAM_URL
        )
        raise exc

    for name in _PROVIDER_HANDLERS:
        monkeypatch.setattr(
            lpe,
            name,
            _raise_upstream_refusal
            if name == _ALIBABA_HANDLER
            else counts.handler(name),
        )
    body = {"model": _MODEL, "input": "ali-032"}
    if client_stream:
        body["stream"] = True

    request = _request()
    with pytest.raises(HTTPException) as exc_info:
        await lpe.try_dispatch_codex_request(
            endpoint=_ENDPOINT,
            request=request,
            request_body=body,
            prepared_request_body=body,
            fastapi_response=Response(),
            user_api_key_dict=SimpleNamespace(),
            target_url="https://chatgpt.com/backend-api/codex/responses",
            api_key=None,
            forward_headers=False,
        )

    # ``openai_proxy_route`` re-raises HTTPException; render it through the
    # stock FastAPI handler to observe the actual client response body.
    response = await http_exception_handler(request, exc_info.value)
    assert response.status_code == 429
    rendered = json.loads(response.body)
    error = rendered["detail"]["error"]
    assert error["code"] == expected_code
    assert error["type"] == "rate_limit_error"
    assert error["message"] == expected_message
    assert upstream_message not in response.body.decode()
    # D1-833: the real upstream 429 on the exception chain is provider-return
    # evidence. It must not be recorded as an unattempted local failure.
    assert exc_info.value.detail["provider_returned"] is True
    assert exc_info.value.detail["attempted_provider_call"] is True
    assert getattr(exc_info.value, "_aawm_provider_returned", False) is True
    _assert_only_alibaba(counts, expected=1)


@pytest.fixture
def isolated_alibaba_state(monkeypatch: pytest.MonkeyPatch):
    """Fresh observations and a memory-only cooldown manager for one identity."""

    evidence_globals = selection._alibaba_token_plan_quota_evidence.__globals__
    # install() rebinds these helpers, so module-attribute patches miss the
    # globals the shipped admission path reads.
    require_manager = (
        cooldown_state._get_codex_auto_agent_active_cooldown_state.__globals__[
            "_require_manager"
        ]
    )
    cooldown_globals = require_manager.__globals__
    previous_manager = cooldown_globals["_manager"]
    previous_environment = evidence_globals["_get_codex_quota_observation_environment"]
    previous_cache_override = durable._dual_cache_override
    previous_observations = dict(
        selection.alias_routing_state._normalized_quota_observations
    )
    manager = AliasRoutingStateManager()
    cooldown_globals["_manager"] = manager
    evidence_globals["_get_codex_quota_observation_environment"] = (
        lambda: _ENVIRONMENT
    )
    durable._dual_cache_override = lambda: None
    selection.alias_routing_state._normalized_quota_observations.clear()
    monkeypatch.delenv(ALIBABA_TOKEN_PLAN_SUBSCRIPTION_ID_ENV, raising=False)
    monkeypatch.delenv("LITELLM_ALIBABA_TOKEN_PLAN_SETTINGS_FILE", raising=False)
    try:
        yield manager
    finally:
        cooldown_globals["_manager"] = previous_manager
        evidence_globals["_get_codex_quota_observation_environment"] = (
            previous_environment
        )
        durable._dual_cache_override = previous_cache_override
        observations = selection.alias_routing_state._normalized_quota_observations
        observations.clear()
        observations.update(previous_observations)


def _bind_identity(monkeypatch: pytest.MonkeyPatch, identity: Optional[str]) -> None:
    """Bind the identity ``alibaba_token_plan_direct_route_admission`` reads.

    The env resolver hashes an instance code, so it cannot emit the contract
    hash ``"a" * 64``. A missing identity keeps that resolver.
    """

    if identity is None:
        monkeypatch.delenv(ALIBABA_TOKEN_PLAN_SUBSCRIPTION_ID_ENV, raising=False)
        assert resolve_alibaba_token_plan_subscription_identity() is None
        return
    admission_globals = (
        selection.alibaba_token_plan_direct_route_admission.__globals__
    )
    monkeypatch.setitem(
        admission_globals,
        "resolve_alibaba_token_plan_subscription_identity",
        lambda: identity,
    )


@pytest.mark.asyncio
async def test_fresh_exact_account_exhaustion_denies_before_alibaba_handler(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
) -> None:
    _bind_identity(monkeypatch, _IDENTITY)
    now = time.time()
    _record_observations(
        _alibaba_observation(
            window="5h",
            remaining_pct=0.0,
            observed_at=now,
            account_hash=_IDENTITY,
        ),
        _alibaba_observation(
            window="7d",
            remaining_pct=40.0,
            observed_at=now,
            account_hash=_IDENTITY,
        ),
    )
    evidence, windows = selection._alibaba_token_plan_quota_evidence(
        subscription_identity=_IDENTITY,
    )
    assert evidence is None
    assert windows
    assert windows[0]["exhausted"] is True
    assert windows[0]["quota_key"] == "alibaba_token_plan_5h:credits"
    assert now - windows[0]["observed_at"] < 900

    result, counts = await _dispatch(monkeypatch)

    _assert_alibaba_denial(result, reason="quota_exhausted")
    _assert_only_alibaba(counts, expected=0)


@pytest.mark.asyncio
async def test_active_account_cooldown_denies_before_alibaba_handler(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
) -> None:
    _bind_identity(monkeypatch, _IDENTITY)
    cooldown_key = alibaba_token_plan_account_quota_cooldown_key(_IDENTITY)
    assert cooldown_key == (
        f"{ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY_PREFIX}:{_IDENTITY}"
    )
    assert cooldown_key is not None
    assert cooldown_key.endswith(f":{_IDENTITY}")
    isolated_alibaba_state.codex.cooldown_until_monotonic_by_key[cooldown_key] = (
        time.monotonic() + 60.0
    )

    result, counts = await _dispatch(monkeypatch)

    _assert_alibaba_denial(result, reason="account_quota_cooldown")
    _assert_only_alibaba(counts, expected=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("observation_age_seconds", [None, 901.0])
async def test_stale_or_unknown_evidence_invokes_only_alibaba_handler(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
    observation_age_seconds: Optional[float],
) -> None:
    _bind_identity(monkeypatch, _IDENTITY)
    if observation_age_seconds is not None:
        observed_at = time.time() - observation_age_seconds
        _record_observations(
            _alibaba_observation(
                window="5h",
                remaining_pct=0.0,
                observed_at=observed_at,
                account_hash=_IDENTITY,
            )
        )
        evidence, windows = selection._alibaba_token_plan_quota_evidence(
            subscription_identity=_IDENTITY,
        )
        assert evidence is None
        assert windows == []

    result, counts = await _dispatch(monkeypatch)

    assert isinstance(result, Response)
    assert not isinstance(result, HTTPException)
    _assert_only_alibaba(counts, expected=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_bound", [False, True])
async def test_mismatched_or_missing_identity_still_invokes_alibaba_handler(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
    identity_bound: bool,
) -> None:
    _bind_identity(monkeypatch, _IDENTITY if identity_bound else None)
    now = time.time()
    _record_observations(
        _alibaba_observation(
            window="5h",
            remaining_pct=0.0,
            observed_at=now,
            account_hash=_OTHER_IDENTITY,
        ),
        _alibaba_observation(
            window="7d",
            remaining_pct=0.0,
            observed_at=now,
            account_hash=_OTHER_IDENTITY,
        ),
    )

    result, counts = await _dispatch(monkeypatch)

    assert isinstance(result, Response)
    assert not isinstance(result, HTTPException)
    _assert_only_alibaba(counts, expected=1)


# ── D1-833: direct-adapter error boundary ──────────────────────────────

_ZAI_HANDLER = "_handle_codex_zai_coding_plan_adapter_route"
_ZAI_UPSTREAM_URL = _zai_adapter.ZAI_CODING_PLAN_CHAT_COMPLETIONS_URL


def _stamped_alibaba_failure(openai_exc: openai.APIError) -> Exception:
    """Map a real Alibaba failure and run the plan's ``handle_exception`` hook."""

    exc = _mapped_openai_failure(openai_exc)
    _alibaba_adapter._mark_provider_returned(exc, target_url=_ALIBABA_UPSTREAM_URL)
    return exc


def _assert_attributed_error(
    raised: HTTPException,
    counts: _HandlerCounts,
    *,
    handler: str,
    status_code: int,
    error_type: str,
    code: str,
    message: str,
    provider_returned: bool,
) -> None:
    assert raised.status_code == status_code
    assert raised.detail["error"] == {
        "message": message,
        "type": error_type,
        "code": code,
    }
    assert raised.detail["provider_returned"] is provider_returned
    assert raised.detail["attempted_provider_call"] is True
    assert getattr(raised, "attempted_provider_call", None) is True
    assert getattr(raised, "_aawm_provider_returned", False) is provider_returned
    assert counts.calls == {handler: 1}


@pytest.mark.asyncio
async def test_d1_833_direct_zai_rate_limit_returns_attributed_http_429(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
) -> None:
    """The Dec25 Z.AI 429 leaves as 429 with provider attribution intact.

    The handler previously re-raised the raw ``litellm.RateLimitError``, which
    ``openai_proxy_route`` does not catch, producing a statusless 500 row.
    """

    _bind_identity(monkeypatch, _IDENTITY)
    openai_exc = openai.RateLimitError(
        "Usage limit reached for 5 hour. Your limit will reset at 2026-12-25 13:53:51",
        response=_upstream_response(
            _ZAI_UPSTREAM_URL,
            429,
            {
                "error": {
                    "code": "1308",
                    "message": "Usage limit reached for 5 hour. Your limit will reset at 2026-12-25 13:53:51.",
                }
            },
        ),
        body=None,
    )
    exc = _mapped_openai_failure(openai_exc, provider="zai_coding_plan", model="glm-5.3")
    assert isinstance(exc, litellm.RateLimitError)
    _codex_calls._mark_zai_coding_plan_provider_response(exc, target_url=_ZAI_UPSTREAM_URL)

    raised, counts = await _dispatch(
        monkeypatch,
        model="zai_coding_plan/glm-5.3",
        failing_handler=_ZAI_HANDLER,
        raise_factory=lambda: exc,
    )
    _assert_attributed_error(
        raised,
        counts,
        handler=_ZAI_HANDLER,
        status_code=429,
        error_type="rate_limit_error",
        code="rate_limit_exceeded",
        message="Z.AI Coding Plan rate limit exceeded.",
        provider_returned=True,
    )
    # The provider's reset timestamp stays off the client body; the business
    # code stays on the exception for alias selection.
    assert "2026-12-25" not in json.dumps(raised.detail)
    assert getattr(raised, "_aawm_zai_business_code", None) == 1308


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("openai_exc_factory", "status_code", "error_type", "code", "message", "provider_returned"),
    [
        pytest.param(
            lambda: openai.APITimeoutError(request=httpx.Request("POST", _ALIBABA_UPSTREAM_URL)),
            504,
            "timeout_error",
            "upstream_timeout",
            "Alibaba Token Plan request timed out.",
            False,
            id="timeout",
        ),
        pytest.param(
            lambda: openai.APIConnectionError(request=httpx.Request("POST", _ALIBABA_UPSTREAM_URL)),
            502,
            "upstream_error",
            "upstream_error",
            "Alibaba Token Plan upstream request failed.",
            False,
            id="connection-error",
        ),
        pytest.param(
            lambda: openai.InternalServerError(
                "Connection error.",
                response=_upstream_response(
                    _ALIBABA_UPSTREAM_URL,
                    500,
                    {"error": {"message": "Connection error.", "type": "server_error"}},
                ),
                body=None,
            ),
            502,
            "upstream_error",
            "upstream_error",
            "Alibaba Token Plan upstream request failed.",
            True,
            id="returned-500",
        ),
    ],
)
async def test_d1_833_direct_alibaba_transport_failure_returns_attributed_http_error(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
    openai_exc_factory: Any,
    status_code: int,
    error_type: str,
    code: str,
    message: str,
    provider_returned: bool,
) -> None:
    """Timeout/connection failures are 504/502; only a real reply is a return.

    ``InternalServerError`` means the provider answered with a 5xx, which is
    ambiguous about the cause and must not be labelled a connection failure.
    A mapped connection error carries no upstream response, so the adapter
    hook must leave ``provider_returned`` false rather than invent one.
    """

    _bind_identity(monkeypatch, _IDENTITY)
    raised, counts = await _dispatch(
        monkeypatch,
        failing_handler=_ALIBABA_HANDLER,
        raise_factory=lambda: _stamped_alibaba_failure(openai_exc_factory()),
    )
    _assert_attributed_error(
        raised,
        counts,
        handler=_ALIBABA_HANDLER,
        status_code=status_code,
        error_type=error_type,
        code=code,
        message=message,
        provider_returned=provider_returned,
    )


@pytest.mark.asyncio
async def test_d1_833_synthetic_mapped_response_is_not_provider_return(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
) -> None:
    """Only a chained response addressed to the real endpoint is a return.

    ``exception_type`` attaches a synthetic ``cloud.google.com/vertex-ai``
    response to the mapped error. Matching on status alone would record an
    unattempted or locally-mapped failure as a provider reply.
    """

    _bind_identity(monkeypatch, _IDENTITY)
    exc = _mapped_alibaba_rate_limit_error(
        upstream_code="Throttling.RateQuota",
        upstream_message="throttled",
    )
    assert exc.response.status_code == 429
    assert "vertex-ai" in str(exc.response.request.url)
    _alibaba_adapter._mark_provider_returned(exc, target_url="https://other.example/v1/chat/completions")
    assert getattr(exc, "_aawm_provider_returned", None) is not True
    raised, _counts = await _dispatch(
        monkeypatch,
        failing_handler=_ALIBABA_HANDLER,
        raise_factory=lambda: exc,
    )
    assert raised.status_code == 429
    assert raised.detail["provider_returned"] is False


@pytest.mark.asyncio
async def test_d1_833_unrelated_failure_is_not_translated(
    monkeypatch: pytest.MonkeyPatch,
    isolated_alibaba_state: AliasRoutingStateManager,
) -> None:
    """Only the evidenced mapped classes are translated; the rest pass through."""

    _bind_identity(monkeypatch, _IDENTITY)
    with pytest.raises(ValueError, match="local adapter bug"):
        await _dispatch(
            monkeypatch,
            failing_handler=_ALIBABA_HANDLER,
            raise_factory=lambda: ValueError("local adapter bug"),
        )
